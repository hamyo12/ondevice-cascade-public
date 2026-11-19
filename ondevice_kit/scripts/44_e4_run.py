"""E4 Cascade 실행기 + 클립 재생기 (2026-11-01, 설계현황 2절 ①–⑩, 남은실험 R3·R4). Pi 5 에서 실제 동작과 같은 순서로 한 프로세스에서 돈다.

프레임마다(주 스레드): 디코드 → ① 수평선(영상 검출 + 대체, horizon_rt.py) → ② 입력 8장(MODS 는 2 + 1) → ③ 탐지기(ONNX Runtime)
  → ④ 원본 좌표로 합치기(framedet.py) → ⑤ IoU · 중심 거리 추적 → ⑥ 우선순위(게이트 + 수평선 항) → ⑦ 큐(분당 N회, 넘치면 낮은 것부터 버림)
고른 후보만(VLM 스레드): ⑧ crop(26 · 32 와 같은 규약, 224²) → ⑨ llama-server → ⑩ 위험 규칙(common.risk_of)

- 재생: --clip(50_mods_convert.py 의 clips/<seq>.jsonl, 여러 개면 이어서) 또는 --frames(JPEG 폴더, 이름 순).
  realtime 이면 프레임 i 는 t0 + i / fps 에 '찍힌' 것으로 보고, 처리가 늦으면 그 사이 프레임을 버린다(실제 카메라). 버린 수를 센다.
- 수평선: --horizon detect(기본, 실제 운용) | imu | gt | stored | center. detect 는 검출 시간을 프레임 지연에 넣는다.
  MODS 는 IMU · 물가선과의 차이(px)를 프레임마다 남긴다(45_e4_score.py 가 요약).
- 판단 지연: 트랙의 첫 탐지 프레임이 찍힌 시각 → 위험 등급이 정해진 시각. 이름 있는 클래스(선박 · 어망부표, conf ≥ det_conf)는
  그 프레임 처리가 끝날 때 탐지기 클래스로 정해지고(decided_by=det), 기타 물체 · 낮은 신뢰도는 VLM 답이 올 때 정해진다(decided_by=vlm).
  VLM 답이 오면 탐지기로 정한 등급도 고친다. 끝까지 VLM 을 못 받은 기타 물체는 undecided.
- --mode detector 는 VLM 없이 ①–⑤ 만(Detector-only 구성, 탐지 FPS 유휴값). cascade 는 llama-server 가 떠 있어야 한다.
- 결과(--out 폴더): frames.jsonl(프레임별 단계 시간 · 수평선 출처 · 박스 · 큐 길이), calls.jsonl(호출별 대기 · T · 답 · 등급),
  tracks.jsonl(트랙별 첫 탐지 · 판단 시각 · 출처), dets.jsonl.gz(프레임별 박스, 채점용), config.json. 요약은 45_e4_score.py.

사용: python scripts/44_e4_run.py --clip data/mods/clips/<seq>.jsonl --mods-root ../data/MODS --mode cascade --out logs/e4/<tag>
      python scripts/44_e4_run.py --frames pi_inputs/frames --mode detector --out logs/e4/aihub_det   (4K 수평선 검출 포함 FPS)
"""
import argparse
import base64
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import signal
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import framedet as FD  # noqa: E402
import horizon_rt  # noqa: E402
from common import KIT, crop_square, horizon_y, load_horizons, load_yaml, risk_of  # noqa: E402

CFG = load_yaml('data.yaml')
V = load_yaml('vlm.yaml')
R = load_yaml('risk_rules.yaml')
E4 = load_yaml('e4.yaml')
T = CFG['tiles']
NAMES = CFG['class_names'][CFG['class_mode']]
UNNAMED = set(CFG.get('unnamed_classes') or [])
_spec = importlib.util.spec_from_file_location('vlmrun', os.path.join(os.path.dirname(os.path.abspath(__file__)), '32_vlm_run.py'))
VR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VR)


def _jd(o):
    """json 기본값: numpy 스칼라 · 배열. numpy 2(Pi)는 float32 × float 이 float32 로 남아 json 이 못 쓴다(numpy 1 은 float64 = float)."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'{type(o).__name__} 는 json 으로 못 쓴다')


def jdump(o):
    return json.dumps(o, ensure_ascii=False, default=_jd) + '\n'


def now():
    return time.time()


# ----------------------------------------------------------------------------- 재생
def load_clip(args):
    """[(frame_id, 이미지 경로, 영상 시각 s, 메타 dict)] — 여러 클립이면 앞 클립 끝 + 1/fps 에서 이어 붙인다."""
    out = []
    if args.frames:
        for i, f in enumerate(sorted(glob.glob(os.path.join(args.frames, '*.jpg')))[:args.limit or None]):
            out.append((os.path.splitext(os.path.basename(f))[0], f, i / args.fps, {}))
        return out
    off = 0.0
    for cp in args.clip:
        recs = [json.loads(l) for l in open(cp, encoding='utf-8') if l.strip()]
        for r in recs:
            out.append((r['frame_id'], os.path.join(args.mods_root, r['image']), off + r['t'], dict(r, seq=os.path.basename(cp))))
        if recs:
            off += recs[-1]['t'] + 1.0 / args.fps
    return out[:args.limit or None]


def hz_from(d, W):
    """{'xs', 'ys'} → (xs, ys, None) 폴리라인. 직선 두 점이면 그대로(np.interp 가 잇는다)."""
    if not d:
        return None
    return np.asarray(d['xs'], float), np.asarray(d['ys'], float), None


def hz_err(hz, ref, W):
    """두 수평선의 세로 차 중앙값(px, 열 16개 표본). 하나라도 없으면 None."""
    if hz is None or ref is None:
        return None
    xs = np.linspace(0, W - 1, 16)
    return round(float(np.median(np.abs(np.interp(xs, hz[0], hz[1]) - np.interp(xs, ref[0], ref[1])))), 1)


# ----------------------------------------------------------------------------- 추적
class Track:
    __slots__ = ('id', 'box', 'scores', 'first_t', 'first_wall', 'last_i', 'hits', 'state', 'risk', 'key', 'decided_by',
                 'decided_wall', 'det_key', 'det_conf', 'calls', 'recall_at', 'crop', 'crop_meta', 'enq_wall', 'best_h', 'vlm_wall')

    def __init__(self, tid, box, sc, t_cap, wall, i):
        self.id, self.box, self.scores = tid, box, sc
        self.first_t, self.first_wall, self.last_i, self.hits = t_cap, wall, i, 1
        self.state, self.risk, self.key, self.decided_by, self.decided_wall = 'new', None, None, None, None
        self.det_key, self.det_conf = NAMES[int(np.argmax(sc))], float(sc.max())
        self.calls, self.recall_at, self.crop, self.crop_meta, self.enq_wall, self.best_h, self.vlm_wall = 0, None, None, None, None, 0.0, None


def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


class Tracker:
    def __init__(self, C):
        self.C, self.tracks, self.next_id, self.ended = C, {}, 0, []

    def step(self, boxes, scores, i, t_cap, wall):
        """탐지 박스를 트랙에 잇는다. 반환: 박스별 트랙 (새 트랙 포함)."""
        C, live = self.C, [t for t in self.tracks.values()]
        out = [None] * len(boxes)
        if live and len(boxes):
            tb = np.array([t.box for t in live], float)
            M = iou_mat(tb, boxes)
            tc = (tb[:, :2] + tb[:, 2:]) / 2; bc = (boxes[:, :2] + boxes[:, 2:]) / 2
            D = np.linalg.norm(tc[:, None] - bc[None], axis=2) / np.maximum((tb[:, 2:] - tb[:, :2]).max(1), 8)[:, None]
            cost = np.where((M >= C['iou_min']) | (D <= C['center_dist']), M - 0.1 * D, -np.inf)
            used_t, used_b = set(), set()
            for k in np.argsort(-cost, axis=None):
                ti, bi = divmod(int(k), len(boxes))
                if not np.isfinite(cost[ti, bi]):
                    break
                if ti in used_t or bi in used_b:
                    continue
                used_t.add(ti); used_b.add(bi)
                t = live[ti]
                t.box, t.scores, t.last_i, t.hits = boxes[bi], scores[bi], i, t.hits + 1
                out[bi] = t
        for bi in range(len(boxes)):
            if out[bi] is None:
                t = Track(self.next_id, boxes[bi], scores[bi], t_cap, wall, i)
                self.tracks[t.id] = t
                self.next_id += 1
                out[bi] = t
        for tid in [k for k, t in self.tracks.items() if i - t.last_i > C['max_age']]:
            self.ended.append(self.tracks.pop(tid))
        return out


# ----------------------------------------------------------------------------- 우선순위 · 큐
def gate_score(sc, gate):
    """34_trigger_sim.gate_scores 와 같은 점수(트랙 하나). 반환: (class 줄 점수, entropy 줄 점수, 쓰는 점수)."""
    s = np.clip(sc.astype(float), 1e-6, 1 - 1e-6)
    p = s / s.sum()
    ent = float(-(p * np.log(p)).sum() / np.log(len(s))) if len(s) > 1 else 0.0
    unnamed = float(NAMES[int(np.argmax(sc))] in UNNAMED)
    g = {'class': unnamed + ent, 'entropy': ent, 'conf': 1 - float(sc.max())}
    return g['class'], ent, g.get(gate, g['class'])


def hz_term(box, hz, C):
    if hz is None or not C['horizon_term']:
        return 1.0
    below = float(box[3] - horizon_y(hz, (box[0] + box[2]) / 2))
    return 0.1 if below < -C['hz_margin'] else 1 + 0.5 * min(max(below, 0.0) / C['hz_scale'], 1.0)


def skip_det(tr, QC):
    """탐지기가 skip_det_conf 이상으로 판정한 트랙은 큐에 넣지 않는다(2026-11-07 큐 진입 조건 B). null 이면 끈다(이전과 같음)."""
    skip = QC.get('skip_det_conf')
    return skip is not None and tr.decided_by == 'det' and tr.det_conf >= skip


def want_call(tr, cap_wall, TC, QC):
    """⑦ 큐 진입 조건: 새 트랙은 min_hits 프레임 이상 보이면(조건 A), 탐지기 확신 트랙은 빼고(조건 B). J 답 트랙은 recall_after_s 뒤 한 번 더."""
    if tr.state == 'new':
        return tr.hits >= TC['min_hits'] and not skip_det(tr, QC)
    return tr.recall_at is not None and cap_wall >= tr.recall_at and tr.state == 'decided'


class CallQueue:
    """우선순위 큐. alt 게이트는 class 줄과 entropy 줄을 번갈아 꺼낸다(34 의 alt 를 온라인으로). 넘치면 쓰는 점수가 가장 낮은 것을 버린다."""

    def __init__(self, C):
        self.C, self.items, self.turn, self.lock = C, {}, 0, threading.Lock()
        self.dropped = []        # (트랙, 이유)

    def push(self, tr, s_cls, s_ent, s_use, wall):
        with self.lock:
            self.items[tr.id] = dict(tr=tr, cls=s_cls, ent=s_ent, use=s_use, wall=wall)
            tr.state, tr.enq_wall = 'queued', wall
            while len(self.items) > self.C['max_len']:
                k = min(self.items, key=lambda x: self.items[x]['use'])
                self._drop(k, 'overflow')

    def _drop(self, k, why):
        it = self.items.pop(k)
        it['tr'].state = 'dropped'
        self.dropped.append((it['tr'], why))

    def expire(self, wall, alive):
        with self.lock:
            for k in list(self.items):
                it = self.items[k]
                if wall - it['wall'] > self.C['max_wait_s']:
                    self._drop(k, 'timeout')
                elif k not in alive:
                    self._drop(k, 'track_lost')

    def pop(self):
        with self.lock:
            if not self.items:
                return None
            key = 'use'
            if self.C['gate'] == 'alt':
                key = 'cls' if self.turn % 2 == 0 else 'ent'
                self.turn += 1
            k = max(self.items, key=lambda x: self.items[x][key])
            it = self.items.pop(k)
            it['tr'].state = 'calling'
            return it

    def __len__(self):
        return len(self.items)


# ----------------------------------------------------------------------------- crop · VLM
CR = E4['crop']


def make_crop(img, box):
    """26_make_cand_crops.py(448² 저장) → 32_vlm_run.py --img-size 224(재인코딩)와 같은 바이트를 만든다."""
    side = max(max(box[2] - box[0], box[3] - box[1]) * CR['context'], CR['min_side'])
    c, x0, y0, s = crop_square(img, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side)
    B = CR['base_size']
    c = cv2.resize(c, (B, B), interpolation=cv2.INTER_CUBIC if s < B else cv2.INTER_AREA)
    c = cv2.imdecode(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
    S = CR['send_size']
    if S and S != B:
        c = cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA if S < B else cv2.INTER_CUBIC)
    return cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(), dict(h_px=round(float(box[3] - box[1]), 1), k=round(B / s, 3), side=s)


class Row:
    def __init__(self, h_px, k):
        self.h_px, self.k = h_px, k


class VlmWorker(threading.Thread):
    """큐에서 하나씩 꺼내 llama-server 에 보낸다. 호출 시작 사이 최소 간격 60 / calls_per_min(예산)."""

    def __init__(self, cq, C, url, fo, on_answer, stop):
        super().__init__(daemon=True)
        self.cq, self.C, self.url, self.fo, self.on_answer, self.stop = cq, C, url, fo, on_answer, stop
        self.busy = threading.Event()
        self.last_start = -1e9
        self.n = self.n_err = 0

    def run(self):
        gap = 60.0 / self.C['calls_per_min']
        while not self.stop.is_set():
            if now() - self.last_start < gap:
                time.sleep(0.05)
                continue
            it = self.cq.pop()
            if it is None:
                time.sleep(0.05)
                continue
            tr = it['tr']
            jpg, meta = tr.crop, tr.crop_meta
            text, ctx, letters, grammar = VR.build_primary(Row(meta['h_px'], meta['k']), CR['text'], None)
            self.busy.set()
            t0 = now()
            self.last_start = t0
            err, resp = None, {}
            try:
                VR.URL[0] = self.url
                resp, _ = VR.ask(base64.b64encode(jpg).decode(), text, grammar, False, ctx)
                ans = resp['choices'][0]['message']['content'].strip()[:1]
            except Exception as e:      # noqa: BLE001 — 서버 오류도 기록하고 다음으로
                ans, err = '', repr(e)[:200]
            t1 = now()
            self.busy.clear()
            self.n += 1
            key = letters.get(ans)
            rec = dict(n=self.n, track=tr.id, det_key=tr.det_key, det_conf=round(tr.det_conf, 3), score_cls=round(it['cls'], 3),
                       score_ent=round(it['ent'], 3), enq_wall=round(it['wall'], 3), start_wall=round(t0, 3), end_wall=round(t1, 3),
                       wait_s=round(t0 - it['wall'], 2), T_s=round(t1 - t0, 2), since_first_s=round(t1 - tr.first_wall, 2),
                       answer=ans, key=key, h_px=meta['h_px'], k=meta['k'], box=[round(float(v), 1) for v in tr.box],
                       timings=resp.get('timings'), error=err)
            try:
                self.on_answer(tr, key, t1, rec)
                self.fo.write(jdump(rec))
                self.fo.flush()
            except Exception as e:      # noqa: BLE001 — 기록 실패로 VLM 스레드가 멈추면 Cascade 측정이 무효가 된다
                self.n_err += 1
                print(f'!! VLM 기록 실패(호출 {self.n}): {e!r}', flush=True)


# ----------------------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', nargs='*', default=[], help='50_mods_convert.py 의 clips/<seq>.jsonl (여러 개면 이어서)')
    ap.add_argument('--mods-root', default=os.path.join(KIT, '..', 'data', 'MODS'), help='clip 의 image 상대경로 기준 폴더')
    ap.add_argument('--frames', default='', help='JPEG 폴더(이름 순, AI-Hub 4K 등)')
    ap.add_argument('--env', default='', help='--horizon stored 일 때 data/horizons 환경 이름')
    ap.add_argument('--mode', choices=['detector', 'cascade'], default='cascade')
    ap.add_argument('--model', default=E4['detector']['model'])
    ap.add_argument('--threads', type=int, default=E4['detector']['threads'])
    ap.add_argument('--horizon', choices=['detect', 'imu', 'gt', 'stored', 'center'], default=E4['horizon']['source'])
    ap.add_argument('--gate', choices=['class', 'entropy', 'alt', 'conf'], default=E4['queue']['gate'])
    ap.add_argument('--calls-per-min', type=float, default=E4['queue']['calls_per_min'])
    ap.add_argument('--fps', type=float, default=E4['clip']['fps'])
    ap.add_argument('--no-realtime', action='store_true', help='모든 프레임을 차례로(벽시계 무시)')
    ap.add_argument('--speed', type=float, default=1.0, help='실시간 재생 배속(서버 점검용. Pi 측정은 1)')
    ap.add_argument('--url', default=V['server']['url'])
    ap.add_argument('--limit', type=int, default=0, help='앞 N 프레임만')
    ap.add_argument('--tail-s', type=float, default=30, help='cascade: 마지막 프레임 뒤 큐를 비우며 기다리는 최대 초')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert a.clip or a.frames, '--clip 또는 --frames'
    HC, TC, QC = dict(E4['horizon']), dict(E4['track']), dict(E4['queue'], gate=a.gate, calls_per_min=a.calls_per_min)
    DC = E4['detector']
    M = CFG['detect']
    realtime = E4['clip']['realtime'] and not a.no_realtime
    model = a.model if os.path.isabs(a.model) or os.path.exists(a.model) else os.path.join(KIT, a.model)

    frames = load_clip(a)
    assert frames, '프레임 없음'
    os.makedirs(a.out, exist_ok=True)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')
    sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0].name
    run1 = lambda x: sess.run(None, {inp: x})[0]  # noqa: E731
    for _ in range(5):
        run1(np.zeros((1, 3, T['size'], T['size']), np.float32))
    stored = load_horizons(a.env) if a.horizon == 'stored' and a.env else {}
    keeper = horizon_rt.HorizonKeeper(HC)
    tracker = Tracker(TC)
    cq = CallQueue(QC)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    lock = threading.Lock()

    def on_answer(tr, key, wall, rec):
        """VLM 답 → 등급. 탐지기로 이미 정한 트랙은 등급만 고치고 판단 시각(첫 결정)은 그대로 둔다. vlm_wall 은 따로 남긴다."""
        with lock:
            tr.calls += 1
            rec['requeue'] = False
            if not key:
                tr.state = 'error'
                return
            tr.key = key
            tr.risk = risk_of(key, float(tr.box[3] - tr.box[1]), tr_below.get(tr.id, float('nan')), R)
            rec['risk'] = tr.risk
            tr.vlm_wall = wall
            if tr.decided_wall is None:
                tr.decided_wall, tr.decided_by = wall, 'vlm'
            elif tr.decided_by == 'det':
                tr.decided_by = 'det+vlm'
            tr.state = 'decided'
            if key == 'cannot_tell' and QC['recall_hold'] and tr.calls < 2:     # hold = 재관찰: 한 번 더 큐에
                tr.recall_at = wall + QC['recall_after_s']
                rec['requeue'] = True

    tr_below = {}
    cfg = dict(args=vars(a), model_sha256=hashlib.sha256(open(model, 'rb').read()).hexdigest()[:16], onnxruntime=ort.__version__,
               horizon=HC, track=TC, queue=QC, crop=CR, realtime=realtime, n_frames=len(frames), started=now())
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    f_frames = open(os.path.join(a.out, 'frames.jsonl'), 'w', encoding='utf-8')
    f_calls = open(os.path.join(a.out, 'calls.jsonl'), 'w', encoding='utf-8')
    f_dets = gzip.open(os.path.join(a.out, 'dets.jsonl.gz'), 'wt', encoding='utf-8')
    worker = None
    if a.mode == 'cascade':
        worker = VlmWorker(cq, QC, a.url, f_calls, on_answer, stop)
        worker.start()

    t0 = now()
    vt0 = frames[0][2]
    i, n_proc, n_skip, prev_seq = 0, 0, 0, None
    print(f'E4 {a.mode}: 프레임 {len(frames)}장, 수평선 {a.horizon}, 게이트 {a.gate}, 예산 {a.calls_per_min}/분, 실시간 {realtime}', flush=True)
    while i < len(frames) and not stop.is_set():
        if realtime:
            el = (now() - t0) * a.speed
            latest = i
            while latest + 1 < len(frames) and frames[latest + 1][2] - vt0 <= el:
                latest += 1
            if frames[latest][2] - vt0 > el:          # 아직 안 찍힌 프레임: 기다린다
                time.sleep(min(0.05, (frames[latest][2] - vt0 - el) / a.speed))
                continue
            n_skip += latest - i
            i = latest
        fid, path, vt, meta = frames[i]
        seq = meta.get('seq')
        if seq != prev_seq and n_proc:                           # 다음 시퀀스(버린 프레임을 건너뛰어도): 수평선 기억 · 트랙을 비운다(큐에 남은 것은 track_lost 로 버린다)
            keeper = horizon_rt.HorizonKeeper(HC)
            with lock:
                tracker.ended += list(tracker.tracks.values())
                tracker.tracks = {}
        cap_wall = t0 + (vt - vt0) / a.speed if realtime else now()
        prev_seq = seq
        w0 = now()
        img = cv2.imread(path); w1 = now()
        H, W = img.shape[:2]
        S = T['size']
        sfull = S / max(W, H)
        small = cv2.resize(img, (round(W * sfull), round(H * sfull)), interpolation=cv2.INTER_AREA) if T['full_frame'] else None
        imu = hz_from(meta.get('imu_hz'), W)
        gt = hz_from(meta.get('gt_hz'), W)
        hinfo, det = {}, None
        if a.horizon == 'detect':
            try:
                xs, ys, dg = horizon_rt.detect(img, work_width=HC['work_width'], small=small if small is not None and small.shape[1] == HC['work_width'] else None)
                det = (xs, ys, dg)
            except ValueError:
                det = None
            hz, hsrc, hinfo = keeper.update(det, W, H, imu if HC['use_imu_fallback'] else None)
        else:
            hz, hsrc = {'imu': (imu, 'imu'), 'gt': (gt, 'gt'), 'stored': (stored.get(fid), 'stored'), 'center': (None, 'center')}[a.horizon]
            hsrc = hsrc if hz is not None else 'center'
        w2 = now()
        specs = FD.frame_specs(W, H, hz, T)
        ins = FD.build_inputs(img, [sp for sp in specs if sp['kind'] != 'full'], S)
        for sp in specs:                                        # 전체 타일은 수평선 검출과 같은 축소 영상을 쓴다(build_inputs 와 같은 계산, 한 번만 줄인다)
            if sp['kind'] == 'full':
                xin, r, left, top = FD._letterbox(small, S)
                sp['lb'] = (r, left, top)
                ins.append(xin)
        x = FD.to_tensor(ins); w3 = now()
        raws = [run1(x[k:k + 1])[0] for k in range(len(x))]; w4 = now()
        boxes, scores, kinds, nmerged, cut = FD.postprocess(raws, specs, W, H, DC['cand_conf'], M); w5 = now()
        with lock:
            trs = tracker.step(boxes, scores, n_proc, vt, cap_wall)   # 수명은 처리한 프레임 수로 센다(VLM 중 밀려 버린 프레임 때문에 트랙이 끊기지 않게)
            alive = set(tracker.tracks)
            n_new = n_enq = 0
            by_det = []
            for bi, tr in enumerate(trs):
                box = boxes[bi]
                below = box[3] - horizon_y(hz, (box[0] + box[2]) / 2) if hz is not None else float('nan')
                tr_below[tr.id] = below
                if tr.hits == 1:
                    n_new += 1
                # 탐지기 클래스로 바로 정해지는 트랙(이름 있는 클래스, conf ≥ det_conf)
                if tr.decided_by is None and tr.det_key not in UNNAMED and tr.det_conf >= DC['det_conf']:
                    tr.risk, tr.key, tr.decided_by = risk_of(tr.det_key, float(box[3] - box[1]), below, R), tr.det_key, 'det'
                    by_det.append(tr)                                    # 판단 시각은 이 프레임 처리가 끝날 때
                if a.mode != 'cascade':
                    continue
                want = want_call(tr, cap_wall, TC, QC)
                if (tr.state in ('new', 'queued') and not skip_det(tr, QC)) or want:
                    h = float(box[3] - box[1])
                    if tr.crop is None or h >= tr.best_h * 0.9 or tr.state == 'queued':   # 큐에 있는 동안 최신(또는 큰) 모습으로 바꾼다
                        tr.crop, tr.crop_meta = make_crop(img, box)
                        tr.best_h = max(tr.best_h, h)
                if want:
                    tr.recall_at = None
                    s_cls, s_ent, s_use = gate_score(tr.scores, a.gate)
                    m = hz_term(box, hz, QC)
                    cq.push(tr, s_cls * m, s_ent * m, s_use * m, cap_wall)
                    n_enq += 1
            cq.expire(now(), alive)
        w6 = now()
        with lock:
            for tr in by_det:
                if tr.decided_wall is None:
                    tr.decided_wall = w6
        rec = dict(i=i, frame_id=fid, t=round(vt - vt0, 2), cap_wall=round(cap_wall, 3), lag_s=round(w6 - cap_wall, 3),
                   ms=dict(decode=round((w1 - w0) * 1e3, 1), horizon=round((w2 - w1) * 1e3, 1), tiles=round((w3 - w2) * 1e3, 1),
                           infer=round((w4 - w3) * 1e3, 1), post=round((w5 - w4) * 1e3, 1), track_queue=round((w6 - w5) * 1e3, 1),
                           total=round((w6 - w0) * 1e3, 1)),
                   n_inputs=len(ins), hz_src=hsrc, hz=hinfo, hz_err_imu=hz_err(hz, imu, W), hz_err_gt=hz_err(hz, gt, W),
                   det_err_imu=hz_err(det, imu, W) if det is not None else None,
                   n_boxes=int(len(boxes)), n_tracks=len(alive), n_new=n_new, n_enq=n_enq, qlen=len(cq),
                   vlm_busy=bool(worker and worker.busy.is_set()))
        f_frames.write(jdump(rec))
        f_dets.write(jdump(dict(frame_id=fid, boxes=[[round(float(v), 1) for v in b] for b in boxes],
                                     scores=[[round(float(v), 4) for v in s] for s in scores], tracks=[t.id for t in trs])))
        n_proc += 1
        if worker and not worker.is_alive():
            raise SystemExit('!! VLM 스레드가 멈췄다 — 위 오류를 보내 주세요(이 Cascade 측정은 무효)')
        if n_proc % 20 == 0:
            f_frames.flush()
            print(f'  {n_proc} 처리 / {i + 1} 프레임, 버림 {n_skip}, 프레임 {rec["ms"]["total"]:.0f} ms(수평선 {rec["ms"]["horizon"]:.0f}), '
                  f'큐 {len(cq)}, 호출 {worker.n if worker else 0}', flush=True)
        i += 1
        if not realtime:
            continue
    # 끝: 큐를 비우며 잠시 기다린다(마지막 장면의 판단 지연)
    if worker:
        tend = now()
        while (len(cq) or worker.busy.is_set()) and now() - tend < a.tail_s and not stop.is_set():
            time.sleep(0.2)
        stop.set()
        worker.join(timeout=5)
    wall = now() - t0
    with lock:
        all_tr = tracker.ended + list(tracker.tracks.values())
        dropped = {t.id: why for t, why in cq.dropped}
        with open(os.path.join(a.out, 'tracks.jsonl'), 'w', encoding='utf-8') as fo:
            for t in all_tr:
                fo.write(jdump(dict(track=t.id, first_t=round(t.first_t - vt0, 2), first_wall=round(t.first_wall, 3), hits=t.hits,
                                         det_key=t.det_key, det_conf=round(t.det_conf, 3), state=t.state, key=t.key, risk=t.risk,
                                         decided_by=t.decided_by, decided_wall=round(t.decided_wall, 3) if t.decided_wall else None,
                                         latency_s=round(t.decided_wall - t.first_wall, 2) if t.decided_wall else None,
                                         vlm_latency_s=round(t.vlm_wall - t.first_wall, 2) if t.vlm_wall else None,
                                         calls=t.calls, dropped=dropped.get(t.id))))
    f_frames.close(); f_calls.close(); f_dets.close()
    cfg.update(ended=now(), wall_s=round(wall, 1), processed=n_proc, skipped=n_skip, calls=worker.n if worker else 0, call_errors=worker.n_err if worker else 0)
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(f'끝: {wall:.0f} s, 처리 {n_proc} / 버림 {n_skip}, 호출 {cfg["calls"]}, 트랙 {len(all_tr)} → {a.out}', flush=True)


if __name__ == '__main__':
    main()
