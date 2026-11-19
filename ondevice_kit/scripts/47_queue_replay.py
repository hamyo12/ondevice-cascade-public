"""큐 진입 조건 재생 (2026-11-07, 온디바이스AI_큐진입조건_개선방안.md 4절). Pi E4 실행의 탐지 기록으로 ⑤ 추적 · ⑥ 우선순위 · ⑦ 큐만 다시 돈다.

- 탐지기를 다시 돌리지 않는다. Pi 가 남긴 dets.jsonl.gz(프레임별 박스 · 클래스 점수)를 그대로 넣어 Pi 와 같은 박스로 추적한다.
  Pi 트랙 번호와 재생 트랙 번호가 같은지 프레임마다 확인한다(추적기가 같다는 확인).
- 가상 시계: 프레임 i 는 영상 시각 t_i 에 찍히고, Pi frames.jsonl 의 처리 늦음(lag_s) 뒤에 큐가 갱신된다.
  VLM 은 44 의 VlmWorker 와 같은 규칙(호출 시작 사이 60 / N 초, 끝나면 바로 다음)으로 돌고, 호출 시간 T 는 Pi calls.jsonl 의 T 를 차례로 돌려 쓴다.
- VLM 답은 서버 llama-server(Q8_0, Pi 와 같은 224² crop)에 실제로 묻는다. 같은 crop 은 캐시. J 면 recall_after_s 뒤 한 번 더(44 와 같음).
- 바꿔 보는 것: --min-hits(조건 A), --skip-det-conf(조건 B), --keep-lost-s(조건 C: 사라진 트랙을 큐에 남기는 초, 재생에서만).
- 수평선: 기본은 클립의 IMU 수평선. --horizon detect 면 Pi 와 같은 영상 검출 + 직전 값 유지 + IMU 대체(11/08 추가, 출처가 Pi 와 같은지 센다). 우선순위의 수평선 항에만 쓰인다.
- --jitter-s: 처리 늦음에 ±초 잡음을 넣어, 점수가 거의 같은 후보끼리 순서가 바뀌면 결과가 얼마나 흔들리는지 본다(11/08 추가).

결과: 표준출력 한 줄 요약, --out 에 json(지표 + 설정), --dump 폴더에 tracks.jsonl · calls.jsonl.
사용: python scripts/47_queue_replay.py --run logs_pi/rasp_1101b/logs/e4cas_1101_1636/cas_q8_0_t2 --url http://127.0.0.1:18090/v1/chat/completions \
        --min-hits 3 --skip-det-conf 0.5 --out outputs/queue_replay/mh3_sk050.json
"""
import argparse
import base64
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import types
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT  # noqa: E402

_spec = importlib.util.spec_from_file_location('e4run', os.path.join(os.path.dirname(os.path.abspath(__file__)), '44_e4_run.py'))
E4R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E4R)


def load_jsonl(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


class Answers:
    """crop 바이트 sha1 → VLM key. 캐시 파일을 두어 설정끼리 같은 crop 을 다시 묻지 않는다."""

    def __init__(self, url, cache_path):
        self.url, self.path = url, cache_path
        self.cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
        self.n_new = 0

    def __call__(self, jpg, meta):
        k = hashlib.sha1(jpg).hexdigest()
        if k not in self.cache:
            text, ctx, letters, grammar = E4R.VR.build_primary(E4R.Row(meta['h_px'], meta['k']), E4R.CR['text'], None)
            E4R.VR.URL[0] = self.url
            resp, _ = E4R.VR.ask(base64.b64encode(jpg).decode(), text, grammar, False, ctx)
            ans = resp['choices'][0]['message']['content'].strip()[:1]
            self.cache[k] = letters.get(ans)
            self.n_new += 1
        return self.cache[k]

    def save(self):
        if self.path:
            os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
            json.dump(self.cache, open(self.path, 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='Pi 44 출력 폴더(config.json, dets.jsonl.gz, frames.jsonl, calls.jsonl)')
    ap.add_argument('--clips-dir', default=os.path.join(KIT, 'data', 'mods', 'clips'))
    ap.add_argument('--mods-root', default=os.path.join(KIT, '..', 'data', 'MODS'))
    ap.add_argument('--url', default='http://127.0.0.1:18090/v1/chat/completions')
    ap.add_argument('--cache', default=os.path.join(KIT, 'outputs', 'queue_replay', 'answers_q8_0.json'))
    ap.add_argument('--min-hits', type=int, default=None, help='조건 A (기본: Pi 실행 값)')
    ap.add_argument('--skip-det-conf', type=float, default=None, help='조건 B (기본: 끔)')
    ap.add_argument('--keep-lost-s', type=float, default=0.0, help='조건 C (기본: 0 = 사라지면 버림)')
    ap.add_argument('--tail-s', type=float, default=30.0)
    ap.add_argument('--jitter-s', type=float, default=0.0, help='프레임 처리 늦음(lag_s)에 더하는 균등 잡음 ±초(순서가 거의 같은 후보끼리 뒤바뀌는 민감도 확인)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--horizon', choices=['imu', 'detect'], default='imu',
                    help='우선순위 수평선 항: imu = 클립 IMU 값, detect = Pi 와 같은 영상 검출 + 직전 값 유지 + IMU 대체(프레임마다 이미지를 읽는다)')
    ap.add_argument('--out', default='')
    ap.add_argument('--dump', default='')
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.run, 'config.json')))
    TC = dict(cfg['track'])
    QC = dict(cfg['queue'])
    if a.min_hits is not None:
        TC['min_hits'] = a.min_hits
    QC['skip_det_conf'] = a.skip_det_conf
    keep = a.keep_lost_s
    DC, R = E4R.E4['detector'], E4R.R
    ns = types.SimpleNamespace(frames='', clip=[os.path.join(a.clips_dir, os.path.basename(c)) for c in cfg['args']['clip']],
                               mods_root=a.mods_root, fps=cfg['args']['fps'], limit=cfg['args']['limit'])
    frames = E4R.load_clip(ns)
    dets = load_jsonl(os.path.join(a.run, 'dets.jsonl.gz'))
    pif = load_jsonl(os.path.join(a.run, 'frames.jsonl'))
    Tpool = [c['T_s'] for c in load_jsonl(os.path.join(a.run, 'calls.jsonl')) if c.get('T_s')]
    done = {d['frame_id'] for d in dets}                       # Pi 가 VLM 중 밀려 버린 프레임은 빼고 처리한 프레임만(44 도 처리 순번으로 셈)
    frames = [f for f in frames if f[0] in done]
    assert len(frames) == len(dets) == len(pif), (len(frames), len(dets), len(pif))
    ask = Answers(a.url, a.cache)

    tracker, cq = E4R.Tracker(TC), E4R.CallQueue(QC)
    HC = dict(E4R.E4['horizon'])
    keeper, hz_same = E4R.horizon_rt.HorizonKeeper(HC), 0
    rng = np.random.default_rng(a.seed)
    gap = 60.0 / QC['calls_per_min']
    vt0 = frames[0][2]
    last_start, free_at, t_q = -1e9, 0.0, 0.0
    cur = None                      # (item, 시작, 끝)
    calls, track_mismatch, prev_seq = [], 0, None
    seq_of, last_t, lost_mark = {}, {}, set()

    def on_answer(tr, key, wall):
        """44 on_answer 와 같은 규칙(판단 시각은 첫 결정, J 면 한 번 더)."""
        tr.calls += 1
        if not key:
            tr.state = 'error'
            return
        tr.key = key
        tr.vlm_wall = wall
        if tr.decided_wall is None:
            tr.decided_wall, tr.decided_by = wall, 'vlm'
        elif tr.decided_by == 'det':
            tr.decided_by = 'det+vlm'
        tr.state = 'decided'
        if key == 'cannot_tell' and QC['recall_hold'] and tr.calls < 2:
            tr.recall_at = wall + QC['recall_after_s']

    def worker_until(t):
        """가상 시계 t 까지 VLM 호출을 진행한다. 큐 상태는 마지막 프레임 갱신(t_q) 그대로다."""
        nonlocal cur, last_start, free_at
        while True:
            if cur is not None:
                it, s0, s1 = cur
                if s1 > t:
                    return
                key = ask(it['tr'].crop, it['tr'].crop_meta)
                on_answer(it['tr'], key, s1)
                calls.append(dict(n=len(calls) + 1, track=it['tr'].id, det_key=it['tr'].det_key, det_conf=round(it['tr'].det_conf, 3),
                                  enq=round(it['wall'], 2), start=round(s0, 2), end=round(s1, 2), key=key))
                cur, free_at = None, s1
            ready = max(last_start + gap, t_q, free_at)
            if ready > t or not len(cq):
                return
            it = cq.pop()
            T = Tpool[len(calls) % len(Tpool)]
            cur, last_start = (it, ready, ready + T), ready

    for i, ((fid, path, vt, meta), d, pf) in enumerate(zip(frames, dets, pif)):
        assert d['frame_id'] == fid == pf['frame_id']
        t_cap = vt - vt0
        t_done = t_cap + max(pf['lag_s'] + (rng.uniform(-a.jitter_s, a.jitter_s) if a.jitter_s else 0.0), 0.0)
        worker_until(t_done)
        seq = meta.get('seq')
        if seq != prev_seq and i:
            keeper = E4R.horizon_rt.HorizonKeeper(HC)
            tracker.ended += list(tracker.tracks.values())
            tracker.tracks = {}
        prev_seq = seq
        boxes = np.asarray(d['boxes'], float).reshape(-1, 4)
        scores = np.asarray(d['scores'], float).reshape(len(boxes), -1) if len(boxes) else np.zeros((0, len(E4R.NAMES)))
        trs = tracker.step(boxes, scores, i, t_cap, t_cap)
        track_mismatch += sum(int(tr.id != pid) for tr, pid in zip(trs, d['tracks']))
        hz = E4R.hz_from(meta.get('imu_hz'), 0)
        img = None
        if a.horizon == 'detect':
            img = cv2.imread(path)
            H, W = img.shape[:2]
            try:
                det = E4R.horizon_rt.detect(img, work_width=HC['work_width'])
            except ValueError:
                det = None
            hz, hsrc, _ = keeper.update(det, W, H, hz if HC['use_imu_fallback'] else None)
            hz_same += hsrc == pf.get('hz_src')
        alive = set(tracker.tracks)
        for bi, tr in enumerate(trs):
            seq_of[tr.id], last_t[tr.id] = seq, t_cap
            box = boxes[bi]
            if tr.decided_by is None and tr.det_key not in E4R.UNNAMED and tr.det_conf >= DC['det_conf']:
                tr.key, tr.decided_by, tr.decided_wall = tr.det_key, 'det', t_done
            want = E4R.want_call(tr, t_cap, TC, QC)
            if (tr.state in ('new', 'queued') and not E4R.skip_det(tr, QC)) or want:
                h = float(box[3] - box[1])
                if tr.crop is None or h >= tr.best_h * 0.9 or tr.state == 'queued':
                    if img is None:
                        img = cv2.imread(path)
                    tr.crop, tr.crop_meta = E4R.make_crop(img, box)
                    tr.best_h = max(tr.best_h, h)
            if want:
                tr.recall_at = None
                s_cls, s_ent, s_use = E4R.gate_score(tr.scores, QC['gate'])
                m = E4R.hz_term(box, hz, QC)
                cq.push(tr, s_cls * m, s_ent * m, s_use * m, t_cap)
        # 조건 C: 같은 시퀀스에서 사라진 지 keep 초 안이고 min_hits 를 넘긴 트랙은 큐에 남긴다(점수 × 0.5 한 번)
        hold = set()
        if keep > 0:
            for k, it in cq.items.items():
                tr = it['tr']
                if k not in alive and seq_of.get(k) == seq and tr.hits >= TC['min_hits'] and t_cap - last_t[k] <= keep:
                    hold.add(k)
                    if k not in lost_mark:
                        lost_mark.add(k)
                        for f in ('cls', 'ent', 'use'):
                            it[f] *= 0.5
        cq.expire(t_done, alive | hold)
        t_q = t_done
    t_end = frames[-1][2] - vt0 + pif[-1]['lag_s']
    worker_until(t_end + a.tail_s)
    ask.save()

    # ── 지표
    all_tr = tracker.ended + list(tracker.tracks.values())
    dropped = {t.id: why for t, why in cq.dropped}
    need = [t for t in all_tr if t.decided_by in (None, 'vlm')]
    need3 = [t for t in need if t.hits >= 3]
    judged = lambda ts: [t for t in ts if t.vlm_wall is not None]  # noqa: E731
    in60 = lambda ts: [t for t in ts if t.vlm_wall is not None and t.vlm_wall - t.first_wall <= 60]  # noqa: E731
    by_id = {t.id: t for t in all_tr}
    low = [c for c in calls if by_id[c['track']].hits == 1 or (by_id[c['track']].decided_by in ('det', 'det+vlm') and c['det_conf'] >= 0.5)]
    lat = np.array([t.vlm_wall - t.first_wall for t in all_tr if t.decided_by == 'vlm'])
    dur_min = (t_end + a.tail_s) / 60
    res = dict(
        setting=dict(min_hits=TC['min_hits'], skip_det_conf=a.skip_det_conf, keep_lost_s=keep, jitter_s=a.jitter_s, seed=a.seed),
        track_id_mismatch=track_mismatch, horizon=a.horizon, hz_src_same_as_pi=round(hz_same / len(frames), 3) if a.horizon == 'detect' else None, tracks=len(all_tr), need=len(need), need3=len(need3),
        calls=len(calls), calls_per_min=round(len(calls) / dur_min, 2),
        persist_judged=len(judged(need3)), persist_judged_frac=round(len(judged(need3)) / max(len(need3), 1), 3),
        persist_in60_frac=round(len(in60(need3)) / max(len(need3), 1), 3),
        need_judged=len(judged(need)), need_judged_frac=round(len(judged(need)) / max(len(need), 1), 3),
        low_value_calls=len(low), low_value_frac=round(len(low) / max(len(calls), 1), 3),
        calls_1frame=sum(by_id[c['track']].hits == 1 for c in calls),
        calls_det_ge05=sum(by_id[c['track']].decided_by in ('det', 'det+vlm') and c['det_conf'] >= 0.5 for c in calls),
        calls_det_any=sum(by_id[c['track']].decided_by in ('det', 'det+vlm') for c in calls),
        vlm_decided=int(len(lat)),
        lat_p50=round(float(np.percentile(lat, 50)), 1) if len(lat) else None,
        lat_p95=round(float(np.percentile(lat, 95)), 1) if len(lat) else None,
        lat_le60_frac=round(float((lat <= 60).mean()), 3) if len(lat) else None,
        answers=dict(Counter(c['key'] for c in calls)), dropped=dict(Counter(v for v in dropped.values())),
        new_vlm_queries=ask.n_new)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        with open(os.path.join(a.dump, 'calls.jsonl'), 'w', encoding='utf-8') as f:
            for c in calls:
                f.write(json.dumps(c, ensure_ascii=False) + '\n')
        with open(os.path.join(a.dump, 'tracks.jsonl'), 'w', encoding='utf-8') as f:
            for t in all_tr:
                f.write(json.dumps(dict(track=t.id, hits=t.hits, det_key=t.det_key, det_conf=round(t.det_conf, 3), decided_by=t.decided_by,
                                        calls=t.calls, key=t.key, first_t=round(t.first_wall, 2),
                                        vlm_latency_s=round(t.vlm_wall - t.first_wall, 2) if t.vlm_wall else None,
                                        dropped=dropped.get(t.id)), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
