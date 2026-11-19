"""탐지기 지연 측정 (기준선 B·제안 C1, 측정 지표 '지연 시간'). Pi 5 에서 ONNX Runtime CPU 실행기로 돈다.

- --mode tile : 640² 입력 1장의 추론 지연. 워밍업 --warmup 회 뒤 --iters 회. 전처리(정규화·축 바꾸기)는 따로 잰다.
- --mode frame: JPEG 프레임마다 디코드 → 입력 8장 만들기(수평선 타일 6 + 근거리 타일 1 + 전체 타일 1, common.band_tiles·near_layout)
                → 전처리 → 추론, 단계별 시간. 수평선은 data/horizons 의 저장값(--env, 없으면 세로 가운데)을 쓴다.
                --horizon stored(기본, 10/31 까지의 측정): 수평선 검출 시간이 들어 있지 않다.
                --horizon detect(2026-11-01): 실행용 수평선(horizon_rt.py, 640 폭 + 대체 규칙)을 프레임마다 돌리고 'horizon' 단계로 잰다.
                  4K 는 전체 타일 축소(640×360)를 수평선 검출과 같이 쓴다(한 번만 줄인다). total 에 들어간다.
- --loop SEC  : frame 모드를 SEC 초 동안(또는 SIGTERM 까지) 반복한다. VLM 호출 시간 T 를 '탐지기와 함께' 잴 때 배경 부하로 쓴다.
- NMS·박스 해석은 넣지 않는다(모델 출력까지).
- 스레드: --threads(intra_op). spinning 은 기본으로 끈다(동시 실행 때 코어를 잡아먹지 않게, 디바이스 조사 5.1).

출력 json: 설정(모델 해시, onnxruntime 버전, 스레드), 단계별 평균·p50·p95·p99(ms), 프레임 수·FPS
사용: python scripts/41_det_bench.py --model yolo11n.onnx --mode tile --threads 4 --out logs/det_tile_t4.json
      python scripts/41_det_bench.py --model yolo11n.onnx --mode frame --frames pi_inputs/frames --env jeongja1 --threads 4 --out logs/det_frame.json
"""
import argparse
import glob
import hashlib
import json
import os
import signal
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import band_tiles, letterbox, load_horizons, load_yaml, make_near_tile, near_layout  # noqa: E402
import horizon_rt  # noqa: E402

T = load_yaml('data.yaml')['tiles']


def stats(v):
    v = np.asarray(v, float) * 1000
    if not len(v):
        return None
    return dict(n=len(v), mean=round(v.mean(), 2), p50=round(np.percentile(v, 50), 2), p95=round(np.percentile(v, 95), 2),
                p99=round(np.percentile(v, 99), 2), max=round(v.max(), 2))


def session(model, threads, spin):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.add_session_config_entry('session.intra_op.allow_spinning', '1' if spin else '0')
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    return s, s.get_inputs()[0].name, ort.__version__, s.get_providers()


def prep(tile640):
    return np.ascontiguousarray(tile640[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def frame_inputs(img, hz, small=None):
    """실제 동작과 같은 입력 8장(4K 기준). 해상도가 낮으면 near_layout 이 None 이라 근거리 타일이 빠진다. small: 이미 줄인 전체 타일 영상"""
    H, W = img.shape[:2]
    S = T['size']
    bands = band_tiles(W, H, hz, T)
    tiles = [img[y0:y0 + S, x0:x0 + S] for x0, y0 in bands]
    nl = near_layout(W, H, bands, T)
    if nl is not None:
        tiles.append(letterbox(make_near_tile(img, nl)[0], S))
    if T['full_frame']:
        s = S / max(W, H)
        tiles.append(letterbox(small if small is not None else cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA), S))
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode', choices=['tile', 'frame'], default='tile')
    ap.add_argument('--frames', default='', help='frame 모드: JPEG 폴더')
    ap.add_argument('--env', default='', help='수평선 저장값을 읽을 환경 이름(예: jeongja1)')
    ap.add_argument('--n-frames', type=int, default=50)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--spin', action='store_true', help='ONNX Runtime spinning 켜기(기본 끔)')
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--loop', type=float, default=0, help='frame 모드를 이 초만큼 반복(배경 부하)')
    ap.add_argument('--horizon', choices=['stored', 'detect'], default='stored', help='frame 모드 수평선: 저장값 읽기 / 실행용 검출(시간 포함)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    sess, inp, ver, prov = session(a.model, a.threads, a.spin)
    cfg = dict(model=os.path.basename(a.model), model_sha256=hashlib.sha256(open(a.model, 'rb').read()).hexdigest()[:16],
               onnxruntime=ver, providers=prov, threads=a.threads, spin=a.spin, mode=a.mode, loop_s=a.loop, horizon=a.horizon,
               tiles_cfg=dict(band_offset=T.get('band_offset', 0), near=T.get('near', {}).get('enabled', False)))
    stop = {'flag': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    run = lambda x: sess.run(None, {inp: x})  # noqa: E731

    if a.mode == 'tile':
        raw = np.random.default_rng(0).integers(0, 255, (T['size'], T['size'], 3), dtype=np.uint8)   # 내용은 지연에 영향이 없다
        x = prep(raw)
        for _ in range(a.warmup):
            run(x)
        tp, ti = [], []
        for _ in range(a.iters):
            t = time.perf_counter(); x = prep(raw); tp.append(time.perf_counter() - t)
            t = time.perf_counter(); run(x); ti.append(time.perf_counter() - t)
        res = dict(config=cfg, prep_ms=stats(tp), infer_ms=stats(ti))
    else:
        files = sorted(glob.glob(os.path.join(a.frames, '*.jpg')))[:a.n_frames]
        assert files, f'JPEG 없음: {a.frames}'
        hzs = load_horizons(a.env) if a.env else {}
        x = prep(np.zeros((T['size'], T['size'], 3), np.uint8))
        for _ in range(a.warmup):
            run(x)
        st = {k: [] for k in ('decode', 'horizon', 'tiles', 'prep', 'infer', 'total')}
        n_inputs, t_start, i, src = [], time.time(), 0, []
        HC = load_yaml('e4.yaml')['horizon']
        while not stop['flag']:
            f = files[i % len(files)]
            t0 = time.perf_counter()
            img = cv2.imread(f); t1 = time.perf_counter()
            small = None
            if a.horizon == 'detect':
                H, W = img.shape[:2]
                s = T['size'] / max(W, H)
                small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
                try:
                    det = horizon_rt.detect(img, work_width=HC['work_width'], small=small)
                except ValueError:
                    det = None
                keeper = horizon_rt.HorizonKeeper(HC)          # 프레임 50장은 서로 다른 장면이라 직전 값과 비교하지 않는다(inlier 문턱만)
                hz, hs, _ = keeper.update(det, W, H)
                src.append(hs)
            else:
                hz = hzs.get(os.path.splitext(os.path.basename(f))[0])
            th = time.perf_counter()
            tiles = frame_inputs(img, hz, small); t2 = time.perf_counter()
            xs = [prep(t) for t in tiles]; t3 = time.perf_counter()
            for x in xs:
                run(x)
            t4 = time.perf_counter()
            for k, v in zip(st, (t1 - t0, th - t1, t2 - th, t3 - t2, t4 - t3, t4 - t0)):
                st[k].append(v)
            n_inputs.append(len(tiles))
            i += 1
            if not a.loop and i >= len(files):
                break
            if a.loop and time.time() - t_start >= a.loop:
                break
        el = time.time() - t_start
        res = dict(config=cfg, frames=i, inputs_per_frame=sorted(set(n_inputs)), fps=round(i / el, 3),
                   horizon_src={k: src.count(k) for k in set(src)},
                   **{f'{k}_ms': stats(v) for k, v in st.items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
