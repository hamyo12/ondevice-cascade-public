"""원본 프레임 단위로 탐지기를 돌려 박스를 모은다 (개선안 2.1, E1·E3). 실제 동작과 같은 입력 8장 → 원본 좌표 → 입력 사이 합치기(framedet.py).

- 수평선은 data/horizons 의 저장값을 쓴다(없으면 세로 가운데). 실행용 수평선 검출은 아직 키트에 없다.
- 박스마다 클래스 점수 전체(s0, s1, …)를 남긴다. 호출 조건(엔트로피·에너지)과 미지 후보 평가(25_eval_frames.py), 후보 crop(26)에 쓴다.
- .pt 는 torch(GPU), .onnx 는 ONNX Runtime CPU 로 돈다. 같은 후처리를 쓴다.

출력: --out (csv.gz, 박스 한 줄: env, stem, split, x1, y1, x2, y2, conf, cls, s0…, kind, n_merged, cut), 같은 이름의 .json(설정·시간)
사용: python scripts/24_detect_frames.py --weights outputs/train/ship2_mix_yolo11n/weights/best.pt --sets test --device 2 \
        --out outputs/det/ship2_mix_yolo11n_test.csv.gz [--limit 200] [--conf-min 0.01]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, load_horizons, load_yaml  # noqa: E402
from framedet import OnnxRunner, TorchRunner, build_inputs, frame_specs, postprocess, to_tensor  # noqa: E402

CFG = load_yaml('data.yaml')
T, M = CFG['tiles'], CFG['detect']
_HZ = {}


def _init(envs):
    cv2.setNumThreads(1)
    for e in envs:
        _HZ[e] = load_horizons(e)


def load(job):
    env_data, r = job
    img = cv2.imread(os.path.join(env_data, r['image']))
    if img is None:
        return r, None, None, None
    H, W = img.shape[:2]
    specs = frame_specs(W, H, _HZ.get(r['env'], {}).get(r['stem']), T)
    return r, (W, H), specs, np.stack(build_inputs(img, specs, T['size']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--splits', default=os.path.join(KIT, 'splits', 'frames.csv'))
    ap.add_argument('--sets', default='test')
    ap.add_argument('--env-data', default=CFG['env_data'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='0')
    ap.add_argument('--conf-min', type=float, default=M['conf_min'])
    ap.add_argument('--batch-frames', type=int, default=16)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4, help='ONNX Runtime 스레드')
    ap.add_argument('--limit', type=int, default=0, help='앞 N 프레임만(시험용)')
    a = ap.parse_args()

    fr = pd.read_csv(a.splits, dtype=str, keep_default_na=False)
    fr = fr[fr.split.isin(a.sets.split(','))]
    if a.limit:
        fr = fr.sample(n=min(a.limit, len(fr)), random_state=0)
    run = OnnxRunner(a.weights, a.threads) if a.weights.endswith('.onnx') else TorchRunner(a.weights, a.device)
    rows, buf, n_in, t0, t_inf = [], [], [], time.time(), 0.0
    jobs = [(a.env_data, r) for r in fr.to_dict('records')]

    def flush():
        nonlocal t_inf
        x = to_tensor([t for _, _, _, xs in buf for t in xs])
        t = time.time()
        raw = run(x)
        t_inf += time.time() - t
        k = 0
        for r, (W, H), specs, xs in buf:
            b, s, kd, nm, ct = postprocess(raw[k:k + len(xs)], specs, W, H, a.conf_min, M)
            k += len(xs)
            n_in.append(len(xs))
            for i in range(len(b)):
                rows.append(dict(env=r['env'], stem=r['stem'], split=r['split'], det=i, x1=b[i, 0], y1=b[i, 1], x2=b[i, 2], y2=b[i, 3],
                                 conf=float(s[i].max()), cls=int(s[i].argmax()), **{f's{c}': float(v) for c, v in enumerate(s[i])},
                                 kind=kd[i], n_merged=int(nm[i]), cut=bool(ct[i])))
        buf.clear()

    bad = 0
    with Pool(a.jobs, initializer=_init, initargs=(sorted(fr.env.unique()),)) as p:
        for i, (r, wh, specs, xs) in enumerate(p.imap(load, jobs, chunksize=4), 1):
            if xs is None:
                bad += 1
                continue
            buf.append((r, wh, specs, xs))
            if len(buf) >= a.batch_frames:
                flush()
            if i % 1000 == 0:
                print(f'  {i}/{len(jobs)} 프레임, {time.time() - t0:.0f} s', flush=True)
        if buf:
            flush()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False, encoding='utf-8', float_format='%.4f')
    el = time.time() - t0
    rec = dict(weights=os.path.abspath(a.weights), sets=a.sets, frames=len(n_in), read_fail=bad, inputs_per_frame=sorted(set(n_in)),
               boxes=len(d), conf_min=a.conf_min, detect=M, tiles=dict(n_band=T['n_band'], band_offset=T.get('band_offset'),
               near=T.get('near', {}).get('enabled'), full=T['full_frame']), elapsed_s=round(el, 1), infer_s=round(t_inf, 1),
               names=getattr(run, 'names', None))
    json.dump(rec, open(os.path.splitext(a.out.replace('.gz', ''))[0] + '.json', 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rec, ensure_ascii=False, default=str))
    if len(d):
        print('박스(conf ≥ 0.25):', int((d.conf >= 0.25).sum()), '· 입력 종류별:', d[d.conf >= 0.25].kind.value_counts().to_dict(),
              '· 합친 박스:', int((d.n_merged > 1).sum()), '· 잘림:', int(d.cut.sum()))


if __name__ == '__main__':
    main()
