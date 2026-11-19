"""scripts/horizon_rt.detect 가 aa_roi 원본 detect_horizon 과 같은 값을 내는지, 그리고 이 머신 CPU 1스레드 시간을 본다(서버 전용, aa_roi 필요).

사용: python tests/test_horizon_rt.py [--aa-roi ../aa_roi] [--frames pi_inputs/frames] [--mods ../data/MODS] [--n 10] [--width 640]
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KIT, 'scripts'))
import horizon_rt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aa-roi', default=os.path.join(KIT, '..', 'aa_roi'))
    ap.add_argument('--frames', default=os.path.join(KIT, 'pi_inputs', 'frames'))
    ap.add_argument('--mods', default=os.path.join(KIT, '..', 'data', 'MODS'))
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--width', type=int, default=640)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.aa_roi))
    from aa_roi.data.horizon_detect import detect_horizon
    cv2.setNumThreads(1)
    files = sorted(glob.glob(os.path.join(a.frames, '*.jpg')))[:a.n]
    files += sorted(glob.glob(os.path.join(a.mods, 'sequences', '*', 'frames', '*L.jpg')))[::500][:a.n]
    worst, t_new, t_old = 0.0, [], []
    for f in files:
        img = cv2.imread(f)
        t = time.perf_counter(); xs0, ys0, d0 = detect_horizon(img, work_width=a.width); t_old.append(time.perf_counter() - t)
        t = time.perf_counter(); xs1, ys1, d1 = horizon_rt.detect(img, work_width=a.width); t_new.append(time.perf_counter() - t)
        diff = float(np.abs(ys0 - ys1).max())
        worst = max(worst, diff)
        print(f'{os.path.basename(f)} {img.shape[1]}x{img.shape[0]} 최대 차이 {diff:.4f} px, inlier {d0["inlier_frac"]:.3f}/{d1["inlier"]:.3f}')
    print(f'파일 {len(files)}개, 최대 차이 {worst:.4f} px, 원본 {np.median(t_old) * 1000:.1f} ms → numpy 판 {np.median(t_new) * 1000:.1f} ms (중앙값, 디코드 제외)')
    assert worst < 1e-6, '원본과 다르다'


if __name__ == '__main__':
    main()
