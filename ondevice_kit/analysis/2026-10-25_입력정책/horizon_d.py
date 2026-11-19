# 정답 박스 아래 끝과 수평선의 세로 거리 d(아래가 +) 분포를 크기 구간·클래스별로 센다
import sys, glob, os, collections, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, horizon_y
envs = sys.argv[1:]
for env in envs:
    hz = load_horizons(env)
    rows = []
    for p in glob.glob(f'{ROOT}/env_data/{env}/*/labels/*.xml'):
        stem = os.path.basename(p)[:-4]
        if stem not in hz: continue
        h = hz[stem]
        if h[2] is not None and h[2] < 0.4: continue      # 수평선 신뢰 낮은 프레임 제외
        for name, x1, y1, x2, y2 in parse_voc(p)[0]:
            cx = (x1 + x2) / 2
            rows.append((name, y2 - horizon_y(h, cx), y2 - y1))
    print(f'\n== {env}: boxes {len(rows)} (inlier>=0.4 frames)')
    byc = collections.defaultdict(list)
    for n, d, hh in rows: byc[n].append((d, hh))
    for n, v in sorted(byc.items(), key=lambda x: -len(x[1]))[:5]:
        v = np.array(v); d, hh = v[:, 0], v[:, 1]
        print(f' {n}: n={len(v)}  d p10/50/90 = {np.percentile(d,[10,50,90]).round(0)}  bottom above horizon(d<0) {np.mean(d<0):.1%}  |d|<=50px {np.mean(abs(d)<=50):.1%}  within band ±320 {np.mean(abs(d)<=320):.1%}')
        for lo, hi in [(0,16),(16,32),(32,64),(64,1e9)]:
            m = (hh > lo) & (hh <= hi)
            if m.sum() < 10: continue
            print(f'    h {lo}-{hi if hi<1e9 else "∞"}: n={m.sum():5d}  d median {np.median(d[m]):6.0f}  d<0 {np.mean(d[m]<0):5.1%}  |d|<=50 {np.mean(abs(d[m])<=50):5.1%}')
