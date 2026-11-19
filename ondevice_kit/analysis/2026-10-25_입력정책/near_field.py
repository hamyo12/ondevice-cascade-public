# (1) 밴드(수평선 ±320) 밖 객체가 전체 축소 타일(1/6)에서 몇 px인가 (2) d 구간별 박스 높이 h — h ∝ d 인지
import sys, glob, os, collections, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, horizon_y
for env in sys.argv[1:]:
    hz = load_horizons(env); R = collections.defaultdict(list)
    for p in glob.glob(f'{ROOT}/env_data/{env}/*/labels/*.xml'):
        stem = os.path.basename(p)[:-4]
        if stem not in hz or (hz[stem][2] or 0) < 0.4: continue
        for n, x1, y1, x2, y2 in parse_voc(p)[0]:
            yh = horizon_y(hz[stem], (x1 + x2) / 2)
            R[n].append((y1 - yh, y2 - yh, x2 - x1, y2 - y1))
    print(f'\n== {env}')
    for n in ['선박', '어망부표', '기타부유물']:
        a = np.array(R[n]); top, bot, w, h = a.T
        out = ~((top >= -320) & (bot <= 320))
        if out.sum() >= 10:
            L = np.maximum(w, h)[out] / 6
            print(f' {n:6s} 밴드 밖 {out.mean():5.1%} (n={out.sum()}) → 전체 타일에서 긴 변 p10/50/90 {np.percentile(L,[10,50,90]).round(1)} px, <10px {np.mean(L<10):.0%}, <16px {np.mean(L<16):.0%}')
        if n != '선박':
            for lo, hi in [(50,150),(150,300),(300,600),(600,1200)]:
                m = (bot > lo) & (bot <= hi)
                if m.sum() >= 10: print(f'    d {lo:4d}-{hi:4d}: n={m.sum():5d}  h 중앙값 {np.median(h[m]):6.1f}  h/d 중앙값 {np.median(h[m]/bot[m]):.3f}')
