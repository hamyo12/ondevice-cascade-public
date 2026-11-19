# 이전 배치(밴드 ±320 + 전체 1/6)와 새 배치(밴드 −160…+480 + 근거리 띠 + 전체 1/6)에서
# 각 정답 객체가 탐지기 입력 중 가장 크게 보이는 타일에서의 긴 변(px). 면적 90% 이상 들어온 타일만 센다
import sys, glob, os, copy, collections, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, load_yaml, band_tiles, near_layout
T_new = load_yaml('data.yaml')['tiles']
T_old = copy.deepcopy(T_new); T_old['band_offset'] = 0; T_old['near']['enabled'] = False
S = T_new['size']
def vis(b, x0, y0, x1, y1):
    _, a1, b1, a2, b2 = b; iw = max(0, min(a2, x1) - max(a1, x0)); ih = max(0, min(b2, y1) - max(b1, y0))
    return iw * ih / ((a2 - a1) * (b2 - b1))
def eff(b, W, H, hz, T):
    L = max(b[3] - b[1], b[4] - b[2]); best, where = L * S / max(W, H), 'full'
    bands = band_tiles(W, H, hz, T)
    if any(vis(b, x0, y0, x0 + S, y0 + S) >= 0.9 for x0, y0 in bands): return L, 'band'
    nl = near_layout(W, H, bands, T)
    if nl:
        for sx0, sw in nl['strips']:
            if vis(b, sx0, nl['y_top'], sx0 + sw, H) >= 0.9 and L * nl['s'] > best: best, where = L * nl['s'], 'near'
    return best, where
for env in sys.argv[1:]:
    hz_all = load_horizons(env); R = collections.defaultdict(lambda: {'old': [], 'new': []})
    for p in glob.glob(f'{ROOT}/env_data/{env}/*/labels/*.xml'):
        stem = os.path.basename(p)[:-4]; boxes, (W, H) = parse_voc(p); hz = hz_all.get(stem)
        for b in boxes:
            for k, T in (('old', T_old), ('new', T_new)): R[b[0]][k].append(eff(b, W, H, hz, T))
    print(f'\n== {env}')
    for n in ['선박', '부표', '어망부표', '기타부유물']:
        if len(R[n]['old']) < 50: continue
        line = f' {n:6s} n={len(R[n]["old"]):6d}'
        for k in ('old', 'new'):
            e = np.array([x[0] for x in R[n][k]]); w = collections.Counter(x[1] for x in R[n][k])
            line += f' | {k}: 중앙값 {np.median(e):5.1f}px  <10px {np.mean(e<10):4.0%}  <16px {np.mean(e<16):4.0%}  (밴드 {w["band"]/len(e):.0%} 근거리 {w["near"]/len(e):.0%} 전체 {w["full"]/len(e):.0%})'
        print(line)
