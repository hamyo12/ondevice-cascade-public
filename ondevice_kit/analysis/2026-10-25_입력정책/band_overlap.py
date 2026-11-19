# 밴드 타일 6장(겹침 0) vs 7장(약 107 px 겹침): 선박이 어느 밴드 타일에 90% 이상 들어가는 비율, 경계에 걸린 비율
import sys, glob, os, copy, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, load_yaml, band_tiles
T6 = load_yaml('data.yaml')['tiles']; T7 = copy.deepcopy(T6); T7['n_band'] = 7; S = 640
def vis(b, x0, y0):
    iw = max(0, min(b[3], x0 + S) - max(b[1], x0)); ih = max(0, min(b[4], y0 + S) - max(b[2], y0)); return iw * ih / ((b[3] - b[1]) * (b[4] - b[2]))
for env in sys.argv[1:]:
    hz_all = load_horizons(env); c = {6: [0, 0], 7: [0, 0]}; n = 0
    for p in glob.glob(f'{ROOT}/env_data/{env}/*/labels/*.xml'):
        stem = os.path.basename(p)[:-4]; boxes, (W, H) = parse_voc(p); hz = hz_all.get(stem)
        for b in boxes:
            if b[0] != '선박' or (b[3] - b[1]) > S: continue
            n += 1
            for k, T in ((6, T6), (7, T7)):
                v = [vis(b, x0, y0) for x0, y0 in band_tiles(W, H, hz, T)]
                c[k][0] += max(v) >= 0.9; c[k][1] += sum(x > 0 for x in v) >= 2 and max(v) < 0.9
    print(env, f'선박(가로≤640) {n}', ' | '.join(f'{k}장: 한 타일에 90%+ {c[k][0]/n:.1%}, 경계에서 잘림 {c[k][1]/n:.1%}' for k in (6, 7)))
