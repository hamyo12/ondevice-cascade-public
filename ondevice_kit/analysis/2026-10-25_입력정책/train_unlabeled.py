# ship1 학습 타일에서 라벨 없이(배경으로) 들어가는 비선박 객체 수: 타일 종류별
import sys, os, collections, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, load_yaml, band_tiles, near_layout
CFG = load_yaml('data.yaml'); T = CFG['tiles']; S = T['size']; CLS = CFG['class_modes'][CFG['class_mode']]
fr = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False); fr = fr[fr.split == 'train']
hz_all = load_horizons('jeongja1')
def vis(b, x0, y0, x1, y1):
    iw = max(0, min(b[3], x1) - max(b[1], x0)); ih = max(0, min(b[4], y1) - max(b[2], y0)); return iw * ih / ((b[3] - b[1]) * (b[4] - b[2]))
cnt = collections.Counter(); tiles_with = collections.Counter(); tiles_pos = collections.Counter(); ntiles = collections.Counter(); frames_with = 0
for r in fr.itertuples():
    boxes, (W, H) = parse_voc(os.path.join(CFG['env_data'], r.label)); hz = hz_all.get(r.stem)
    bands = band_tiles(W, H, hz, T); nl = near_layout(W, H, bands, T)
    regions = [('band', x0, y0, x0 + S, y0 + S) for x0, y0 in bands]
    if nl: regions += [('near', 0, nl['y_top'], W, H)]
    regions += [('full', 0, 0, W, H)]
    frames_with += any(b[0] not in CLS for b in boxes)
    for kind, *rc in regions:
        ntiles[kind] += 1
        neg = [b for b in boxes if b[0] not in CLS and vis(b, *rc) >= T['min_visible']]
        pos = [b for b in boxes if b[0] in CLS and vis(b, *rc) >= T['min_visible']]
        for b in neg: cnt[(kind, b[0])] += 1
        tiles_with[kind] += bool(neg); tiles_pos[kind] += bool(pos)
print(f'train 프레임 {len(fr)}, 비선박 객체가 있는 프레임 {frames_with} ({frames_with/len(fr):.1%})')
for k in ['band', 'near', 'full']:
    print(f' {k}: 타일 {ntiles[k]}, 선박 라벨 있는 타일 {tiles_pos[k]/ntiles[k]:.1%}, 라벨 없는 비선박이 든 타일 {tiles_with[k]} ({tiles_with[k]/ntiles[k]:.1%})',
          dict((c, n) for (kk, c), n in cnt.items() if kk == k))
