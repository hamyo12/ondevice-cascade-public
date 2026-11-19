# ship2(선박·어망부표)로 학습할 때의 데이터: 분할별 수, 탐지기 입력에서 보이는 크기, 미지 클래스 때문에 빼야 할 타일
# 사용: python3 ship2_data.py <frames.csv>   (10_make_split.py 출력)
import sys, os, collections, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, load_yaml, band_tiles, near_layout
ED = f'{ROOT}/env_data'
T = load_yaml('data.yaml')['tiles']; S = T['size']; MV = T['min_visible']
KNOWN, UNK = ('선박', '어망부표'), ('기타부유물', '등대', '부표')
fr = pd.read_csv(sys.argv[1])
fr['grp'] = np.where(fr.split == 'other', fr.env, fr.split)
HZ = {e: load_horizons(e) for e in fr.env.unique()}

def vis(b, x0, y0, x1, y1):
    iw = max(0, min(b[3], x1) - max(b[1], x0)); ih = max(0, min(b[4], y1) - max(b[2], y0))
    return iw * ih / ((b[3] - b[1]) * (b[4] - b[2]))

st = collections.defaultdict(lambda: collections.defaultdict(list))
cnt = collections.defaultdict(collections.Counter)
for r in fr.itertuples():
    boxes, (W, H) = parse_voc(os.path.join(ED, r.label))
    hz = HZ[r.env].get(r.stem); bands = band_tiles(W, H, hz, T); nl = near_layout(W, H, bands, T); sf = S / max(W, H)
    regions = [('수평선', x0, y0, x0 + S, y0 + S, 1.0) for x0, y0 in bands]
    if nl: regions.append(('근거리', 0, nl['y_top'], W, H, nl['s']))
    regions.append(('전체', 0, 0, W, H, sf))
    g = r.grp; cnt[g]['frames'] += 1
    has = set()
    for b in boxes:
        c = b[0]; h = b[4] - b[2]
        if c in KNOWN:
            cnt[g][c] += 1; has.add(c)
            best = max([(h * s, k) for k, *reg, s in regions if vis(b, *reg) >= MV and min(b[3] - b[1], h) * s >= T['min_box_px']], default=(0, '없음'))
            st[g][c].append((h, best[0], best[1]))
        elif c in UNK:
            cnt[g][c] += 1; has.add(c)
    # 타일 단위: 알려진 클래스가 있는 타일, 미지 클래스가 30% 이상 보이는 타일
    for k, *reg, s in regions:
        kn = any(b[0] in KNOWN and vis(b, *reg) >= MV for b in boxes)
        un = any(b[0] in UNK and vis(b, *reg) >= MV for b in boxes)
        keep = 1.0 if (k != '수평선' or kn) else T['neg_keep'].get(r.split, 1.0)
        cnt[g]['tiles'] += keep; cnt[g]['tiles_unk'] += keep * un
    for c in has: cnt[g]['fr_' + c] += 1
    if '어망부표' in has: cnt[g].setdefault('clips_float', set()).add(r.clip_id) if False else None
fl = fr.copy()
order = ['train', 'val', 'test', 'daecheon2', 'yeosu7', 'yeosu8']
print('분할      프레임   선박    어망부표(프레임)   기타부유물  등대  부표   미지 30%+ 타일 / 전체 타일')
for g in order:
    c = cnt[g]
    print(f"{g:9s} {c['frames']:6d} {c['선박']:7d} {c['어망부표']:6d} ({c['fr_어망부표']:5d})   {c['기타부유물']:6d} {c['등대']:5d} {c['부표']:5d}   {c['tiles_unk']:7.0f} / {c['tiles']:7.0f} ({c['tiles_unk'] / c['tiles']:.1%})")
print('\n탐지기 입력에서 가장 크게 보이는 높이 (원본 높이 중앙값 → 입력 높이 중앙값, 8 px 미만, 16 px 미만, 주 입력 비율)')
for c in KNOWN:
    for g in order:
        a = st[g][c]
        if not a: continue
        h = np.array([x[0] for x in a]); e = np.array([x[1] for x in a]); k = collections.Counter(x[2] for x in a)
        n = len(a)
        print(f"{c:5s} {g:9s} n={n:6d}  원본 {np.median(h):5.0f} → 입력 {np.median(e):5.1f} px   <8: {np.mean(e < 8):5.1%}  <16: {np.mean(e < 16):5.1%}   " +
              ' '.join(f"{kk} {k[kk] / n:.0%}" for kk in ('수평선', '근거리', '전체', '없음') if k[kk]))
