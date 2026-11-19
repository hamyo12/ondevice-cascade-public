"""ship2 학습 타일 예시 그림과 박스 크기 통계 (2026-10-26).
위: 한 train 프레임에서 실제로 만들어진 타일 전부(없는 타일은 neg_keep·학습 외 클래스로 빠진 것).
아래: 어망부표, 원거리 소형 선박, 배경(객체 없음), 근거리 타일 예시. 빨강 = vessel(0), 하늘 = net_float(1).
사용: python analysis/2026-10-26_학습데이터/show_tiles.py --out ../학습데이터예시_ship2.png
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
D = os.path.join(KIT, 'datasets', 'ship2')
f = lambda n: ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', n, index=1)
COL = {0: (235, 60, 60), 1: (40, 200, 255)}
NAME = {'band': '수평선 타일', 'near': '근거리 타일', 'full': '전체 타일'}


def labels(tile, split='train'):
    p = os.path.join(D, 'labels', split, tile + '.txt')
    return [list(map(float, l.split())) for l in open(p) if l.strip()]


def draw(tile, w, split='train'):
    im = Image.open(os.path.join(D, 'images', split, tile + '.jpg')).convert('RGB')
    W, H = im.size
    s = w / W
    im = im.resize((w, int(round(H * s))), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for c, cx, cy, bw, bh in labels(tile, split):
        x1, y1, x2, y2 = (cx - bw / 2) * W * s, (cy - bh / 2) * H * s, (cx + bw / 2) * W * s, (cy + bh / 2) * H * s
        d.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=COL[int(c)], width=2)
    return im, (W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    m = pd.read_csv(os.path.join(D, 'manifest.csv'))
    t = m[m.split == 'train']

    # 위: 수평선 타일 4장 이상 + 근거리 + 전체가 모두 있는 프레임
    g = t.groupby('stem').kind.agg(list)
    ok = [s for s, k in g.items() if k.count('band') >= 4 and 'near' in k and 'full' in k
          and t[(t.stem == s) & (t.kind == 'near')].n_obj.iloc[0] > 0]
    stem = ok[rng.integers(len(ok))]
    frame = t[t.stem == stem].sort_values('tile')

    # 아래 예시
    band = t[t.kind == 'band']
    cand = band[band.n_obj > 0].sample(4000, random_state=a.seed)
    net = next(r.tile for r in cand.itertuples() if any(int(l[0]) == 1 for l in labels(r.tile)))
    small = next(r.tile for r in cand.itertuples()
                 if (ls := labels(r.tile)) and all(int(l[0]) == 0 for l in ls) and max(l[3] * 640 for l in ls) < 25)
    bg = band[band.n_obj == 0].sample(1, random_state=a.seed).tile.iloc[0]
    near = t[(t.kind == 'near') & (t.n_obj >= 2)].sample(1, random_state=a.seed).tile.iloc[0]

    BG, FG, MUT = (255, 255, 255), (20, 20, 20), (90, 90, 90)
    TW = 400
    canvas = Image.new('RGB', (40 + 5 * (TW + 12), 2000), BG)
    dr = ImageDraw.Draw(canvas)
    y = 20
    dr.text((30, y), f'ship2 학습 타일 예시 (train)   빨강 = vessel(0)   하늘 = net_float(1)', font=f(30), fill=FG)
    y += 56
    dr.text((30, y), f'① 한 프레임에서 만든 타일 전부: {stem}  (총 {len(frame)}장, 빠진 수평선 타일은 객체 없음 → 20%만 남김)',
            font=f(22), fill=FG)
    y += 40
    x, rowh = 30, 0
    for r in frame.itertuples():
        im, (W, H) = draw(r.tile, TW)
        if x + im.width > canvas.width - 20:
            x, y = 30, y + rowh + 50
            rowh = 0
        canvas.paste(im, (x, y))
        dr.text((x, y + im.height + 4), f'{NAME[r.kind]} {r.tile.split("__")[-1]}  {W}×{H}  박스 {int(r.n_obj)}', font=f(17), fill=MUT)
        x += im.width + 12
        rowh = max(rowh, im.height)
    y += rowh + 60
    dr.text((30, y), '② 다른 프레임의 예시', font=f(22), fill=FG)
    y += 40
    x = 30
    for tile, cap in [(net, '어망부표가 있는 수평선 타일'), (small, '원거리 소형 선박(박스 폭 25px 미만)'),
                      (bg, '배경 타일(객체 없음, 라벨 파일 빈 줄)'), (near, '근거리 타일(2줄로 쌓음)')]:
        im, (W, H) = draw(tile, TW)
        canvas.paste(im, (x, y))
        dr.text((x, y + im.height + 4), f'{cap}  {W}×{H}', font=f(17), fill=MUT)
        x += im.width + 12
    y += TW + 50
    # 라벨 파일 예시
    lab = open(os.path.join(D, 'labels', 'train', net + '.txt')).read().strip().splitlines()
    dr.text((30, y), f'③ 라벨 파일 예시: labels/train/{net}.txt   (클래스  중심x  중심y  폭  높이, 모두 타일 크기로 나눈 0~1 값)',
            font=f(20), fill=FG)
    y += 36
    for l in lab[:6]:
        dr.text((50, y), l, font=f(20), fill=MUT)
        y += 30
    canvas = canvas.crop((0, 0, canvas.width, y + 20))
    canvas.save(a.out)
    print('저장:', a.out, canvas.size)
    print('프레임:', stem)
    for k, v in dict(net=net, small=small, bg=bg, near=near).items():
        print(k, v)
    print('라벨 예시:', *lab, sep='\n  ')


if __name__ == '__main__':
    main()
