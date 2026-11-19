"""VLM 평가용 crop을 만든다 (개선안 2.2·2.4, E2).

- 정답 객체 crop: 테스트 split과 다른 항구의 BOX 박스 전부(모든 클래스)를 후보로 두고, 클래스 × 박스 높이 구간마다 최대
  per_class_bin_cap 개를 무작위로 고른다. crop 한 변 = max(박스 가로, 세로) × context, 하한 min_side. 박스 중심이 가운데.
  프레임 경계에 걸리면 안쪽으로 밀어 넣는다(중심이 조금 어긋날 수 있다). 결과를 size×size 로 줄이거나 늘린다.
- 배경 crop: 객체 없는 무작위 위치(수평선 ±200 px 안, 모든 박스와 겹치지 않음). 정답은 "없음"(none_water·none_land).
- 프롬프트의 {h}·{k}: h = 원본 박스 높이(px), k = size / crop 한 변(확대 배율, 1 미만이면 축소).

출력: {out}/crops/*.jpg, {out}/crops.csv (정답 crop 은 박스 좌표 x1·y1·x2·y2 도 남긴다. 위험 규칙의 기하에 쓴다)
사용: python scripts/12_make_vlm_crops.py --splits splits/frames.csv --out vlm_eval [--sets test,other] [--env-data PATH]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import crop_square, horizon_y, load_horizons, load_yaml, parse_voc, size_bin  # noqa: E402

CFG = load_yaml('data.yaml')
C = CFG['crops']


def bin_of(h):
    return size_bin(h, C['size_bins'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--env-data', default=CFG['env_data'])
    ap.add_argument('--sets', default='test,other')
    a = ap.parse_args()
    rng = np.random.default_rng(C['seed'])
    os.makedirs(os.path.join(a.out, 'crops'), exist_ok=True)

    fr = pd.read_csv(a.splits, dtype=str, keep_default_na=False)
    fr = fr[fr.split.isin(a.sets.split(','))]
    # 1) 후보 박스 목록
    cand = []
    for r in fr.to_dict('records'):
        boxes, _ = parse_voc(os.path.join(a.env_data, r['label']))
        for j, (name, x1, y1, x2, y2) in enumerate(boxes):
            h = y2 - y1
            cand.append(dict(env=r['env'], stem=r['stem'], split=r['split'], image=r['image'], label=r['label'], cls=name, box_i=j,
                             x1=x1, y1=y1, x2=x2, y2=y2, h_px=h, size_bin=bin_of(h), all_boxes=boxes))
    cd = pd.DataFrame(cand)
    pick = []
    for _, g in cd.groupby(['cls', 'size_bin']):
        pick.append(g.iloc[rng.permutation(len(g))[:C['per_class_bin_cap']]])
    sel = pd.concat(pick).reset_index(drop=True)

    rows = []
    for i, r in sel.iterrows():
        img = cv2.imread(os.path.join(a.env_data, r.image))
        side = max(r.x2 - r.x1, r.y2 - r.y1) * C['context']
        side = max(side, C['min_side'])
        cimg, x0, y0, s = crop_square(img, (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, side)
        out = cv2.resize(cimg, (C['size'], C['size']), interpolation=cv2.INTER_CUBIC if s < C['size'] else cv2.INTER_AREA)
        cid = f'g{i:05d}'
        cv2.imwrite(os.path.join(a.out, 'crops', cid + '.jpg'), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        others = sum(1 for k, b in enumerate(r.all_boxes) if k != r.box_i and b[1] < x0 + s and b[3] > x0 and b[2] < y0 + s and b[4] > y0)
        rows.append(dict(crop_id=cid, kind='object', env=r.env, stem=r.stem, split=r.split, gt_cls=r.cls, h_px=round(r.h_px, 1),
                         size_bin=r.size_bin, crop_x0=x0, crop_y0=y0, crop_side=s, k=round(C['size'] / s, 3), other_boxes_in_crop=others,
                         x1=r.x1, y1=r.y1, x2=r.x2, y2=r.y2))

    # 2) 배경 crop
    hz_cache = {}
    frames = fr.sample(frac=1.0, random_state=C['seed']).to_dict('records')
    nb, fi = 0, 0
    while nb < C['n_background'] and fi < len(frames) * 3:
        r = frames[fi % len(frames)]
        fi += 1
        if r['env'] not in hz_cache:
            hz_cache[r['env']] = load_horizons(r['env'])
        hz = hz_cache[r['env']].get(r['stem'])
        if hz is None:
            continue
        boxes, (W, H) = parse_voc(os.path.join(a.env_data, r['label']))
        s = int(rng.choice([64, 128, 256]))
        cx = float(rng.uniform(s / 2, W - s / 2))
        cy = horizon_y(hz, cx) + float(rng.uniform(-200, 200))
        x0, y0 = int(cx - s / 2), int(cy - s / 2)
        if y0 < 0 or y0 + s > H or any(b[1] < x0 + s and b[3] > x0 and b[2] < y0 + s and b[4] > y0 for b in boxes):
            continue
        img = cv2.imread(os.path.join(a.env_data, r['image']))
        out = cv2.resize(img[y0:y0 + s, x0:x0 + s], (C['size'], C['size']), interpolation=cv2.INTER_CUBIC)
        cid = f'b{nb:05d}'
        cv2.imwrite(os.path.join(a.out, 'crops', cid + '.jpg'), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(dict(crop_id=cid, kind='background', env=r['env'], stem=r['stem'], split=r['split'], gt_cls='_background',
                         h_px=np.nan, size_bin='', crop_x0=x0, crop_y0=y0, crop_side=s, k=round(C['size'] / s, 3), other_boxes_in_crop=0))
        nb += 1
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, 'crops.csv'), index=False, encoding='utf-8')
    print(out.groupby(['kind', 'gt_cls']).size().to_string())
    print(out[out.kind == 'object'].groupby('size_bin').size().to_string())


if __name__ == '__main__':
    main()
