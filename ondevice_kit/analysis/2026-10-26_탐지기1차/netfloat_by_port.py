"""받아 둔 AI-Hub 항구별 어망부표 물량과 모습 (2026-10-26, A+B 분할 결정에 씀).
- 표: 항구별 BOX 프레임의 어망부표 박스 수·클립 수·박스 높이(원본 px).
- 그림: 항구마다 클립이 다른 어망부표 12개(박스 높이 2.5배 crop, 노랑 = 라벨 박스, 아래 숫자 = 박스 높이).
사용: python analysis/2026-10-26_탐지기1차/netfloat_by_port.py --out ../어망부표_항구별예시.jpg
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(KIT, 'scripts'))
from common import load_index, load_yaml, parse_voc  # noqa: E402

ENVS = ['jeongja1', 'daecheon2', 'yeosu5', 'yeosu7', 'yeosu8', 'jeju1']
NF = '어망부표'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(KIT, '..', '어망부표_항구별예시.jpg'))
    ap.add_argument('--per-env', type=int, default=12)
    a = ap.parse_args()
    ed = load_yaml('data.yaml')['env_data']
    idx = load_index(ed, ENVS)
    idx = idx[idx.source == 'aihub_BOX']
    idx = idx[idx.classes.map(lambda s: json.loads(s).get(NF, 0) if s else 0) > 0]
    rows = []
    for r in idx.itertuples():
        for n, x1, y1, x2, y2 in parse_voc(os.path.join(ed, r.label))[0]:
            if n == NF:
                rows.append(dict(env=r.env, cid=r.clip_id, image=r.image, x1=x1, y1=y1, x2=x2, y2=y2, h=y2 - y1))
    b = pd.DataFrame(rows)
    print(b.groupby('env').agg(boxes=('h', 'size'), frames=('image', 'nunique'), clips=('cid', 'nunique'),
                               h_p25=('h', lambda x: x.quantile(.25)), h_med=('h', 'median'), h_p75=('h', lambda x: x.quantile(.75)),
                               le16=('h', lambda x: int((x <= 16).sum()))).reindex(ENVS).round(0).to_string())

    T, lines = 150, []
    for e in ENVS:
        x = b[b.env == e].groupby('cid').sample(1, random_state=0).sample(frac=1, random_state=1).head(a.per_env)
        tiles = []
        for r in x.itertuples():
            img = cv2.imread(os.path.join(ed, r.image))
            s = max(max(r.x2 - r.x1, r.h) * 2.5, 120)
            cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            u, v = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
            crop = img[v:int(min(cy + s / 2, img.shape[0])), u:int(min(cx + s / 2, img.shape[1]))].copy()
            cv2.rectangle(crop, (int(r.x1 - u), int(r.y1 - v)), (int(r.x2 - u), int(r.y2 - v)), (0, 255, 255), max(1, int(s / 150)))
            crop = cv2.resize(crop, (T, T))
            cv2.putText(crop, f'h{int(r.h)}', (3, T - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(crop)
        tiles += [np.zeros((T, T, 3), np.uint8)] * (a.per_env - len(tiles))
        lab = np.full((T, 110, 3), 40, np.uint8)
        cv2.putText(lab, e, (4, T // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        lines.append(np.hstack([lab] + tiles))
    cv2.imwrite(a.out, np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('그림:', os.path.abspath(a.out))


if __name__ == '__main__':
    main()
