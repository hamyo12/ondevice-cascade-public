"""탐지기의 박스 높이 구간별 recall 과 오검출 수 (개선안 6.5: 크기 구간 ≤16, 16–32, >32 px).

- 테스트(또는 other) 타일에서 예측과 정답을 IoU 로 짝짓는다(탐욕적, 신뢰도 높은 순).
- 높이 구간은 원본 프레임 기준이다. 수평선 타일은 배율 1 이라 타일 높이와 같고, 근거리 타일·전체 타일은 manifest 의 scale(세로 배율)로 나눠 되돌린다.
- --oracle: 정답을 예측으로 넣어 짝짓기 코드만 점검한다(recall 1.0, 오검출 0 이 나와야 한다).

사용: python scripts/22_eval_sizes.py --dataset datasets/ship1 --split test --weights best.pt [--conf 0.25] [--iou 0.5] [--kind band]
     python scripts/22_eval_sizes.py --dataset datasets/ship1 --split test --oracle
"""
import argparse
import os

import numpy as np
import pandas as pd

BINS = [0, 16, 32, 1e9]
NAMES = ['≤16', '16–32', '>32']


def read_labels(path, w, h):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 5))
    a = np.loadtxt(path, ndmin=2)
    c, cx, cy, bw, bh = a.T
    return np.stack([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1)


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--weights', default='')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--kind', default='all', choices=['all', 'band', 'near', 'full'])
    ap.add_argument('--oracle', action='store_true')
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()

    man = pd.read_csv(os.path.join(a.dataset, 'manifest.csv'))
    man = man[man.split == a.split]
    if a.kind != 'all':
        man = man[man.kind == a.kind]
    img_dir = os.path.join(a.dataset, 'images', a.split)
    lab_dir = os.path.join(a.dataset, 'labels', a.split)
    model = None
    if not a.oracle:
        from ultralytics import YOLO
        model = YOLO(a.weights)

    rows, n_fp = [], 0
    tiles = man.to_dict('records')
    for s in range(0, len(tiles), a.batch):
        chunk = tiles[s:s + a.batch]
        paths = [os.path.join(img_dir, t['tile'] + '.jpg') for t in chunk]
        if model is not None:
            res = model.predict(paths, conf=a.conf, verbose=False)
        for j, t in enumerate(chunk):
            if pd.notna(t.get('out_w')):   # 타일 크기(manifest). out_w 가 없는 이전 manifest 는 4K 가정으로 계산
                w, h = int(t['out_w']), int(t['out_h'])
            else:
                w, h = (640, 640) if t['kind'] == 'band' else (int(round(3840 * t['scale'])), int(round(2160 * t['scale'])))
            gt = read_labels(os.path.join(lab_dir, t['tile'] + '.txt'), w, h)
            if a.oracle:
                pr = np.concatenate([gt[:, 1:], np.ones((len(gt), 1)), gt[:, :1]], 1) if len(gt) else np.zeros((0, 6))
            else:
                b = res[j].boxes
                pr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 6))
            matched = np.zeros(len(gt), bool)
            used = np.zeros(len(pr), bool)
            if len(gt) and len(pr):
                M = iou(pr[:, :4], gt[:, 1:5])
                for pi in np.argsort(-pr[:, 4]):
                    cand = np.where((M[pi] >= a.iou) & ~matched & (gt[:, 0] == pr[pi, 5]))[0]
                    if len(cand):
                        gi = cand[np.argmax(M[pi, cand])]
                        matched[gi] = used[pi] = True
            n_fp += int((~used).sum())
            for gi in range(len(gt)):
                h_orig = (gt[gi, 4] - gt[gi, 2]) / t['scale']
                rows.append(dict(tile=t['tile'], kind=t['kind'], cls=int(gt[gi, 0]), h=h_orig, hit=bool(matched[gi])))
    d = pd.DataFrame(rows)
    d['bin'] = pd.cut(d.h, BINS, labels=NAMES)
    print(f'split={a.split} kind={a.kind} conf={a.conf} IoU={a.iou} 타일 {len(tiles)} 정답 {len(d)} 오검출 {n_fp}')
    print(d.groupby(['kind', 'cls', 'bin'], observed=True).hit.agg(['size', 'mean']).round(3).to_string())


if __name__ == '__main__':
    main()
