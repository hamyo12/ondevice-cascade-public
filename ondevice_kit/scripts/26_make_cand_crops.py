"""탐지기 후보 박스로 VLM crop 을 만든다 (개선안 6.4 E3: 평가 클립 전체의 후보 crop).

- 24_detect_frames.py 출력에서 conf ≥ --conf-min 인 박스가 후보다. crop 모양은 12_make_vlm_crops.py 와 같다
  (한 변 = max(박스 가로, 세로) × context, 하한 min_side, size×size).
- 정답 짝: 후보마다 IoU 가 가장 큰 정답 박스(모든 클래스)를 찾아 IoU ≥ --iou 이면 그 클래스(kind=object), 아니면 배경(kind=background, gt_cls=_background).
  32_vlm_run.py·33_vlm_score.py 가 그대로 읽는다(crop_id, kind, gt_cls, h_px, size_bin, k).
- 함께 쓰는 것: gt_objects.csv(평가 프레임의 정답 박스 전부, 장면 포함) — 34_trigger_sim.py 의 놓침률 분모.
- meta.json 의 held_out 은 data.yaml held_out[class_mode](탐지기가 이름을 붙이지 않는 클래스, 2026-10-27).

출력: {out}/crops/c*.jpg, {out}/crops.csv, {out}/gt_objects.csv, {out}/meta.json
사용: python scripts/26_make_cand_crops.py --det outputs/det/ship2_mix_yolo11n_test.csv.gz --out vlm_cand/ship2_mix_yolo11n_test [--conf-min 0.05]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, crop_square, load_yaml, parse_voc, size_bin  # noqa: E402

CFG = load_yaml('data.yaml')
C = CFG['crops']


def iou_mat(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    return inter / (((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None] - inter + 1e-9)


def work(job):
    env_data, out, r, cands, iou_thr = job
    gt, _ = parse_voc(os.path.join(env_data, r['label']))
    gb = np.array([g[1:] for g in gt], float).reshape(-1, 4)
    rows = []
    if not len(cands):
        return rows
    img = cv2.imread(os.path.join(env_data, r['image']))
    db = np.array([[c['x1'], c['y1'], c['x2'], c['y2']] for c in cands], float)
    M = iou_mat(db, gb) if len(gb) else np.zeros((len(db), 0))
    for i, c in enumerate(cands):
        j = int(np.argmax(M[i])) if len(gb) else -1
        hit = j >= 0 and M[i, j] >= iou_thr
        side = max(max(c['x2'] - c['x1'], c['y2'] - c['y1']) * C['context'], C['min_side'])
        cimg, x0, y0, s = crop_square(img, (c['x1'] + c['x2']) / 2, (c['y1'] + c['y2']) / 2, side)
        cv2.imwrite(os.path.join(out, 'crops', c['crop_id'] + '.jpg'),
                    cv2.resize(cimg, (C['size'], C['size']), interpolation=cv2.INTER_CUBIC if s < C['size'] else cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        others = sum(1 for k, g in enumerate(gt) if k != j and g[1] < x0 + s and g[3] > x0 and g[2] < y0 + s and g[4] > y0)
        h = c['y2'] - c['y1']
        rows.append(dict(c, kind='object' if hit else 'background', gt_cls=gt[j][0] if hit else '_background',
                         gt_i=j if hit else -1, gt_iou=round(float(M[i, j]), 3) if j >= 0 else 0.0, h_px=round(h, 1),
                         size_bin=size_bin(h, C['size_bins']), crop_x0=x0, crop_y0=y0, crop_side=s, k=round(C['size'] / s, 3),
                         other_boxes_in_crop=others))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', default=os.path.join(KIT, 'splits', 'frames.csv'))
    ap.add_argument('--env-data', default=CFG['env_data'])
    ap.add_argument('--conf-min', type=float, default=0.05)
    ap.add_argument('--iou', type=float, default=0.3, help='후보–정답 짝 IoU (개선안 6.5 놓침률 정의, 제안)')
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()

    meta = json.load(open(os.path.splitext(a.det.replace('.gz', ''))[0] + '.json'))
    det = pd.read_csv(a.det)
    fr = pd.read_csv(a.splits, dtype=str, keep_default_na=False)
    fr = fr[fr.split.isin(meta['sets'].split(','))]
    if meta['frames'] < len(fr):
        print(f'주의: 탐지한 프레임 {meta["frames"]} < 분할 {len(fr)}. 박스가 있는 프레임만 쓴다(시험용)')
        fr = fr[[k in set(zip(det.env, det.stem)) for k in zip(fr.env, fr.stem)]]
    cand = det[det.conf >= a.conf_min].reset_index(drop=True)
    cand.insert(0, 'crop_id', [f'c{i:06d}' for i in range(len(cand))])
    cand = cand.rename(columns={'kind': 'det_kind', 'cls': 'det_cls', 'conf': 'det_conf'})
    by = {k: g.to_dict('records') for k, g in cand.groupby(['env', 'stem'])}
    os.makedirs(os.path.join(a.out, 'crops'), exist_ok=True)
    jobs = [(a.env_data, a.out, r, by.get((r['env'], r['stem']), []), a.iou) for r in fr.to_dict('records')]
    rows = []
    with Pool(a.jobs) as p:
        for rs in p.imap_unordered(work, [j for j in jobs if j[3]], chunksize=4):
            rows += rs
    out = pd.DataFrame(rows).sort_values('crop_id')
    out.to_csv(os.path.join(a.out, 'crops.csv'), index=False, encoding='utf-8', float_format='%.4f')

    g = []
    for r in fr.itertuples():
        for i, (n, x1, y1, x2, y2) in enumerate(parse_voc(os.path.join(a.env_data, r.label))[0]):
            g.append(dict(env=r.env, stem=r.stem, scene=r.scene, gt_i=i, gt_cls=n, x1=x1, y1=y1, x2=x2, y2=y2, h=y2 - y1))
    pd.DataFrame(g).to_csv(os.path.join(a.out, 'gt_objects.csv'), index=False, encoding='utf-8')
    m = dict(det=os.path.abspath(a.det), sets=meta['sets'], frames=len(fr), scenes=fr.scene.nunique(), conf_min=a.conf_min, iou=a.iou,
             crops=len(out), crop=C, class_mode=CFG['class_mode'], held_out=CFG['held_out'][CFG['class_mode']])
    json.dump(m, open(os.path.join(a.out, 'meta.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(m, ensure_ascii=False))
    print(out.groupby(['kind', 'gt_cls']).size().to_string())


if __name__ == '__main__':
    main()
