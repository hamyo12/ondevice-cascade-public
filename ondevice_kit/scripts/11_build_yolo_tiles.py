"""4K 원본에서 YOLO 학습용 640 타일과 라벨을 만든다 (개선안 2.1: 수평선 타일 6장 + 근거리 타일 1장 + 전체 타일 1장).

- 수평선 타일: 가로로 n_band 등분한 각 칸의 가운데 x 에서 수평선 높이 + band_offset 을 세로 중심으로 size×size 를 자른다
  (축 정렬, 워프 없음). 수평선이 없으면(검출 실패) 프레임 세로 가운데 + band_offset 을 쓴다.
- 근거리 타일: 수평선 타일 아래 ~ 프레임 바닥을 near.max_scale 이하로 줄여 폭 size 조각으로 나누고 위아래로 쌓은 한 장
  (4K → 640×약 340). 수평선 타일 아래 남은 높이가 작으면(1080p 등) 만들지 않는다. 배치는 common.near_layout.
- 전체 타일: 프레임 전체를 긴 변 size 로 줄인 한 장(16:9 → 640×360). YOLO 가 학습 때 레터박스한다.
- 라벨: configs/data.yaml 의 class_mode 에 있는 클래스만 남긴다. 나머지 객체는 배경이 된다(미지 객체).
- 객체 없는 수평선 타일은 neg_keep 확률로만 남긴다. 근거리 타일·전체 타일은 항상 남긴다(파도·윤슬 음성 표본).
- exclude_unknown.sets(train·val)에서는 학습 외 클래스 박스가 min_visible 이상 보이는 타일을 만들지 않는다(종류 무관).
  그 물체가 배경으로 학습되면 미지 후보가 덜 나오기 때문이다(입력정책 기록 5.2). 뺀 수는 끝에 출력한다.

출력(Ultralytics 형식): {out}/images/{split}/*.jpg, {out}/labels/{split}/*.txt, {out}/manifest.csv, {out}/dataset.yaml
사용: python scripts/11_build_yolo_tiles.py --splits splits/frames.csv --out datasets/ship1 [--env-data PATH] [--limit N] [--jobs 16]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import band_tiles, load_horizons, load_yaml, make_near_tile, near_layout, parse_voc  # noqa: E402

CFG = load_yaml('data.yaml')
T = CFG['tiles']
CLS = CFG['class_modes'][CFG['class_mode']]
EX = T.get('exclude_unknown') or {}
_HZ = {}


def _init(envs):
    for e in envs:
        _HZ[e] = load_horizons(e)


def yolo_lines(boxes, x0, y0, tw, th, sx=1.0, sy=1.0, oy=0, out_w=None, out_h=None):
    """원본 좌표 박스를 타일 좌표로 옮기고 잘라 YOLO 줄로 바꾼다. (sx, sy) 는 타일 축소 배율.
    oy 는 타일 안에서 이 영역이 놓이는 세로 위치(근거리 타일의 쌓은 조각), out_w·out_h 는 타일 전체 크기(정규화 기준)."""
    out_w, out_h = out_w or tw, out_h or th
    lines = []
    for name, x1, y1, x2, y2 in boxes:
        if name not in CLS:
            continue
        a = (x2 - x1) * (y2 - y1)
        cx1, cy1 = max(x1, x0), max(y1, y0)
        cx2, cy2 = min(x2, x0 + tw / sx), min(y2, y0 + th / sy)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        if (cx2 - cx1) * (cy2 - cy1) < T['min_visible'] * a:
            continue
        bx1, by1, bx2, by2 = (cx1 - x0) * sx, (cy1 - y0) * sy + oy, (cx2 - x0) * sx, (cy2 - y0) * sy + oy
        if bx2 - bx1 < T['min_box_px'] or by2 - by1 < T['min_box_px']:
            continue
        lines.append(f'{CLS[name]} {(bx1 + bx2) / 2 / out_w:.6f} {(by1 + by2) / 2 / out_h:.6f} {(bx2 - bx1) / out_w:.6f} {(by2 - by1) / out_h:.6f}')
    return lines


def has_unknown(boxes, x0, y0, x1, y1):
    """학습 외 클래스 박스가 영역 (x0, y0)–(x1, y1) 에 원래 면적의 exclude_unknown.min_visible 이상 보이면 True."""
    for name, bx1, by1, bx2, by2 in boxes:
        if name in CLS:
            continue
        iw, ih = min(bx2, x1) - max(bx1, x0), min(by2, y1) - max(by1, y0)
        if iw > 0 and ih > 0 and iw * ih >= EX['min_visible'] * (bx2 - bx1) * (by2 - by1):
            return True
    return False


def work(job):
    env_data, out, r, seed = job
    rng = np.random.default_rng(seed)
    img = cv2.imread(os.path.join(env_data, r['image']))
    if img is None:
        return [dict(stem=r['stem'], error='read_fail')]
    H, W = img.shape[:2]
    boxes, _ = parse_voc(os.path.join(env_data, r['label']))
    hz = _HZ.get(r['env'], {}).get(r['stem'])
    inl = None if hz is None else hz[2]
    S = T['size']
    rows = []
    split = r['split']
    ex = split in EX.get('sets', [])
    skipped = 0
    bands = band_tiles(W, H, hz, T)
    for i, (x0, y0) in enumerate(bands):
        if ex and has_unknown(boxes, x0, y0, x0 + S, y0 + S):
            skipped += 1
            continue
        lines = yolo_lines(boxes, x0, y0, S, S)
        if not lines and rng.random() >= T['neg_keep'][split if split in T['neg_keep'] else 'test']:
            continue
        name = f"{r['env']}__{r['stem']}__b{i}"
        cv2.imwrite(os.path.join(out, 'images', split, name + '.jpg'), img[y0:y0 + S, x0:x0 + S], [cv2.IMWRITE_JPEG_QUALITY, T['jpeg_quality']])
        with open(os.path.join(out, 'labels', split, name + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        rows.append(dict(tile=name, env=r['env'], stem=r['stem'], clip_id=r['clip_id'], split=split, kind='band', x0=x0, y0=y0,
                         scale=1.0, out_w=S, out_h=S, n_obj=len(lines), horizon_inlier=inl,
                         low_conf=bool(hz is None or (inl is not None and inl < T['horizon_gate']))))
    nl = near_layout(W, H, bands, T)
    if nl is not None and ex and has_unknown(boxes, 0, nl['y_top'], W, H):
        skipped += 1
        nl = None
    if nl is not None:
        # 근거리 타일: 라벨은 쌓은 조각별로 옮겨 합친다
        tile, parts = make_near_tile(img, nl)
        lines, sy = [], nl['strip_h'] / (H - nl['y_top'])
        for xa, xb, oy in parts:
            sx = nl['out_w'] / (xb - xa)
            lines += yolo_lines(boxes, xa, nl['y_top'], nl['out_w'], nl['strip_h'], sx, sy, oy, nl['out_w'], nl['out_h'])
        name = f"{r['env']}__{r['stem']}__near"
        cv2.imwrite(os.path.join(out, 'images', split, name + '.jpg'), tile, [cv2.IMWRITE_JPEG_QUALITY, T['jpeg_quality']])
        with open(os.path.join(out, 'labels', split, name + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        rows.append(dict(tile=name, env=r['env'], stem=r['stem'], clip_id=r['clip_id'], split=split, kind='near', x0=0, y0=nl['y_top'],
                         scale=sy, out_w=nl['out_w'], out_h=nl['out_h'], n_obj=len(lines), horizon_inlier=inl, low_conf=bool(hz is None)))
    full = T['full_frame']
    if full and ex and has_unknown(boxes, 0, 0, W, H):
        skipped += 1
        full = False
    if full:
        s = S / max(W, H)
        tw, th = int(round(W * s)), int(round(H * s))
        lines = yolo_lines(boxes, 0, 0, tw, th, s, s)
        name = f"{r['env']}__{r['stem']}__full"
        cv2.imwrite(os.path.join(out, 'images', split, name + '.jpg'), cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, T['jpeg_quality']])
        with open(os.path.join(out, 'labels', split, name + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        rows.append(dict(tile=name, env=r['env'], stem=r['stem'], clip_id=r['clip_id'], split=split, kind='full', x0=0, y0=0,
                         scale=s, out_w=tw, out_h=th, n_obj=len(lines), horizon_inlier=inl, low_conf=bool(hz is None)))
    if skipped:
        rows.append(dict(stem=r['stem'], split=split, skipped_unknown=skipped))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--env-data', default=CFG['env_data'])
    ap.add_argument('--sets', default='train,val,test', help='만들 split(쉼표). other 를 넣으면 다른 항구도 만든다')
    ap.add_argument('--limit', type=int, default=0, help='split 마다 앞 N 프레임만(시험용)')
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()

    fr = pd.read_csv(a.splits, dtype=str, keep_default_na=False)
    sets = a.sets.split(',')
    fr = fr[fr.split.isin(sets)]
    if a.limit:
        fr = fr.groupby('split', group_keys=False).head(a.limit)
    for s in sets:
        os.makedirs(os.path.join(a.out, 'images', s), exist_ok=True)
        os.makedirs(os.path.join(a.out, 'labels', s), exist_ok=True)
    jobs = [(a.env_data, a.out, r, CFG['split']['seed'] * 1_000_003 + i) for i, r in enumerate(fr.to_dict('records'))]
    rows = []
    with Pool(a.jobs, initializer=_init, initargs=(sorted(fr.env.unique()),)) as p:
        for k, rs in enumerate(p.imap_unordered(work, jobs, chunksize=8), 1):
            rows += rs
            if k % 2000 == 0:
                print(f'  {k}/{len(jobs)} 프레임', flush=True)
    man = pd.DataFrame(rows)
    sk = man.pop('skipped_unknown') if 'skipped_unknown' in man else None
    if sk is not None:
        print('학습 외 클래스로 뺀 타일:', sk.groupby(man.split).sum().astype(int).to_dict())
        man = man[sk.isna()]
    man.to_csv(os.path.join(a.out, 'manifest.csv'), index=False, encoding='utf-8')
    names = CFG['class_names'][CFG['class_mode']]
    with open(os.path.join(a.out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        f.write(f"# class_mode: {CFG['class_mode']}\npath: {os.path.abspath(a.out)}\n")
        # Ultralytics 는 train·val 키를 요구하고, train/val/test 가 아닌 키(other)는 path 기준으로 풀지 않는다
        for s in sets:
            f.write(f'{s}: images/{s}\n' if s in ('train', 'val', 'test') else f"{s}: {os.path.abspath(os.path.join(a.out, 'images', s))}\n")
        for k in ('train', 'val'):
            if k not in sets:
                f.write(f'{k}: images/{sets[0]}   # 평가 전용 데이터셋이라 Ultralytics 가 요구하는 키만 채운다\n')
        f.write('names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(names)))
    errs = man.get('error')
    print(man.groupby(['split', 'kind']).agg(tiles=('tile', 'size'), with_obj=('n_obj', lambda x: int((x.astype(float) > 0).sum()))).to_string())
    if errs is not None and errs.notna().any():
        print('읽기 실패:', int(errs.notna().sum()))


if __name__ == '__main__':
    main()
