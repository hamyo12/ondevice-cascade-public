"""키트 공통 함수: 설정·인덱스·라벨·수평선 읽기, crop, 위험 규칙, Ultralytics DataLoader 워커 풀기."""
import gzip
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yaml

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yaml(name):
    """configs/{name} 을 읽는다. env_data 가 상대경로면 키트 폴더 기준으로 푼다.
    환경변수 CLASS_MODE 가 있으면 data.yaml 의 class_mode 를 덮어쓴다(2026-10-27). 다른 클래스 모드의 타일을 만들거나 그 모델을 평가할 때
    설정 파일을 고치지 않고 `CLASS_MODE=ship3o python scripts/11_build_yolo_tiles.py ...` 처럼 쓴다. 돌고 있는 학습은 dataset.yaml 을 읽어 영향이 없다."""
    with open(os.path.join(KIT, 'configs', name), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if isinstance(cfg, dict) and isinstance(cfg.get('env_data'), str):
        cfg['env_data'] = os.path.normpath(os.path.join(KIT, cfg['env_data']))
    if name == 'data.yaml' and os.environ.get('CLASS_MODE'):
        m = os.environ['CLASS_MODE']
        if m not in cfg['class_modes']:
            raise KeyError(f'CLASS_MODE={m} 는 data.yaml class_modes 에 없다: {list(cfg["class_modes"])}')
        cfg['class_mode'] = m
    return cfg


def load_index(env_data, envs=None):
    """env_data/index.csv 를 읽는다. 문자열 그대로 읽어 빈 값이 NaN 이 되지 않게 한다."""
    idx = pd.read_csv(os.path.join(env_data, 'index.csv'), dtype=str, keep_default_na=False)
    if envs is not None:
        idx = idx[idx.env.isin(envs)]
    return idx


def parse_voc(path):
    """AI-Hub BOX VOC XML → [(클래스명, x1, y1, x2, y2)], (W, H). 클래스명의 BOM 을 지운다(진행기록 S9)."""
    root = ET.parse(path).getroot()
    size = root.find('size')
    W = int(size.findtext('width')) if size is not None else 3840
    H = int(size.findtext('height')) if size is not None else 2160
    out = []
    for o in root.iter('object'):
        name = (o.findtext('name') or '').replace('﻿', '').strip()
        b = o.find('bndbox')
        if b is None:
            continue
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        if x2 > x1 and y2 > y1:
            out.append((name, x1, y1, x2, y2))
    return out, (W, H)


def load_horizons(env):
    """data/horizons/{env}.jsonl.gz → {stem: (xs, ys, inlier)}. aa_roi 의 자동 검출 결과(BOX 프레임)."""
    p = os.path.join(KIT, 'data', 'horizons', f'{env}.jsonl.gz')
    out = {}
    if not os.path.exists(p):
        return out
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            out[r['frame_id']] = (np.asarray(r['xs'], np.float64), np.asarray(r['ys'], np.float64), r.get('inlier'))
    return out


def horizon_y(hz, x):
    xs, ys, _ = hz
    return float(np.interp(x, xs, ys))


def band_tiles(W, H, hz, T):
    """수평선 타일 왼쪽 위 좌표 [(x0, y0)]. 가로 n 등분 칸의 가운데 x 에서 수평선 + band_offset 을 세로 중심으로 둔다(축 정렬).
    수평선이 없으면 프레임 세로 가운데 + band_offset.
    n = min(n_band, round(W / size)): 4K 3840 → 6, 2048(PoLaRIS)·1920(SMD) → 3, 1278(MODS) → 2 (개선안 2.1 평가 클립 해상도)."""
    S, out = T['size'], []
    n = min(T['n_band'], max(1, int(round(W / S))))
    for i in range(n):
        xc = (i + 0.5) * W / n
        x0 = int(round(min(max(xc - S / 2, 0), W - S)))
        yc = (horizon_y(hz, xc) if hz is not None else H / 2) + T.get('band_offset', 0)
        out.append((x0, int(round(min(max(yc - S / 2, 0), H - S)))))
    return out


def near_layout(W, H, bands, T):
    """근거리 타일 배치. 수평선 타일 아래 ~ 프레임 바닥(수평선 타일과 overlap_px 겹침)을 배율 s 로 줄이고, 폭 size 조각 n 개로 나눠 위아래로 쌓는다.
    반환: dict(y_top, s, strips=[(원본 x0, 원본 폭)], strip_h, gap, out_w, out_h) 또는 None(만들지 않음).
    배율은 max_scale 에서 시작해 쌓은 높이가 size 를 넘지 않을 때까지 줄인다."""
    N = T.get('near') or {}
    if not N.get('enabled'):
        return None
    S = T['size']
    y_top = max(min(y0 + S for _, y0 in bands) - N['overlap_px'], 0)
    rh = H - y_top
    if rh < N['min_region_px']:
        return None
    s = N['max_scale']
    while True:
        ws, hs = W * s, int(round(rh * s))
        n = max(int(np.ceil(ws / S)), 1)
        if n * hs + (n - 1) * N['gap_px'] <= S or s < 0.05:
            break
        s *= 0.95
    sw = min(S, ws)                                   # 조각 폭(타일 px). 줄인 폭이 size 보다 좁으면 한 조각
    xs = np.linspace(0, ws - sw, n) if n > 1 else [0.0]
    return dict(y_top=y_top, s=s, strips=[(x / s, sw / s) for x in xs], strip_h=hs, gap=N['gap_px'],
                out_w=int(round(sw)), out_h=n * hs + (n - 1) * N['gap_px'])


def make_near_tile(img, nl):
    """near_layout 대로 근거리 타일 한 장을 만든다. 조각마다 줄인 뒤 회색 줄을 사이에 두고 위아래로 쌓는다.
    반환: (타일, [(원본 x0, 원본 x1, 타일 안 세로 위치)]). 학습 타일(11)과 Pi 측정(41)이 같이 쓴다."""
    import cv2
    H, W = img.shape[:2]
    tile = np.full((nl['out_h'], nl['out_w'], 3), 114, np.uint8)
    parts = []
    for j, (sx0, sw) in enumerate(nl['strips']):
        xa, xb = int(round(sx0)), min(int(round(sx0 + sw)), W)
        oy = j * (nl['strip_h'] + nl['gap'])
        tile[oy:oy + nl['strip_h']] = cv2.resize(img[nl['y_top']:H, xa:xb], (nl['out_w'], nl['strip_h']), interpolation=cv2.INTER_AREA)
        parts.append((xa, xb, oy))
    return tile, parts


def letterbox(img, s=640):
    """긴 변을 s 로 맞춰 s×s 가운데에 두고 나머지를 회색(114)으로 채운다(Ultralytics 와 같은 규약)."""
    import cv2
    h, w = img.shape[:2]
    r = s / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((s, s, 3), 114, np.uint8)
    top, left = (s - nh) // 2, (s - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def image_path(env_data, row):
    return os.path.join(env_data, row['image'])


def label_path(env_data, row):
    return os.path.join(env_data, row['label'])


def unpin_workers():
    """DataLoader 워커가 전체 CPU 를 쓰게 한다.
    cv2 를 torch 보다 먼저 import 하면(ultralytics 가 그렇다) 워커가 CPU 2개(0·64, 물리 코어 1개)에 묶인다.
    Ultralytics 의 학습·평가(val) DataLoader 를 쓰기 전에 부른다.
    2026-10-26 확인: 학습 두 개의 워커 96개가 이 둘을 나눠 써 에폭당 26분, 워커를 풀면 자료 읽기 약 712장/s(풀기 전 약 53장/s)."""
    import ultralytics.data.build as B
    seed = B.seed_worker

    def init(wid):
        os.sched_setaffinity(0, range(os.cpu_count()))
        seed(wid)
    B.seed_worker = init


def size_bin(h, edges):
    """박스 높이 → 구간 이름(예: edges [16, 32, 64, 128] → '≤16', '16–32', …, '>128')."""
    for i, e in enumerate(edges):
        if h <= e:
            return f'≤{e}' if i == 0 else f'{edges[i - 1]}–{e}'
    return f'>{edges[-1]}'


def crop_square(img, cx, cy, side):
    """(cx, cy) 가운데 한 변 side 정사각형. 프레임 경계에 걸리면 안쪽으로 민다. 반환: (crop, x0, y0, side)."""
    H, W = img.shape[:2]
    side = int(round(min(side, H, W)))
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    return img[y0:y0 + side, x0:x0 + side], x0, y0, side


def risk_of(key, box_h, below_px, R):
    """범주 key + 박스 기하 → 위험 등급 (configs/risk_rules.yaml, 개선안 2.4).
    등급: critical(사람) · obstacle(어망부표·부유물) · near(근접 선박) · caution(항로표지, 속성 질의 전) · watch(먼 선박) · hold(판단 불가) · none.
    below_px: 박스 아래 끝이 수평선보다 아래로 떨어진 거리(px). 수평선이 없으면 NaN 이고 박스 높이만 본다."""
    rule = (R['category'].get(key) or {'risk': 'none'})['risk']
    if rule == 'by_geometry':
        g = R['geometry']
        near = box_h >= g['near_box_h_px'] or (below_px == below_px and below_px >= g['near_below_horizon_px'])
        return 'near' if near else 'watch'
    return {'by_attributes': 'caution'}.get(rule, rule)
