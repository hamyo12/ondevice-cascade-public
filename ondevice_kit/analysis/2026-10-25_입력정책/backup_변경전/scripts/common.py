"""키트 공통 함수: 설정·인덱스·라벨·수평선 읽기."""
import gzip
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yaml

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yaml(name):
    with open(os.path.join(KIT, 'configs', name), encoding='utf-8') as f:
        return yaml.safe_load(f)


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


def image_path(env_data, row):
    return os.path.join(env_data, row['image'])


def label_path(env_data, row):
    return os.path.join(env_data, row['label'])
