"""MODS → E4 클립 형식 변환 (2026-11-01, 남은실험 R4·R5). 44_e4_run.py · 45_e4_score.py 가 읽는다.

MODS(Bovcon et al. 2022): 94 시퀀스, 왼쪽 카메라 1278×958, 10 fps 영상에서 10장마다 1장(= 1 fps) 라벨.
  mods.json  dataset.sequences[].frames[]: image_file_name, roll/pitch/yaw, exhaustive, obstacles[{type, bbox(xywh)}], water_edges[{x_axis, y_axis}]
  sequences/<seq>/imus/<frame>L.png : IMU 로 계산한 수평선 아래 마스크(1 = 아래). 열마다 첫 1 의 행이 IMU 수평선이다
  sequences/<seq>/ignore_mask.png   : 자기 배 선체 등 무시 영역(채널 0 > 0)

출력(--out, 기본 data/mods):
  clips/<seq>.jsonl  프레임마다 한 줄: frame_id(<seq>/<stem>), image(MODS 폴더 기준 상대경로), t(초, 첫 프레임 0), exhaustive,
                     imu_hz{xs, ys}(직선 두 점) 또는 null, gt_hz{xs, ys}(물가선 폴리라인, 연안이면 해안선) 또는 null,
                     boxes[[cls, type, x1, y1, x2, y2, ignore]] — cls 는 configs/e4.yaml mods_class_map(ship→vessel, person→person, other→other, negative→ignore),
                     ignore 는 박스 가운데가 무시 영역 안이면 1
  sequences.csv      시퀀스별 프레임 수 · 길이 · 클래스별 박스 수 · IMU 수평선 있는 비율
  --pack ZIP         고른 시퀀스의 왼쪽 프레임 + clips 를 Pi 브라우저 업로드용 zip 하나로 묶는다(zip 안 경로: mods_e4/...)
                     --seqs a,b,... 로 직접 고르거나 --pick-frames N 으로 사람 · 기타 물체가 많은 시퀀스부터 카메라를 섞어 N 프레임까지 고른다

사용: python scripts/50_mods_convert.py --mods ../data/MODS [--out data/mods] [--pack ../pi_bundle/mods_e4.zip --pick-frames 900]
"""
import argparse
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, load_yaml  # noqa: E402

E4 = load_yaml('e4.yaml')
CMAP = E4['mods_class_map']


def imu_line(mask_path, W):
    """IMU 마스크 → 직선 (xs[0, W-1], ys) 또는 None. 열마다 첫 1 의 행을 모아 최소제곱 직선. 마스크가 비거나 꽉 차면 None."""
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    has = m.any(0)
    first = np.argmax(m > 0, 0).astype(float)
    ok = has & (first > 0)
    if ok.sum() < m.shape[1] * 0.2:
        return None
    x = np.nonzero(ok)[0][::4]
    a, b = np.polyfit(x, first[x], 1)
    return dict(xs=[0, W - 1], ys=[round(float(b), 1), round(float(a * (W - 1) + b), 1)])


def gt_edge(f):
    xs, ys = [], []
    for we in f.get('water_edges', []):
        xs += list(we.get('x_axis', []))
        ys += list(we.get('y_axis', []))
    if len(xs) < 2:
        return None
    o = np.argsort(xs, kind='stable')
    x, y = np.asarray(xs, float)[o], np.asarray(ys, float)[o]
    ux = np.unique(x)
    uy = np.array([y[x == v].min() for v in ux])    # 같은 x 에 여러 점이면 위쪽(작은 y)
    return dict(xs=ux.round(1).tolist(), ys=uy.round(1).tolist()) if len(ux) >= 2 else None


def convert(root, out):
    data = json.load(open(os.path.join(root, 'mods.json'), encoding='utf-8'))['dataset']
    os.makedirs(os.path.join(out, 'clips'), exist_ok=True)
    rows = []
    for s in data['sequences']:
        rel = s['path'].strip('/')
        seq = rel.split('/')[0]
        sdir = os.path.join(root, 'sequences', seq)
        igp = os.path.join(sdir, 'ignore_mask.png')                 # stru02 일부는 없다
        ig = cv2.imread(igp, cv2.IMREAD_UNCHANGED) if os.path.exists(igp) else None
        ig = (ig[..., 0] if ig is not None and ig.ndim == 3 else ig)
        recs, n0, cnt, n_imu = [], None, {}, 0
        for f in s['frames']:
            fn = f['image_file_name']
            stem = os.path.splitext(fn)[0]
            if not stem.endswith('L'):
                continue
            ip = os.path.join('sequences', rel, fn)
            if not os.path.exists(os.path.join(root, ip)):
                continue
            num = int(''.join(ch for ch in stem if ch.isdigit()))
            n0 = num if n0 is None else n0
            if not rows and not recs:
                H, W = cv2.imread(os.path.join(root, ip)).shape[:2]
            imu = imu_line(os.path.join(sdir, 'imus', stem + '.png'), W)
            n_imu += imu is not None
            boxes = []
            for o in f.get('obstacles', []):
                x, y, w, h = (float(v) for v in o['bbox'])
                cls = CMAP.get(o.get('type'), 'other')
                cx, cy = int(min(max(x + w / 2, 0), W - 1)), int(min(max(y + h / 2, 0), H - 1))
                ign = int(cls == 'ignore' or (ig is not None and ig.shape[:2] == (H, W) and ig[cy, cx] > 0))
                boxes.append([cls, o.get('type'), round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1), ign])
                k = cls if not ign else 'ignore'
                cnt[k] = cnt.get(k, 0) + 1
            recs.append(dict(frame_id=f'{seq}/{stem}', image=ip, t=round((num - n0) / 10.0, 2), exhaustive=int(f.get('exhaustive', 1)),
                             roll=f.get('roll'), pitch=f.get('pitch'), imu_hz=imu, gt_hz=gt_edge(f), boxes=boxes))
        if not recs:
            continue
        with open(os.path.join(out, 'clips', seq + '.jsonl'), 'w', encoding='utf-8') as fo:
            for r in recs:
                fo.write(json.dumps(r, ensure_ascii=False) + '\n')
        rows.append(dict(seq=seq, camera=seq.split('-')[0], frames=len(recs), dur_s=recs[-1]['t'], W=W, H=H,
                         vessel=cnt.get('vessel', 0), person=cnt.get('person', 0), other=cnt.get('other', 0), ignore=cnt.get('ignore', 0),
                         imu_ok=round(n_imu / len(recs), 3)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'sequences.csv'), index=False)
    print(f'시퀀스 {len(df)}개, 프레임 {df.frames.sum()}장, 길이 {df.dur_s.sum() / 60:.0f}분, '
          f'박스 vessel {df.vessel.sum()} · person {df.person.sum()} · other {df.other.sum()} · 무시 {df.ignore.sum()}, IMU 수평선 {np.average(df.imu_ok, weights=df.frames):.2f}')
    return df


def pick(df, n_frames):
    """사람 있는 시퀀스 → 기타 물체 밀도 높은 순, 카메라를 돌아가며 n_frames 까지."""
    d = df.assign(dens=(df.other + df.person * 20) / df.frames).sort_values(['person', 'dens'], ascending=False)
    by_cam = {c: list(g.seq) for c, g in d.groupby('camera', sort=False)}
    out, tot = [], 0
    while tot < n_frames and any(by_cam.values()):
        for c in list(by_cam):
            if by_cam[c] and tot < n_frames:
                s = by_cam[c].pop(0)
                out.append(s)
                tot += int(df.set_index('seq').frames[s])
    return out


def pack(root, out, seqs, zpath):
    os.makedirs(os.path.dirname(os.path.abspath(zpath)), exist_ok=True)
    n = 0
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_STORED) as z:
        for s in seqs:
            z.write(os.path.join(out, 'clips', s + '.jsonl'), f'mods_e4/clips/{s}.jsonl')
            for line in open(os.path.join(out, 'clips', s + '.jsonl'), encoding='utf-8'):
                ip = json.loads(line)['image']
                z.write(os.path.join(root, ip), f'mods_e4/{ip}')
                n += 1
        z.writestr('mods_e4/seqs.txt', '\n'.join(seqs) + '\n')
    print(f'{zpath}: 시퀀스 {len(seqs)}개, 프레임 {n}장, {os.path.getsize(zpath) / 1e6:.0f} MB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mods', default=os.path.join(KIT, '..', 'data', 'MODS'))
    ap.add_argument('--out', default=os.path.join(KIT, 'data', 'mods'))
    ap.add_argument('--pack', default='')
    ap.add_argument('--seqs', default='')
    ap.add_argument('--pick-frames', type=int, default=900)
    a = ap.parse_args()
    df = convert(a.mods, a.out)
    if a.pack:
        seqs = [s for s in a.seqs.split(',') if s] or pick(df, a.pick_frames)
        print(df.set_index('seq').loc[seqs, ['camera', 'frames', 'vessel', 'person', 'other', 'imu_ok']].to_string())
        pack(a.mods, a.out, seqs, a.pack)


if __name__ == '__main__':
    main()
