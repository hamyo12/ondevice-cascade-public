"""MODS 일반화 정리 (2026-11-07): AI-Hub 로 학습한 탐지기(ship3o 11n INT8 xhead)가 MODS 에서 정답을 왜 못 잡나.

입력
- MODS: 서버 전체 재생(탐지기만, 수평선 detect) logs/e4_server/mods_all_det_xhead/dets.jsonl.gz(후보 conf ≥ 0.05) + data/mods/clips/*.jsonl 정답(무시 영역 제외).
- AI-Hub 비교: vlm_cand/ship3o_mix_yolo11n_test(같은 정의: 후보 conf ≥ 0.05, IoU ≥ 0.3 로 정답에 짝) 의 crops.csv · gt_objects.csv.

정답 하나마다 가장 잘 맞는 후보로 나눈다.
- hit: IoU ≥ 0.3 (45_e4_score 의 후보 재현율과 같다)
- merged: IoU < 0.3 이지만 정답 면적의 50% 이상을 덮은 후보가 있고, 그 후보가 다른 정답도 2개 이상(자신 포함) 50% 이상 덮는다 → 여러 물체를 한 박스로 묶음
- oversized: 같은 조건이지만 그 후보가 덮는 정답이 자신 하나 → 물체 하나를 너무 크게(배경까지)
- partial: 정답 면적의 10–50%만 덮은 후보
- missed: 그 밖(후보가 거의 안 겹침)
후보 하나마다: 정답과 IoU ≥ 0.3 / 정답만 덮음(≥ 50%, IoU 낮음) / 배경(어떤 정답과도 안 겹침).

사용 (ondevice_kit 에서): python analysis/2026-11-07_MODS일반화/analyze_mods.py > analysis/2026-11-07_MODS일반화/analyze_mods.out
예시 그림: --figs 3 (data/MODS 원본 필요)
"""
import argparse
import glob
import gzip
import json
import os

import cv2
import numpy as np
import pandas as pd

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(KIT, 'logs', 'e4_server', 'mods_all_det_xhead')
BINS = [0, 16, 32, 64, 1e9]
LABS = ['<16', '16–32', '32–64', '≥64']


def iou_cov(g, d):
    """정답 g(1×4)와 후보 d(n×4): IoU, 정답 면적 대비 겹침, 후보 면적 / 정답 면적."""
    ix = np.clip(np.minimum(g[2], d[:, 2]) - np.maximum(g[0], d[:, 0]), 0, None)
    iy = np.clip(np.minimum(g[3], d[:, 3]) - np.maximum(g[1], d[:, 1]), 0, None)
    inter = ix * iy
    ag = max((g[2] - g[0]) * (g[3] - g[1]), 1e-9)
    ad = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    return inter / (ag + ad - inter + 1e-9), inter / ag, ad / ag


def mods_rows():
    gt = {}
    for cp in glob.glob(os.path.join(KIT, 'data', 'mods', 'clips', '*.jsonl')):
        for l in open(cp, encoding='utf-8'):
            r = json.loads(l)
            gt[r['frame_id']] = (r['image'], [b for b in r['boxes'] if not b[6]])
    G, D = [], []
    with gzip.open(os.path.join(RUN, 'dets.jsonl.gz'), 'rt', encoding='utf-8') as f:
        for l in f:
            d = json.loads(l)
            if d['frame_id'] not in gt:
                continue
            img, g = gt[d['frame_id']]
            db = np.asarray(d['boxes'], float).reshape(-1, 4)
            gb = np.asarray([b[2:6] for b in g], float).reshape(-1, 4)
            cover = np.zeros((len(gb), len(db)))
            iou = np.zeros((len(gb), len(db)))
            ratio = np.zeros((len(gb), len(db)))
            for i, b in enumerate(gb):
                if len(db):
                    iou[i], cover[i], ratio[i] = iou_cov(b, db)
            n_cov = (cover >= 0.5).sum(0)                      # 후보마다 50% 이상 덮은 정답 수
            for i, b in enumerate(g):
                h = b[5] - b[3]
                row = dict(frame=d['frame_id'], img=img, cls=b[0], h=h, w=b[4] - b[2], n_gt=len(g), n_det=len(db))
                if len(db) and iou[i].max() >= 0.3:
                    k = int(iou[i].argmax()); kind = 'hit'
                elif len(db) and cover[i].max() >= 0.5:
                    k = int(np.where(cover[i] >= 0.5, -ratio[i], -np.inf).argmax())   # 덮은 후보 중 가장 작은 것
                    kind = 'merged' if n_cov[k] >= 2 else 'oversized'
                elif len(db) and cover[i].max() >= 0.1:
                    k = int(cover[i].argmax()); kind = 'partial'
                else:
                    k, kind = -1, 'missed'
                row.update(kind=kind, best_iou=float(iou[i].max()) if len(db) else 0.0,
                           area_ratio=float(ratio[i, k]) if k >= 0 else np.nan, n_cov=int(n_cov[k]) if k >= 0 else 0)
                G.append(row)
            for k in range(len(db)):
                kind = 'hit' if len(gb) and iou[:, k].max() >= 0.3 else ('cover' if len(gb) and cover[:, k].max() >= 0.5 else
                                                                        ('touch' if len(gb) and cover[:, k].max() > 0 else 'background'))
                D.append(dict(frame=d['frame_id'], kind=kind, n_cov=int(n_cov[k]), h=db[k, 3] - db[k, 1], w=db[k, 2] - db[k, 0],
                              conf=float(max(d['scores'][k])), cls=int(np.argmax(d['scores'][k]))))
    return pd.DataFrame(G), pd.DataFrame(D)


def aihub_recall():
    d = os.path.join(KIT, 'vlm_cand', 'ship3o_mix_yolo11n_test')
    c = pd.read_csv(os.path.join(d, 'crops.csv'), dtype={'stem': str})
    g = pd.read_csv(os.path.join(d, 'gt_objects.csv'), dtype={'stem': str})
    hit = set(zip(c.env, c.stem, c.gt_i[c.gt_i >= 0])) if 'gt_i' in c else set()
    hit = {(e, s, int(i)) for e, s, i in zip(c.env, c.stem, c.gt_i) if i >= 0}
    g['hit'] = [(e, s, int(i)) in hit for e, s, i in zip(g.env, g.stem, g.gt_i)]
    g['cls'] = g.gt_cls.map({'선박': 'vessel'}).fillna('other')
    g['size'] = pd.cut(g.h, BINS, right=False, labels=LABS)
    return g


def fig(G, D, n):
    """한 후보가 정답 3개 이상을 덮은 프레임 n 장: 정답 초록, 후보 빨강."""
    os.makedirs(os.path.join(OUT, 'figs'), exist_ok=True)
    dets = {}
    with gzip.open(os.path.join(RUN, 'dets.jsonl.gz'), 'rt', encoding='utf-8') as f:
        for l in f:
            d = json.loads(l)
            dets[d['frame_id']] = d['boxes']
    cand = D[D.n_cov >= 3].frame.value_counts()
    seqs, picked = set(), []
    for fr in cand.index:
        s = fr.split('/')[0]
        if s not in seqs:
            seqs.add(s); picked.append(fr)
        if len(picked) >= n:
            break
    gtb = {}
    for cp in glob.glob(os.path.join(KIT, 'data', 'mods', 'clips', '*.jsonl')):
        for l in open(cp, encoding='utf-8'):
            r = json.loads(l)
            if r['frame_id'] in picked:
                gtb[r['frame_id']] = r
    for j, fr in enumerate(picked):
        r = gtb[fr]
        img = cv2.imread(os.path.join(KIT, '..', 'data', 'MODS', r['image']))
        for b in r['boxes']:
            if not b[6]:
                cv2.rectangle(img, (int(b[2]), int(b[3])), (int(b[4]), int(b[5])), (0, 200, 0), 2)
        for b in dets[fr]:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        p = os.path.join(OUT, 'figs', f'mods_merge_{j + 1}_{fr.replace("/", "_")}.jpg')
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print('그림', os.path.relpath(p, OUT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--figs', type=int, default=3)
    a = ap.parse_args()
    G, D = mods_rows()
    G['size'] = pd.cut(G.h, BINS, right=False, labels=LABS)
    print(f'MODS: 프레임 {G.frame.nunique()} (정답 있는), 정답 {len(G)}, 후보 {len(D)} | 프레임당 정답 p50 {G.groupby("frame").n_gt.first().median():.0f}, 후보 p50 {D.groupby("frame").size().median():.0f}')
    print('정답 높이 p50 (px):', G.groupby('cls').h.median().round(1).to_dict())
    print('\n== 1. 정답이 어떻게 놓쳤나 (비율)')
    kinds = ['hit', 'merged', 'oversized', 'partial', 'missed']
    t = pd.crosstab([G.cls, G['size']], G.kind, normalize='index').reindex(columns=kinds).round(3)
    t['n'] = G.groupby(['cls', 'size'], observed=True).size()
    print(t.to_string())
    t2 = pd.crosstab(G.cls, G.kind, normalize='index').reindex(columns=kinds).round(3)
    t2['n'] = G.groupby('cls').size()
    print(t2.to_string())
    for k in ('merged', 'oversized'):
        x = G[G.kind == k]
        print(f' {k}: 덮은 후보 면적 / 정답 면적 p50 {x.area_ratio.median():.1f}, 그 후보가 덮은 정답 수 p50 {x.n_cov.median():.0f}')
    print('\n== 2. 후보는 무엇이었나')
    print(D.kind.value_counts(normalize=True).round(3).to_dict(), '| n', len(D))
    print(' 정답 2개 이상 덮은 후보 비율', round(float((D.n_cov >= 2).mean()), 3), '· 3개 이상', round(float((D.n_cov >= 3).mean()), 3))
    print(' 후보 높이 p50 by kind', D.groupby('kind').h.median().round(0).to_dict(), '| 신뢰도 p50 by kind', D.groupby('kind').conf.median().round(2).to_dict())
    print('\n== 3. 같은 크기에서 AI-Hub test 와 비교 (후보 재현율, IoU ≥ 0.3, conf ≥ 0.05)')
    A = aihub_recall()
    m = G.assign(hit=G.kind == 'hit')
    rows = []
    for cls in ('vessel', 'other'):
        for s in LABS:
            a_ = A[(A.cls == cls) & (A['size'] == s)]
            b_ = m[(m.cls == cls) & (m['size'] == s)]
            rows.append(dict(cls=cls, size=s, aihub_n=len(a_), aihub=round(a_.hit.mean(), 3) if len(a_) else None,
                             mods_n=len(b_), mods=round(b_.hit.mean(), 3) if len(b_) else None))
    print(pd.DataFrame(rows).to_string(index=False))
    print(' (AI-Hub other = 어망부표 · 부표 · 등대 · 기타부유물, MODS other = MODS other)')
    print('\n== 4. 시퀀스(카메라)별 선박 재현율')
    v = m[m.cls == 'vessel']
    print(v.groupby(v.frame.str.slice(0, 7)).agg(n=('hit', 'size'), hit=('hit', 'mean'), merged=('kind', lambda s: (s == 'merged').mean()),
                                                  h_p50=('h', 'median')).round(3).to_string())
    G.drop(columns=['img']).to_csv(os.path.join(OUT, 'mods_gt_kinds.csv.gz'), index=False)
    if a.figs:
        fig(G, D, a.figs)


if __name__ == '__main__':
    main()
