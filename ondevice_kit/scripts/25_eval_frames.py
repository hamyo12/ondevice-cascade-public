"""원본 프레임 단위 탐지 평가 (개선안 2.1·6.5·6.7, E1). 24_detect_frames.py 출력과 AI-Hub 원본 라벨을 비교한다.

1) 학습 클래스(선박·어망부표): 클래스별 AP50(프레임 단위), conf ≥ --conf 에서 박스 높이 구간별 recall, 오검출 수.
   타일 단위 평가(22·23)와 달리 입력 8장을 합친 뒤의 결과라, 입력 사이 중복·경계 잘림까지 들어간다.
2) 미지 후보(개선안 2.1 결정 기준): 학습 외 클래스(부표·등대·기타부유물) 정답 중 탐지 박스가 IoU ≥ --cand-iou 로 겹친 비율(후보 재현율)과,
   겹친 박스가 어느 학습 클래스로 나왔는지(흡수율). 신뢰도 문턱 여러 개에서 낸다.
3) 신뢰구간: 장면 단위 부트스트랩(--boot 회, 개선안 6.7). 장면은 splits/frames.csv 의 scene.

사용: python scripts/25_eval_frames.py --det outputs/det/ship2_mix_yolo11n_test.csv.gz [--conf 0.25] [--boot 2000] [--out outputs/det/..._eval.json]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, load_yaml, parse_voc  # noqa: E402

CFG = load_yaml('data.yaml')
BINS, BIN_NAMES = [0, 16, 32, 1e9], ['≤16', '16–32', '>32']


def iou_mat(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def load_gt(frames, env_data, cls_map):
    """프레임별 정답: [(이름, cls 또는 -1, x1, y1, x2, y2)]"""
    out = {}
    for r in frames.itertuples():
        out[(r.env, r.stem)] = [(n, cls_map.get(n, -1), x1, y1, x2, y2) for n, x1, y1, x2, y2 in parse_voc(os.path.join(env_data, r.label))[0]]
    return out


def match_known(det, gt, nc, iou_thr=0.5):
    """학습 클래스 짝짓기(클래스 같고 IoU ≥ thr, 신뢰도 순 탐욕). 반환: 박스별 tp(cls 별), 정답별 최고 conf(맞힌 경우)."""
    drows, grows = [], []
    for key, g in gt.items():
        d = det.get(key)
        gk = [x for x in g if x[1] >= 0]
        gb = np.array([x[2:] for x in gk], float).reshape(-1, 4)
        gc = np.array([x[1] for x in gk], int)
        hit_conf = np.full(len(gk), np.nan)
        if d is not None and len(d):
            order = np.argsort(-d.conf.values)
            db = d[['x1', 'y1', 'x2', 'y2']].values[order]
            dc, dconf = d.cls.values[order], d.conf.values[order]
            M = iou_mat(db, gb) if len(gb) else np.zeros((len(db), 0))
            used = np.zeros(len(gk), bool)
            for i in range(len(db)):
                cand = np.where((M[i] >= iou_thr) & ~used & (gc == dc[i]))[0] if len(gb) else []
                tp = len(cand) > 0
                if tp:
                    j = cand[np.argmax(M[i, cand])]
                    used[j] = True
                    hit_conf[j] = dconf[i]
                drows.append((key, int(dc[i]), float(dconf[i]), tp))
        for j, x in enumerate(gk):
            grows.append((key, x[1], x[5] - x[3], hit_conf[j]))
    return (pd.DataFrame(drows, columns=['key', 'cls', 'conf', 'tp']),
            pd.DataFrame(grows, columns=['key', 'cls', 'h', 'hit_conf']))


def ap50(dd, n_gt):
    """101점 보간 AP (COCO 방식)."""
    if n_gt == 0:
        return np.nan
    d = dd.sort_values('conf', ascending=False)
    tp = d.tp.values.astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    return float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 101)]))


def boot_ci(groups, num, den, n, seed=0):
    """장면 부트스트랩 95% 구간. groups: 장면별 (분자, 분모) 합 배열."""
    if n <= 0 or len(num) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    return [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]


def ratio_ci(df, scene_of, num_col, n_boot):
    """df 의 행(정답)을 장면별로 묶어 num_col 평균의 장면 부트스트랩 구간."""
    s = df.assign(scene=[scene_of[k] for k in df.key]).groupby('scene')[num_col].agg(['sum', 'size'])
    return boot_ci(None, s['sum'].values.astype(float), s['size'].values.astype(float), n_boot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', required=True)
    ap.add_argument('--splits', default=os.path.join(KIT, 'splits', 'frames.csv'))
    ap.add_argument('--env-data', default=CFG['env_data'])
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--cand-conf', default='0.01,0.05,0.1,0.25', help='미지 후보 재현율을 낼 신뢰도 문턱들')
    ap.add_argument('--cand-iou', type=float, default=0.3)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    meta = json.load(open(os.path.splitext(a.det.replace('.gz', ''))[0] + '.json'))
    det = pd.read_csv(a.det)
    fr = pd.read_csv(a.splits, dtype=str, keep_default_na=False)
    fr = fr[fr.split.isin(meta['sets'].split(','))]
    keys_done = set(zip(det.env, det.stem))
    if meta['frames'] < len(fr):                                  # --limit 으로 일부만 돌린 경우: 탐지 박스가 0개인 프레임을 구분할 수 없어
        print(f'주의: 탐지한 프레임 {meta["frames"]} < 분할 {len(fr)}. 박스가 있는 프레임만 평가한다(시험용)')
        fr = fr[[k in keys_done for k in zip(fr.env, fr.stem)]]
    cls_map = CFG['class_modes'][CFG['class_mode']]
    names = CFG['class_names'][CFG['class_mode']]
    gt = load_gt(fr, a.env_data, cls_map)
    scene_of = {(e, s): sc for e, s, sc in zip(fr.env, fr.stem, fr.scene)}
    dg = {k: g for k, g in det.groupby(['env', 'stem'])}
    res = dict(det=os.path.abspath(a.det), frames=len(fr), scenes=fr.scene.nunique(), conf=a.conf, boot=a.boot)

    # 1) 학습 클래스
    dm, gm = match_known(dg, gt, len(names))
    known = {}
    for c, nm in enumerate(names):
        g = gm[gm.cls == c].copy()
        g['hit'] = g.hit_conf >= a.conf
        g['bin'] = pd.cut(g.h, BINS, labels=BIN_NAMES)
        d = dm[dm.cls == c]
        known[nm] = dict(n_gt=len(g), AP50=round(ap50(d, len(g)), 4), recall=round(float(g.hit.mean()), 4) if len(g) else None,
                         recall_ci=ratio_ci(g, scene_of, 'hit', a.boot),
                         fp=int(((d.conf >= a.conf) & ~d.tp).sum()),
                         recall_by_h={str(b): [int(len(x)), round(float(x.hit.mean()), 4)] for b, x in g.groupby('bin', observed=True)})
    res['known'] = known

    # 2) 미지 후보
    unk_rows = []
    for key, g in gt.items():
        u = [x for x in g if x[1] < 0]
        if not u:
            continue
        ub = np.array([x[2:] for x in u], float)
        d = dg.get(key)
        if d is None or not len(d):
            M, dconf, dcls = np.zeros((len(u), 0)), np.zeros(0), np.zeros(0, int)
        else:
            M = iou_mat(ub, d[['x1', 'y1', 'x2', 'y2']].values)
            dconf, dcls = d.conf.values, d.cls.values
        for j, x in enumerate(u):
            unk_rows.append(dict(key=key, name=x[0], h=x[5] - x[3], ious=M[j], conf=dconf, cls=dcls))
    unk = {}
    for t in [float(v) for v in a.cand_conf.split(',')]:
        rows = []
        for r in unk_rows:
            m = (r['ious'] >= a.cand_iou) & (r['conf'] >= t)
            best = int(r['cls'][m][np.argmax(r['conf'][m])]) if m.any() else -1
            rows.append(dict(key=r['key'], name=r['name'], h=r['h'], hit=bool(m.any()), as_cls=best))
        u = pd.DataFrame(rows)
        if not len(u):
            continue
        u['bin'] = pd.cut(u.h, BINS, labels=BIN_NAMES)
        hit = u[u.hit]
        unk[str(t)] = dict(n=len(u), cand_recall=round(float(u.hit.mean()), 4), cand_recall_ci=ratio_ci(u, scene_of, 'hit', a.boot),
                           by_class={n: [int(len(x)), round(float(x.hit.mean()), 4)] for n, x in u.groupby('name')},
                           by_h={str(b): [int(len(x)), round(float(x.hit.mean()), 4)] for b, x in u.groupby('bin', observed=True)},
                           absorbed_as={names[c]: round(float((hit.as_cls == c).mean()), 4) for c in range(len(names))} if len(hit) else {})
    res['unknown'] = unk
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
