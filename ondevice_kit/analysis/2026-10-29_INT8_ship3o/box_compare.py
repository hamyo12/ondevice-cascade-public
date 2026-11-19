"""torch FP32(기준) 대 INT8 변형의 프레임 단위 박스 일치(test 10,866 프레임). IoU ≥ 0.5 탐욕 짝짓기, conf 문턱 0.25(E1)·0.05(E3 후보)."""
import numpy as np
import pandas as pd

K = 'outputs/det/'
ref = pd.read_csv(K + 'ship3o_mix_yolo11n_test.csv.gz')


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def compare(ref, q, thr):
    r = ref[ref.conf >= thr]; s = q[q.conf >= thr]
    sg = {k: v for k, v in s.groupby(['env', 'stem'])}
    nm = 0; cls_ok = 0; dconf = []
    for k, rv in r.groupby(['env', 'stem']):
        sv = sg.get(k)
        if sv is None:
            continue
        M = iou(rv[['x1', 'y1', 'x2', 'y2']].values, sv[['x1', 'y1', 'x2', 'y2']].values)
        used = np.zeros(len(sv), bool)
        for i in np.argsort(-rv.conf.values):
            j = int(np.argmax(np.where(used, -1.0, M[i])))
            if M[i, j] >= 0.5 and not used[j]:
                used[j] = True; nm += 1
                cls_ok += int(rv.cls.values[i] == sv.cls.values[j])
                dconf.append(abs(rv.conf.values[i] - sv.conf.values[j]))
    dconf = np.array(dconf)
    return dict(thr=thr, n_ref=len(r), n_q=len(s), matched=nm, ref_matched=round(nm / len(r), 3), q_matched=round(nm / len(s), 3),
                cls_agree=round(cls_ok / max(nm, 1), 3), dconf_p50=round(float(np.median(dconf)), 3), dconf_p90=round(float(np.percentile(dconf, 90)), 3),
                per_cls_ref=r.cls.value_counts().sort_index().tolist(), per_cls_q=s.cls.value_counts().sort_index().tolist())


bins = [0.01, 0.05, 0.25, 1.01]
print('ref  conf bins', np.histogram(ref.conf, bins)[0].tolist(), 'per_cls(>=0.05)', ref[ref.conf >= 0.05].cls.value_counts().sort_index().tolist())
for v in ['xdec', 'xhead']:
    q = pd.read_csv(K + f'ship3o_int8_{v}_test.csv.gz')
    print(v, 'conf bins', np.histogram(q.conf, bins)[0].tolist())
    for thr in (0.25, 0.05):
        print(' ', v, compare(ref, q, thr))
