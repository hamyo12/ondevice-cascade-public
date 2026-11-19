# 실제 crop 규칙(한 변 = max(3·max(w,h), 64), 448²로 리사이즈)에서 crop 한 변과 배율 k 분포
import sys, glob, os, json, collections, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import parse_voc
def stats(tag, rows):
    for n, v in rows.items():
        if len(v) < 30: continue
        m = np.array(v); side = np.maximum(3 * m.max(1), 64); k = 448 / side
        print(f' {tag:10s} {n:6s} n={len(m):6d}  박스 긴 변 p10/50/90 {np.percentile(m.max(1),[10,50,90]).round(0)}  crop 한 변 {np.percentile(side,[10,50,90]).round(0)}  k {np.percentile(k,[10,50,90]).round(2)}  확대(k>1) {np.mean(k>1):.0%}  최소변 걸림 {np.mean(side==64):.0%}')
for env in ['jeongja1', 'daecheon2']:
    R = collections.defaultdict(list)
    for p in glob.glob(f'{ROOT}/env_data/{env}/*/labels/*.xml'):
        for n, x1, y1, x2, y2 in parse_voc(p)[0]: R[n].append((x2 - x1, y2 - y1))
    stats(env + ' 4K', {k: R[k] for k in ['선박', '어망부표', '기타부유물', '부표']})
d = json.load(open(f'{ROOT}/data/MODS/mods.json'))
R = collections.defaultdict(list)
def walk(o):
    if isinstance(o, dict):
        if 'bbox' in o and 'type' in o:
            b = o['bbox']; R[o['type']].append((b[2], b[3]))
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
walk(d)
stats('MODS', dict(R))
