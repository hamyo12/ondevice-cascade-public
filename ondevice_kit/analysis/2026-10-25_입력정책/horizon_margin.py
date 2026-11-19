# (1) "수평선 위" 판정 여유별로 걸러지는 정답 비율, (2) 밴드 세로 위치별로 박스가 타일 안에 온전히 들어오는 비율
import sys, glob, os, collections, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, horizon_y
S = 640
for env in sys.argv[1:]:
    hz = load_horizons(env); R = collections.defaultdict(list)
    for p in glob.glob(f'{ROOT}/env_data/{env}/*/labels/*.xml'):
        stem = os.path.basename(p)[:-4]
        if stem not in hz or (hz[stem][2] is not None and hz[stem][2] < 0.4): continue
        for n, x1, y1, x2, y2 in parse_voc(p)[0]:
            yh = horizon_y(hz[stem], (x1 + x2) / 2)
            R[n].append((y1 - yh, y2 - yh))
    print(f'\n== {env}')
    for n in ['선박', '부표', '어망부표', '기타부유물', '등대']:
        if len(R[n]) < 50: continue
        a = np.array(R[n]); top, bot = a[:, 0], a[:, 1]; h = bot - top
        m = {'0': bot < 0, '-10px': bot < -10, '-20px': bot < -20, '-h/2': bot < -h / 2, '-h': bot < -h}
        s1 = '  '.join(f'{k} {v.mean():5.1%}' for k, v in m.items())
        cov = []
        for c in [0, 160, 320]:
            cov.append(f'+{c}:{np.mean((top >= c - S/2) & (bot <= c + S/2)):5.1%}')
        two = np.mean((top >= -S/2) & (bot <= 3*S/2))
        print(f' {n:6s} n={len(a):6d} | 위로 판정(여유별) {s1} | 밴드 중심 수평선{" ".join(cov)} | 2줄(-320..+960) {two:5.1%}')
