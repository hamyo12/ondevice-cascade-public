"""VLM 범주 정확도를 두 정의로 다시 낸다(2026-11-07 정확도 표기 통일).

- J 포함: 판단 불가(cannot_tell)도 오답으로 센다. 시스템 채점(34 · 44)과 Pi 직접 측정(5차)이 쓰는 정의 → 보고서 주 지표.
- J 제외: 33_vlm_score.py 의 기존 정의(J 를 분모에서 뺀다). E2 문서의 0.647 이 이 값 → 보조.
정답은 answers_vlm_eval.csv 의 gt_key(배경은 none_water · none_land 어느 쪽이든 정답).

사용 (ondevice_kit 에서): python analysis/2026-11-07_정확도표기/acc_two_defs.py
"""
import json
import math
import os

import pandas as pd

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ANS = os.path.join(KIT, 'analysis', '2026-11-02_답안정리', 'answers_vlm_eval.csv')
RUNS = {f: os.path.join(KIT, 'vlm_eval', f'out_{f}_T3_224.jsonl') for f in ('bf16', 'q8_0', 'q4_k_m')}
HELD = ('nav_mark', 'lighthouse', 'debris')


def ok(gt, key):
    return key in ('none_water', 'none_land') if gt == 'none' else key == gt


def ci(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f'[{c - h:.3f}, {c + h:.3f}]'


def main():
    ans = pd.read_csv(ANS).set_index('crop_id')
    rows = []
    for f, path in RUNS.items():
        r = pd.DataFrame([json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]).set_index('crop_id')
        df = ans[['gt_key', 'pi302']].join(r['key'], how='inner')
        df['ok'] = [ok(g, k) for g, k in zip(df.gt_key, df.key)]
        df['J'] = df.key == 'cannot_tell'
        for name, s in [('전체 2,881', df), ('held-out', df[df.gt_key.isin(HELD)]), ('Pi 302장', df[df.pi302.notna()]),
                        ('Pi 무작위 250', df[df.pi302 >= 52])]:
            nj = s[~s.J]
            rows.append(dict(형식=f, 집합=name, n=len(s), J율=round(s.J.mean(), 3),
                             J포함=round(s.ok.mean(), 3), J포함_CI=ci(int(s.ok.sum()), len(s)), J제외=round(nj.ok.mean(), 3)))
        cls = df.groupby('gt_key').ok.mean().round(3).to_dict()
        print(f, '범주별 J 포함', cls)
    t = pd.DataFrame(rows)
    base = t[t.형식 == 'bf16'].set_index('집합')
    t['BF16 대비 J포함 pt'] = [round((r.J포함 - base.loc[r.집합, 'J포함']) * 100, 1) for r in t.itertuples()]
    t['BF16 대비 J제외 pt'] = [round((r.J제외 - base.loc[r.집합, 'J제외']) * 100, 1) for r in t.itertuples()]
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
