"""위험 규칙표 적용과 위험 정확도 (개선안 2.4·6.5). VLM 에게 위험을 묻지 않고 범주 + 박스 기하로 정한다(configs/risk_rules.yaml).

- 예측 위험: VLM 답(key) + 박스 높이 + 수평선 아래 거리 → common.risk_of.
- 규칙 라벨: 정답 클래스(vlm.yaml gt_map) + 같은 기하 → 같은 함수. 배경 crop 은 none.
- 기하: crops.csv 에 박스 좌표(x1·y1·x2·y2)가 있으면 쓰고, 없으면(10/26 이전 12 출력) crop 가운데를 박스 가운데로 보고 h_px 로 어림한다.
  수평선은 data/horizons 저장값. 없으면 박스 높이만 본다.
- 항로표지는 후속 질의(색·형상·두표)가 아직 없어 늘 caution 이다. 근접 기준값(risk_rules.yaml geometry)은 자리표시다.
- 수동 라벨(2인, κ)과의 비교는 아직 없다.

출력: 표준출력(등급별 정확도·혼동표, 경보 여부 정확도), --report 경로에 crop 단위 csv
사용: python scripts/35_risk_score.py --crops vlm_eval/crops.csv --runs vlm_eval/out_bf16_T1.jsonl [--report vlm_eval/risk.csv]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import horizon_y, load_horizons, load_yaml, risk_of  # noqa: E402

V = load_yaml('vlm.yaml')
R = load_yaml('risk_rules.yaml')
ALARM = ('critical', 'obstacle', 'near', 'caution', 'hold')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crops', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--report', default='')
    a = ap.parse_args()
    c = pd.read_csv(a.crops, dtype={'stem': str})
    r = pd.DataFrame([json.loads(l) for l in open(a.runs, encoding='utf-8') if l.strip()])[['crop_id', 'key']]
    c = c.merge(r, on='crop_id', how='inner')
    if not {'x1', 'y1', 'x2', 'y2'} <= set(c.columns):
        print('주의: 박스 좌표가 없어 crop 가운데와 h_px 로 어림한다')
        cx, cy = c.crop_x0 + c.crop_side / 2, c.crop_y0 + c.crop_side / 2
        c['x1'], c['x2'], c['y1'], c['y2'] = cx, cx, cy - c.h_px / 2, cy + c.h_px / 2
    hz = {e: load_horizons(e) for e in c.env.unique()}
    below = []
    for e, s, x1, x2, y2 in zip(c.env, c.stem, c.x1, c.x2, c.y2):
        h = hz[e].get(s)
        below.append(np.nan if h is None or y2 != y2 else y2 - horizon_y(h, (x1 + x2) / 2))
    c['below_px'] = below
    c['box_h'] = (c.y2 - c.y1).fillna(0)
    c['gt_key'] = c.gt_cls.map(V['gt_map']).fillna('other')
    c['risk_rule'] = [risk_of(k, h, b, R) for k, h, b in zip(c.gt_key, c.box_h, c.below_px)]
    c['risk_pred'] = [risk_of(k if isinstance(k, str) else 'cannot_tell', h, b, R) for k, h, b in zip(c.key, c.box_h, c.below_px)]
    dec = c[c.risk_pred != 'hold']
    print(f'crop {len(c)} · 판단 보류(hold) {np.mean(c.risk_pred == "hold"):.3f}')
    print(f'위험 등급 정확도(보류 제외): {np.mean(dec.risk_pred == dec.risk_rule):.3f}')
    a_rule, a_pred = c.risk_rule.isin(ALARM), c.risk_pred.isin(ALARM)
    print(f'경보 여부 정확도: {np.mean(a_rule == a_pred):.3f} · 경보 재현율 {a_pred[a_rule].mean():.3f} · 경보 정밀도 {a_rule[a_pred].mean():.3f}')
    print('규칙 라벨별 정확도(보류 제외):')
    print(dec.assign(ok=dec.risk_pred == dec.risk_rule).groupby('risk_rule').ok.agg(['size', 'mean']).round(3).to_string())
    print('혼동표(행 규칙 라벨, 열 예측):')
    print(pd.crosstab(c.risk_rule, c.risk_pred).to_string())
    if a.report:
        c.to_csv(a.report, index=False, encoding='utf-8')


if __name__ == '__main__':
    main()
