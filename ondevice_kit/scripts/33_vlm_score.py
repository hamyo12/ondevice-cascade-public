"""32_vlm_run.py 출력을 채점한다 (개선안 2.4·6.5).

- 범주 정확도: 판단 불가(cannot_tell) 제외. 정답 대응은 configs/vlm.yaml 의 gt_map.
  배경 crop(_background)은 none_water·none_land 어느 쪽이든 맞은 것으로 본다(원인 구분은 육안 검수 부분집합에서만).
- 판단 불가율: 박스 높이 구간별.
- 여러 출력 파일을 주면 첫 파일을 기준으로 답 변경률(답이 달라진 비율, 맞던 답이 틀리게 바뀐 비율)을 낸다.
  양자화 비교(BF16 대 Q8_0·Q4_K_M)와 선택지 섞기 대조(같은 모델, 순서만 다름)에 쓴다.

출력: 표준출력 요약, --report 경로에 csv(crop 단위 병합표)
사용: python scripts/33_vlm_score.py --crops vlm_eval/crops.csv --runs vlm_eval/out_bf16_T1.jsonl [vlm_eval/out_q8_T1.jsonl ...] [--report vlm_eval/score.csv]
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_yaml  # noqa: E402

V = load_yaml('vlm.yaml')


def load_run(path):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    return pd.DataFrame(rows)[['crop_id', 'key', 'answer', 'elapsed_s']].rename(columns={'key': 'pred'})


def correct(gt, key):
    if gt == 'none':
        return key in ('none_water', 'none_land')
    return key == gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crops', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--report', default='')
    a = ap.parse_args()
    crops = pd.read_csv(a.crops)
    crops['gt_key'] = crops.gt_cls.map(V['gt_map']).fillna('other')
    base = None
    for i, path in enumerate(a.runs):
        r = load_run(path)
        m = crops.merge(r, on='crop_id', how='inner')
        m['ok'] = [correct(g, k) for g, k in zip(m['gt_key'], m['pred'])]
        m['ct'] = m['pred'] == 'cannot_tell'
        dec = m[~m.ct]
        print(f'\n=== {os.path.basename(path)}  (crop {len(m)})')
        print(f'범주 정확도(판단 불가 제외): {dec.ok.mean():.3f}  · 판단 불가율: {m.ct.mean():.3f}  · 평균 응답 {m.elapsed_s.mean():.2f} s')
        print('정답별 recall(판단 불가 제외):')
        print(dec.groupby('gt_key').ok.agg(['size', 'mean']).round(3).to_string())
        obj = m[m.kind == 'object']
        if len(obj):
            print('박스 높이 구간별 판단 불가율·정확도:')
            print(obj.groupby('size_bin').agg(n=('ok', 'size'), cannot_tell=('ct', 'mean'),
                                               acc=('ok', lambda s: s[~obj.loc[s.index, 'ct']].mean())).round(3).to_string())
        print('혼동표(행 정답, 열 답):')
        print(pd.crosstab(m['gt_key'], m['pred'].fillna('(파싱 실패)')).to_string())
        if base is None:
            base = m[['crop_id', 'pred', 'ok']].rename(columns={'pred': 'pred0', 'ok': 'ok0'})
        else:
            j = base.merge(m[['crop_id', 'pred', 'ok']], on='crop_id')
            changed = (j['pred0'] != j['pred']).mean()
            flipped = (j.ok0 & ~j.ok).mean()
            print(f'첫 실행 대비 답 변경률 {changed:.3f}, 맞던 답이 틀리게 바뀐 비율 {flipped:.3f} (공통 crop {len(j)})')
        if a.report:
            m.assign(run=os.path.basename(path)).to_csv(a.report, mode='a' if i else 'w', header=not i, index=False, encoding='utf-8')


if __name__ == '__main__':
    main()
