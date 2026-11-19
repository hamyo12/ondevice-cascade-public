"""VLM 호출 1회 시간 T 와 분당 호출 상한 60/T (32_vlm_run.py 출력 jsonl 요약, 진도표 '디바이스에서 기준 모델 1회 실행').

- T = elapsed_s: 요청 → 응답(이미지 인코딩·prefill·답 생성·통신 포함). llama-server timings 의 prompt_ms·predicted_ms 도 같이 낸다.
- 처음 --skip 개(워밍업)는 뺀다.
- VLM 은 한 번에 1건만 처리하므로 분당 호출 수 N 은 60/T 를 넘을 수 없다. 중앙값·p95 기준 상한을 함께 낸다.
- 답이 선택지 글자로 왔는지(key 가 있는지)도 센다. F16 출력 점검(깨진 출력)에 쓴다.

사용: python scripts/42_call_time.py --runs logs/vlm_q8_det.jsonl [--skip 2] [--out logs/T_q8_det.json]
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--skip', type=int, default=2)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.runs, encoding='utf-8') if l.strip()][a.skip:]
    assert recs, '기록 없음'
    T = np.array([r['elapsed_s'] for r in recs], float)
    tm = [r.get('timings') or {} for r in recs]
    pick = lambda k: np.array([t[k] for t in tm if k in t], float)  # noqa: E731
    pm, pn, dm = pick('prompt_ms'), pick('prompt_n'), pick('predicted_ms')
    res = dict(
        runs=a.runs, n=len(T), skipped=a.skip,
        T_s=dict(mean=round(T.mean(), 2), p50=round(np.median(T), 2), p95=round(np.percentile(T, 95), 2), max=round(T.max(), 2)),
        prompt_ms_p50=round(float(np.median(pm)), 1) if len(pm) else None,
        prompt_tokens_p50=int(np.median(pn)) if len(pn) else None,
        predicted_ms_p50=round(float(np.median(dm)), 1) if len(dm) else None,
        N_max_per_min=dict(by_p50=round(60 / np.median(T), 2), by_p95=round(60 / np.percentile(T, 95), 2)),
        valid_answers=sum(r.get('key') is not None for r in recs),
    )
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
