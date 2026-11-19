"""Pi 5차(11/02) VLM 302장 결과 정리: 답 일치 · 정답 대비 범주/경보 정확도 · T · 메모리.

사용 (ondevice_kit 에서): python analysis/2026-11-02_VLM300_Pi/analyze_vlm300.py
원본: logs_pi/rasp_1102/logs/vlm300_1102/ (Pi 의 pi_logs_vlm300_1102.tar.gz)
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import pandas as pd

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LOG = os.path.join(KIT, 'logs_pi', 'rasp_1102', 'logs', 'vlm300_1102')
CROPS = os.path.join(KIT, 'pi_inputs', 'vlm_eval302', 'crops.csv')
ANS = os.path.join(KIT, 'analysis', '2026-11-02_답안정리', 'answers_vlm_eval.csv')
ALARM = ('critical', 'obstacle', 'near', 'caution', 'hold')
FMTS = ('q8_0', 'q4_k_m')


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f'{k}/{n} = {p:.3f} [{c - h:.3f}, {c + h:.3f}]'


def alarm(runs):
    """35_risk_score.py --report 로 crop 단위 경보 여부를 받는다(규칙을 두 군데 두지 않으려고)."""
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as t:
        rep = t.name
    subprocess.run([sys.executable, os.path.join(KIT, 'scripts', '35_risk_score.py'), '--crops', CROPS, '--runs', runs,
                    '--report', rep], check=True, cwd=KIT, stdout=subprocess.DEVNULL)
    r = pd.read_csv(rep).set_index('crop_id')
    os.unlink(rep)
    return r.risk_rule.isin(ALARM), r.risk_pred.isin(ALARM)


def main():
    ans = pd.read_csv(ANS)
    ans = ans[ans.pi302.notna()].set_index('crop_id')
    norm = lambda s: s.replace({'none_water': 'none', 'none_land': 'none'})
    _, al_bf16 = alarm(os.path.join(KIT, 'pi_inputs', 'vlm_eval302', 'ref_bf16_T3_224.jsonl'))
    for f in FMTS:
        rows = [json.loads(l) for l in open(os.path.join(LOG, f'vlm_{f}_srv_det_224.jsonl'), encoding='utf-8')]
        df = pd.DataFrame([{'crop_id': r['crop_id'], 'pi': r['key'], 'cache_n': r['timings']['cache_n'],
                            'ms_tok': r['timings']['prompt_ms'] / r['timings']['prompt_n']} for r in rows]).set_index('crop_id').join(ans)
        print(f'\n=== {f} (서버 파일) n={len(df)}  cache_n 최대 {df.cache_n.max()}  prefill 토큰당 p50 {df.ms_tok.median():.1f} ms')
        for name, s in [('302장', df), ('무작위 250', df[df.pi302 >= 52]), ('앞 52', df[df.pi302 < 52])]:
            print(f' [{name}] Pi = 서버 BF16 {wilson((s.pi == s.ans_bf16).sum(), len(s))} · Pi = 서버 {f} {wilson((s.pi == s[f"ans_{f}"]).sum(), len(s))}')
            print(f'   범주 정확도 Pi {(norm(s.pi) == s.gt_key).mean():.3f} · 서버 {f} {s[f"ok_{f}"].mean():.3f} · 서버 BF16 {s.ok_bf16.mean():.3f}'
                  f'   J 비율 Pi {(s.pi == "cannot_tell").mean():.3f} · 서버 {f} {(s[f"ans_{f}"] == "cannot_tell").mean():.3f} · BF16 {(s.ans_bf16 == "cannot_tell").mean():.3f}')
        gt, pred = alarm(os.path.join(LOG, f'vlm_{f}_srv_det_224.jsonl'))
        print(f' 경보 여부 정확도 Pi {(gt == pred).mean():.3f} · Pi 경보 = BF16 경보 {(pred == al_bf16.reindex(pred.index)).mean():.3f}')
        T = json.load(open(os.path.join(LOG, f'T_{f}_srv_det_224.json')))
        d = json.load(open(os.path.join(LOG, f'det_bg_{f}_srv_det_224.json')))
        s = json.load(open(os.path.join(LOG, f'mem_{f}_srv_det_224.summary.json')))
        lp = [p for p, v in s['procs'].items() if 'llama' in v['cmd']][0]
        m = [json.loads(l) for l in open(os.path.join(LOG, f'mem_{f}_srv_det_224.jsonl'))]
        rss = [(r['t'], r['procs'][lp]['VmRSS']) for r in m if lp in r['procs']]
        one = next(v for t, v in rss if t >= 60)
        print(f' T p50 {T["T_s"]["p50"]} s · p95 {T["T_s"]["p95"]} s → 분당 {T["N_max_per_min"]["by_p50"]}회'
              f' | 배경 탐지기 FP32 {d["fps"]} FPS (프레임 p50 {d["total_ms"]["p50"]:.0f} ms)')
        print(f' llama-server RSS 시작 {rss[0][1]:.0f} → 1분 {one:.0f} → 끝 {rss[-1][1]:.0f} MB ({rss[-1][0] / 60:.0f}분)'
              f' | 합계 최대 {s["sum_rss_peak_mb_sampled"]} MB · 스왑 최대 {s["swap_used_max_mb"]} MB · 최고 {s["temp_max_c"]} °C · {s["throttled_seen"]}')


if __name__ == '__main__':
    main()
