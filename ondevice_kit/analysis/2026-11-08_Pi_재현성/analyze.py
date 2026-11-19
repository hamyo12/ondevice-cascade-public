"""Pi 재현성 1회 + 큐 진입 조건 채택 설정 E4 (2026-11-07 23:57 – 11-08 01:10, pi_next_1107.txt) 를 이전 회차와 비교한다.

입력: logs_pi/rasp_1107/logs/repro_1107_2357/ (Pi 의 pi_logs_repro_1107.tar.gz) 와 이전 회차 원본(rasp_1031 · 1101b · 1101c · 1101d · 1102).
큐 재생 지터 결과: outputs/queue_replay/run1107/jitter/*.json (47_queue_replay.py --horizon detect --jitter-s 1.0, 시드 1–20).
사용 (ondevice_kit 에서): python analysis/2026-11-08_Pi_재현성/analyze.py > analysis/2026-11-08_Pi_재현성/analyze.out
"""
import glob
import json
import os

import numpy as np

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LP = os.path.join(KIT, 'logs_pi')
NEW = os.path.join(LP, 'rasp_1107', 'logs', 'repro_1107_2357')
OLD_E4 = os.path.join(LP, 'rasp_1101b', 'logs', 'e4_1101_1605')
OLD_CAS = os.path.join(LP, 'rasp_1101b', 'logs', 'e4cas_1101_1636', 'cas_q8_0_t2')
VLM3 = os.path.join(LP, 'rasp_1101c', 'logs', 'vlm50_1101_1939')
VLM4 = os.path.join(LP, 'rasp_1101d', 'logs', 'mem_1101_2054')
VLM5 = os.path.join(LP, 'rasp_1102', 'logs', 'vlm300_1102')


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def pct(new, old):
    return f'{(new - old) / old * 100:+.1f}%'


def med(xs):
    return float(np.median(xs))


def tiles():
    print('== ① 탐지기 타일 추론 p50 (ms) — 10/31 두 번 · 11/07')
    old = {('fp32', 4): [os.path.join(LP, 'rasp_1031', d, 'det_tile_t4.json') for d in ('baseline_1031_1405', 'baseline_1031_1721')],
           ('fp32', 2): [os.path.join(LP, 'rasp_1031', d, 'det_tile_t2.json') for d in ('baseline_1031_1405', 'baseline_1031_1721')],
           ('int8', 4): [os.path.join(LP, 'rasp_1031', 'baseline_int8_1031_1447', 'det_tile_int8_t4.json')],
           ('int8', 2): [os.path.join(LP, 'rasp_1031', 'baseline_int8_1031_1447', 'det_tile_int8_t2.json')]}
    for (m, t), ps in old.items():
        o = [json.load(open(p))['infer_ms']['p50'] for p in ps]
        n = json.load(open(os.path.join(NEW, f'det_tile_{m}_t{t}.json')))['infer_ms']
        print(f'  {m} 스레드 {t}: 이전 {o} → 11/07 {n["p50"]} (p95 {n["p95"]}), 차 {", ".join(pct(n["p50"], x) for x in o)}')


def frames4k():
    print('== ④ 4K 프레임 (INT8 xhead, 스레드 4, 50장) — 11/01 · 11/07 (10/31 저장값 0.98 FPS)')
    for n in ('det_frame_hz_t4', 'det_frame_stored_t4'):
        o, w = json.load(open(os.path.join(OLD_E4, n + '.json'))), json.load(open(os.path.join(NEW, 'e4', n + '.json')))
        print(f'  {n}: 합계 p50 {o["total_ms"]["p50"]} → {w["total_ms"]["p50"]} ms ({pct(w["total_ms"]["p50"], o["total_ms"]["p50"])}), '
              f'추론 p50 {o["infer_ms"]["p50"]} → {w["infer_ms"]["p50"]} ({pct(w["infer_ms"]["p50"], o["infer_ms"]["p50"])}), '
              f'FPS(1/평균) {o["fps"]} → {w["fps"]}, 수평선 p50 {o["horizon_ms"]["p50"]} → {w["horizon_ms"]["p50"]}')


def vlm():
    print('== ⑤ ⑥ ⑩ VLM 52장 (메모리는 서버 캐시를 끈 4차부터 비교) + 탐지기 FP32 동시, 224² (3차 11/01 · 4차 11/01 캐시 끔 · 5차 11/02 302장 · 11/07)')
    ref = {r['crop_id']: r['key'] for r in jl(os.path.join(KIT, 'pi_inputs', 'vlm_eval52', 'ref_bf16_T3_224.jsonl'))}
    runs = [('3차', VLM3, '{m}_det_224'), ('4차', VLM4, '{m}_det_224'), ('5차', VLM5, '{m}_srv_det_224'), ('11/07', os.path.join(NEW, 'vlm52'), '{m}_det_224')]
    for m in ('f16', 'q8_0'):
        prev = None
        for name, d, pat in runs:
            p = os.path.join(d, f'vlm_{pat.format(m=m)}.jsonl')
            if not os.path.exists(p):
                continue
            R = jl(p)
            t50 = med([r['elapsed_s'] for r in R])
            tok = med([r['timings']['prompt_per_token_ms'] for r in R])
            same = [r for r in R if r['crop_id'] in ref]
            agree = sum(r['key'] == ref[r['crop_id']] for r in same)
            mem = glob.glob(os.path.join(d, f'mem_{pat.format(m=m)}.summary.json'))
            mm = json.load(open(mem[0]))['sum_rss_peak_mb_sampled'] if mem else None
            bg = os.path.join(d, f'det_bg_{pat.format(m=m)}.json')
            bgf = json.load(open(bg))['fps'] if os.path.exists(bg) else None
            print(f'  {m} {name}: n {len(R)}, 걸린 시간 p50 {t50:.2f} s, prefill 토큰당 {tok:.1f} ms, '
                  f'52장 일치 {agree}/{len(same)}, 메모리 합계 최대 {mm} MB, 배경 탐지기 {bgf} FPS')
            if name == '3차':
                prev = {r['crop_id']: r['key'] for r in R}
            elif name == '11/07' and prev:
                print(f'    3차와 crop별 같은 답 {sum(prev[r["crop_id"]] == r["key"] for r in R)}/{len(R)}')


def e4_cascade():
    print('== ⑨ E4 Cascade (MODS 13 시퀀스 978프레임 1 fps, Q8_0, 탐지기 INT8 스레드 2) — 11/01 16:36 (이전 큐 설정) · 11/07 (채택 큐 설정)')
    for name, P in (('11/01', OLD_CAS), ('11/07', os.path.join(NEW, 'e4', 'cas_q8_0_t2'))):
        cfg = json.load(open(os.path.join(P, 'config.json')))
        tr, ca, fr = jl(os.path.join(P, 'tracks.jsonl')), jl(os.path.join(P, 'calls.jsonl')), jl(os.path.join(P, 'frames.jsonl'))
        by = {t['track']: t for t in tr}
        need = [t for t in tr if t['decided_by'] in (None, 'vlm')]
        n3 = [t for t in need if t['hits'] >= 3]
        j3 = [t for t in n3 if t['vlm_latency_s'] is not None]
        low = [c for c in ca if by[c['track']]['hits'] == 1 or (by[c['track']]['decided_by'] in ('det', 'det+vlm') and c['det_conf'] >= 0.5)]
        lat = np.array([t['vlm_latency_s'] for t in tr if t['decided_by'] == 'vlm'])
        iv = [(c['start_wall'], c['end_wall']) for c in ca]
        busy = [any(a <= f['cap_wall'] <= b for a, b in iv) for f in fr]
        idle = [f for f, b in zip(fr, busy) if not b]
        call = [f for f, b in zip(fr, busy) if b]
        print(f'  {name}: min_hits {cfg["track"]["min_hits"]}, skip_det_conf {cfg["queue"].get("skip_det_conf")}, 처리/버림 {cfg.get("processed")}/{cfg.get("skipped")}, '
              f'트랙 {len(tr)}, VLM 필요 {len(need)} · 3프레임 이상 {len(n3)}')
        print(f'    호출 {len(ca)}, 지속 트랙 판단 {len(j3)}/{len(n3)} = {len(j3) / len(n3):.1%}, VLM 판정 트랙 {len(lat)}, 낮은 가치 호출 {len(low)} '
              f'(1프레임 {sum(by[c["track"]]["hits"] == 1 for c in ca)} · 탐지기 판정 {sum(by[c["track"]]["decided_by"] in ("det", "det+vlm") for c in ca)})')
        print(f'    판단 지연 p50/p95 {np.percentile(lat, 50):.1f}/{np.percentile(lat, 95):.1f} s, ≤ 60 s {np.mean(lat <= 60):.1%}, '
              f'T p50 {med([c["T_s"] for c in ca]):.2f} s, prefill 토큰당 {med([c["timings"]["prompt_per_token_ms"] for c in ca]):.1f} ms, 대기 p95 {np.percentile([c["wait_s"] for c in ca], 95):.1f} s')
        for nm, S in (('VLM 쉼', idle), ('호출 중', call)):
            print(f'    프레임 {nm} {len(S)}장: 합계 p50 {med([f["ms"]["total"] for f in S]):.0f} ms, 추론 p50 {med([f["ms"]["infer"] for f in S]):.0f}, '
                  f'추적·큐 p50 {med([f["ms"]["track_queue"] for f in S]):.1f}, 처리 늦음 p95 {np.percentile([f["lag_s"] for f in S], 95):.2f} s')
    for name, P in (('11/01', os.path.join(OLD_E4, '..', 'e4cas_1101_1636')), ('11/07', os.path.join(NEW, 'e4'))):
        for f in sorted(glob.glob(os.path.join(P, 'mem_*.summary.json'))):
            m = json.load(open(f))
            print(f'  메모리 {name} {os.path.basename(f)[4:-13]}: 합계 최대 {m["sum_rss_peak_mb_sampled"]} MB, 최고 {m["temp_max_c"]} °C, 스로틀 {m["throttled_seen"]}')


def replay():
    print('== 큐 재생과 Pi 비교 (11/07 기록, --horizon detect, 처리 늦음 ±1 s 잡음 시드 20개)')
    for k in ('mh1', 'mh2_sk025'):
        R = [json.load(open(f)) for f in glob.glob(os.path.join(KIT, 'outputs', 'queue_replay', 'run1107', 'jitter', f'{k}_s*.json'))]
        if not R:
            continue
        v = np.array([r['persist_judged'] for r in R])
        p95 = np.array([r['lat_p95'] for r in R])
        print(f'  {k}: 지속 트랙 판단 p50 {np.median(v):.0f} (범위 {v.min()}–{v.max()}, 분모 {R[0]["need3"]}), 낮은 가치 호출 범위 '
              f'{min(r["low_value_calls"] for r in R)}–{max(r["low_value_calls"] for r in R)}, 판단 지연 p95 범위 {p95.min()}–{p95.max()} s')
    for f in ('mh2_sk025_hzdet', 'mh2_sk025'):
        p = os.path.join(KIT, 'outputs', 'queue_replay', 'run1107', f + '.json')
        if os.path.exists(p):
            r = json.load(open(p))
            print(f'  잡음 없음 {f}: 지속 트랙 판단 {r["persist_judged"]}/{r["need3"]}, 판단 지연 p95 {r["lat_p95"]} s, 트랙 번호 불일치 {r["track_id_mismatch"]}')


if __name__ == '__main__':
    tiles()
    frames4k()
    vlm()
    e4_cascade()
    replay()
