"""E4 결과 요약 · 채점 (2026-11-01). 44_e4_run.py 출력 폴더를 하나 이상 받아 표 한 줄씩 낸다.

1) 처리: 처리 · 버린 프레임, 실효 FPS(처리 수 / 벽시계), 단계별 ms(디코드 · 수평선 · 입력 만들기 · 추론 · 후처리) p50 · p95,
   VLM 유휴 / 호출 중 프레임 지연을 나눠서(같은 코어를 나눠 쓴다), 찍힌 시각 → 처리 끝 지연(lag) p95
2) 수평선: 출처 비율(detect · hold · imu · center), 영상 검출값과 IMU 수평선 차(px) 중앙값 · p90, 쓴 수평선과 IMU · 물가선 차
3) 호출: 수, 실제 분당 호출, T · 큐 대기 p50 · p95, 답 분포, 오류, 재호출(hold)
4) 트랙 · 판단 지연: 트랙 수, 결정 출처(det · vlm · det+vlm), VLM 판단 지연(첫 탐지 → VLM 답) p50 · p95 · 60 s 이내 비율,
   큐에서 버린 트랙(이유별), 끝까지 결정 못 한 기타 물체 트랙
5) MODS 정답(clip 이 있으면): 처리한 프레임의 정답 박스(무시 영역 제외) 중 후보(conf ≥ 0.05)가 IoU ≥ 0.3 으로 겹친 비율(클래스별),
   선박 정답을 탐지기가 vessel(conf ≥ 0.25)로 낸 비율, 불린 트랙의 정답 클래스(트랙이 지난 프레임에서 다수결)와 VLM 답 일치(configs/e4.yaml mods_answer_ok)
   MODS 에는 추적 ID 가 없어 '정답 물체' 단위 판단 지연은 못 낸다(우리 추적기의 트랙 단위만).

출력: 표준출력 표, --out 이 있으면 json
사용: python scripts/45_e4_score.py logs/e4/<tag1> [logs/e4/<tag2> ...] [--out logs/e4/summary.json]
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, load_yaml  # noqa: E402

E4 = load_yaml('e4.yaml')
OK = E4['mods_answer_ok']


def jl(p):
    if not os.path.exists(p):
        return []
    op = gzip.open if p.endswith('.gz') else open
    with op(p, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def q(v, p):
    v = [x for x in v if x is not None]
    return round(float(np.percentile(v, p)), 2) if v else None


def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(ix, 0) * max(iy, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def gt_part(cfg, frames, dets, calls, det_conf):
    clips = cfg['args'].get('clip') or []
    if not clips:
        return None
    gt = {}
    for cp in clips:
        cp = cp if os.path.isabs(cp) or os.path.exists(cp) else os.path.join(KIT, cp)
        for r in jl(cp):
            gt[r['frame_id']] = [b for b in r['boxes'] if not b[6]]
    names = load_yaml('data.yaml')['class_names'][load_yaml('data.yaml')['class_mode']]
    hit, tot, ves_named = Counter(), Counter(), [0, 0]
    track_gt = {}
    for d in dets:
        g = gt.get(d['frame_id'])
        if g is None:
            continue
        for b in g:
            tot[b[0]] += 1
            m = [(iou(b[2:6], db), k) for k, db in enumerate(d['boxes'])]
            best = max(m, default=(0, -1))
            if best[0] >= 0.3:
                hit[b[0]] += 1
            if b[0] == 'vessel':
                ves_named[1] += 1
                ves_named[0] += any(v >= 0.3 and names[int(np.argmax(d['scores'][k]))] == 'vessel' and max(d['scores'][k]) >= det_conf for v, k in m)
        for k, db in enumerate(d['boxes']):          # 트랙 → 정답 클래스(겹친 정답의 다수결, 없으면 배경)
            m = max(((iou(b[2:6], db), b[0]) for b in g), default=(0, None))
            track_gt.setdefault(d['tracks'][k], Counter())[m[1] if m[0] >= 0.3 else 'background'] += 1
    res = dict(cand_recall={c: round(hit[c] / tot[c], 3) for c in tot}, gt_boxes=dict(tot),
               vessel_named=round(ves_named[0] / ves_named[1], 3) if ves_named[1] else None)
    cc = Counter()
    for c in calls:
        if not c.get('key'):
            continue
        g = track_gt.get(c['track'], Counter()).most_common(1)
        g = g[0][0] if g else 'background'
        ok = c['key'] in ('none_water', 'none_land') if g == 'background' else c['key'] in OK.get(g, [])
        cc[(g, 'ok' if ok else ('hold' if c['key'] == 'cannot_tell' else 'wrong'))] += 1
    res['calls_by_gt'] = {f'{g}/{v}': n for (g, v), n in sorted(cc.items())}
    for g in ('vessel', 'person', 'other', 'background'):
        n = sum(n for (gg, _), n in cc.items() if gg == g)
        if n:
            res[f'vlm_acc_{g}'] = round(cc[(g, 'ok')] / n, 3)
    return res


def summarize(d):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    fr, calls, trs = jl(os.path.join(d, 'frames.jsonl')), jl(os.path.join(d, 'calls.jsonl')), jl(os.path.join(d, 'tracks.jsonl'))
    dets = jl(os.path.join(d, 'dets.jsonl.gz'))
    wall = cfg.get('wall_s') or (fr[-1]['cap_wall'] - fr[0]['cap_wall'] if fr else 0)
    st = lambda k, sel=None: [f['ms'][k] for f in fr if sel is None or f['vlm_busy'] == sel]  # noqa: E731
    out = dict(run=os.path.basename(os.path.normpath(d)), mode=cfg['args']['mode'], horizon=cfg['args']['horizon'], gate=cfg['args']['gate'],
               threads=cfg['args']['threads'], realtime=cfg.get('realtime'), frames=cfg.get('n_frames'), processed=len(fr),
               skipped=cfg.get('skipped'), wall_s=wall)
    span = (fr[-1]['cap_wall'] + fr[-1]['lag_s'] - fr[0]['cap_wall']) if fr else 0     # 재생 구간(끝의 큐 비우기 대기 제외)
    out['fps'] = round(len(fr) / span, 3) if span else None                              # 실시간이면 재생 속도(1 fps)를 넘지 못한다
    out['fps_capacity'] = round(1000 / np.mean([f['ms']['total'] for f in fr]), 3) if fr else None   # 1 / 평균 프레임 처리 시간
    out['drop_rate'] = round(cfg.get('skipped', 0) / max(len(fr) + cfg.get('skipped', 0), 1), 3)
    out['ms'] = {k: dict(p50=q(st(k), 50), p95=q(st(k), 95)) for k in ('decode', 'horizon', 'tiles', 'infer', 'post', 'total')}
    out['total_ms_idle'] = dict(p50=q(st('total', False), 50), p95=q(st('total', False), 95), n=len(st('total', False)))
    out['total_ms_vlm'] = dict(p50=q(st('total', True), 50), p95=q(st('total', True), 95), n=len(st('total', True)))
    out['lag_p95_s'] = q([f['lag_s'] for f in fr], 95)
    src = Counter(f['hz_src'] for f in fr)
    out['horizon_src'] = {k: round(v / len(fr), 3) for k, v in src.items()} if fr else {}
    out['det_err_imu_px'] = dict(p50=q([f.get('det_err_imu') for f in fr], 50), p90=q([f.get('det_err_imu') for f in fr], 90))
    out['used_err_imu_px'] = dict(p50=q([f.get('hz_err_imu') for f in fr], 50), p90=q([f.get('hz_err_imu') for f in fr], 90))
    out['used_err_gt_px'] = dict(p50=q([f.get('hz_err_gt') for f in fr], 50), p90=q([f.get('hz_err_gt') for f in fr], 90))
    ok = [c for c in calls if c.get('key')]
    end_play = fr[0]['cap_wall'] + span if fr else 0
    out['calls'] = dict(n=len(calls), per_min=round(sum(c['start_wall'] <= end_play for c in calls) / span * 60, 2) if span else None,   # 재생 구간 안에서 시작한 호출 errors=sum(1 for c in calls if c.get('error')),
                        T_s=dict(p50=q([c['T_s'] for c in ok], 50), p95=q([c['T_s'] for c in ok], 95)),
                        wait_s=dict(p50=q([c['wait_s'] for c in calls], 50), p95=q([c['wait_s'] for c in calls], 95)),
                        answers=dict(Counter(c['key'] for c in ok)), requeue=sum(1 for c in calls if c.get('requeue')))
    lat = [t['vlm_latency_s'] for t in trs if t.get('vlm_latency_s') is not None]
    unnamed = [t for t in trs if t['det_key'] == 'other_obj']
    out['tracks'] = dict(n=len(trs), decided_by=dict(Counter(t['decided_by'] for t in trs)), dropped=dict(Counter(t['dropped'] for t in trs if t['dropped'])),
                         other_obj=len(unnamed), other_obj_undecided=sum(1 for t in unnamed if not t['decided_by']),
                         vlm_latency_s=dict(p50=q(lat, 50), p95=q(lat, 95), le60=round(np.mean(np.array(lat) <= 60), 3) if lat else None, n=len(lat)),
                         det_latency_s=dict(p95=q([t['latency_s'] for t in trs if t['decided_by'] == 'det'], 95)))
    out['gt'] = gt_part(cfg, fr, dets, calls, E4['detector']['det_conf'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    res = [summarize(d) for d in a.runs if os.path.isdir(d)]
    print('| 실행 | 구성 | 수평선 | 처리/버림 | FPS (재생 · 처리 능력) | 프레임 ms p50/p95 (유휴 · 호출 중) | 수평선 ms p50 | 추론 ms p50 | 수평선 출처 | 검출−IMU px p50/p90 | 호출 수 · 분당 | T p50 | 대기 p95 | VLM 판단 지연 p50/p95 · ≤60s |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in res:
        c, t = r['calls'], r['tracks']['vlm_latency_s']
        print(f"| {r['run']} | {r['mode']} t{r['threads']} | {r['horizon']} | {r['processed']}/{r['skipped']} | {r['fps']} · {r['fps_capacity']} | "
              f"{r['total_ms_idle']['p50']}/{r['total_ms_idle']['p95']} · {r['total_ms_vlm']['p50']}/{r['total_ms_vlm']['p95']} | {r['ms']['horizon']['p50']} | {r['ms']['infer']['p50']} | "
              f"{r['horizon_src']} | {r['det_err_imu_px']['p50']}/{r['det_err_imu_px']['p90']} | {c['n']} · {c['per_min']} | {c['T_s']['p50']} | {c['wait_s']['p95']} | "
              f"{t['p50']}/{t['p95']} · {t['le60']} |")
    for r in res:
        print(f"\n[{r['run']}] 트랙 {r['tracks']['n']}, 결정 {r['tracks']['decided_by']}, 큐에서 버림 {r['tracks']['dropped']}, "
              f"기타 물체 트랙 {r['tracks']['other_obj']} 중 결정 못 함 {r['tracks']['other_obj_undecided']}; 답 {r['calls']['answers']}")
        if r['gt']:
            print(f"  MODS 정답: 후보 재현율 {r['gt']['cand_recall']} (박스 {r['gt']['gt_boxes']}), 선박 이름 맞힘 {r['gt']['vessel_named']}, "
                  f"호출 {r['gt']['calls_by_gt']}")
    if a.out:
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
