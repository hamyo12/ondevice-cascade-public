"""호출 조건 재생 (개선안 6.2·6.3·6.5, E3). 저장한 VLM 답으로 "이 조건이었다면 무엇을 불렀을까"를 다시 계산한다. VLM 을 다시 돌리지 않는다.

입력: 26_make_cand_crops.py 출력 폴더(crops.csv: 후보와 탐지 점수, gt_objects.csv: 정답, meta.json) + 32_vlm_run.py 출력 jsonl.
      --runs 를 주지 않으면 VLM 이 늘 맞힌다고 보고 계산한다(호출 조건만의 상한, assume_perfect_vlm).

호출 조건(개선안 6.3; 점수가 큰 후보부터 부른다, 부르는 수 k 를 늘려 가며 곡선을 그린다. 점수는 모두 "클수록 먼저")
  always ① 전부 · conf ② 신뢰도가 낮은 순(1 − conf) · entropy ③ 클래스 점수 엔트로피가 높은 순 · energy ③ 에너지가 높은 순(증거가 약함, 순위 정규화)
  size ④ 박스가 큰 순(순위 정규화. VLM 이 읽을 수 있는 크기부터, 방향은 확인 필요) · conf_or_entropy ⑥ 같은 비율 q 로 ②와 ③을 합친 것
  class ⑧ (2026-10-27) 탐지기가 이름을 붙이지 않는 클래스(data.yaml unnamed_classes, 예: other_obj)를 먼저(1 + 엔트로피), 나머지는 엔트로피 순.
        신뢰도 게이트는 신뢰도 높은 other_obj 를 부르지 않지만 이 게이트는 부른다. ship4 에서 ②와의 차이가 "이름 없는 클래스" 설계의 효과다.
  class_conf ⑩ (2026-10-29) class 와 같되 이름 없는 클래스 박스를 신뢰도 ≥ --class-conf(기본 --det-conf) 일 때만 먼저(그 안에서는 신뢰도 높은 순), 나머지는 엔트로피 순.
        처음 보는 항구(여수항7·8)에서 other_obj 박스의 87% 가 배경(신뢰도 p50 0.19)이라 class 게이트가 entropy 보다 나빴다(0.948 > 0.911). 본 항구의 other_obj 는 p50 0.54–0.70.
  class_x_conf ⑩ 이름 없는 클래스 박스를 전부 먼저 부르되 그 안에서 신뢰도 높은 순(class 는 엔트로피 순). 문턱 없이 순서만 바꾼 것.
  alt ⑪ (2026-10-29) class 줄과 entropy 줄을 번갈아 부른다(호출 순위 = min(2·class 순위, 2·entropy 순위 + 1)). 항구를 모를 때의 절충:
        class_conf·class_x_conf 는 본 항구(test)에서 class 보다 좋았지만(2/분 0.58·0.56 < 0.645) 처음 보는 항구에서는 더 나빴다(0.99; 고신뢰 other_obj 도 배경).
  +hz ⑨ (2026-10-27) 수평선 타당성 항(피드백 검토 2.3 (c)): 박스 아래 끝이 수평선보다 --hz-margin px 이상 위면 점수 × 0.1(해면 물체가 아니다, 뒤로),
        아래면 × (1 + 0.5 × min(아래 거리 / --hz-scale, 1))(가까운 것 먼저). 수평선이 없거나 inlier 가 data.yaml tiles.horizon_gate 미만이면 × 1(끔).
        conf·entropy·class 에 붙여 '<gate>+hz' 로 낸다. 기여 = 같은 호출률에서 켠 곡선과 끈 곡선의 간격.
  never ⑦ 부르지 않음 · random 같은 수를 무작위로(시드 20개 평균) · oracle 탐지기만으로는 틀리는 정답 후보 → 배경 후보 순(상한)
  ⑤ 신규 출현(추적)은 연속 영상이 필요해 여기서 빠진다(MODS 재생에서).
  엔트로피 = 클래스 점수를 합 1 로 맞춘 분포의 엔트로피 / log(nc). 에너지 = −log Σ exp(logit), logit = log(s / (1 − s)).

지표(개선안 6.5, 정답 박스 기준; 후보는 IoU ≥ 0.3 으로 정답 하나에 짝지어져 있다)
  calls_per_frame, call_frac(후보 대비), calls_per_min(= calls_per_frame × fps × 60, fps 는 vlm.yaml budget.fps)
  unk_miss  held-out(meta.json held_out = 탐지기가 이름을 붙이지 않는 클래스) 정답 중, 불린 후보가 하나도 없거나 VLM 이 '없음'(none_water·none_land)으로 답한 비율.
            원인별(2026-10-27): unk_no_cand(겹치는 후보 자체가 없음, 탐지기 몫) + unk_not_called(후보는 있으나 안 불림, 게이트 몫) + unk_vlm_none(불렸으나 '없음', VLM 몫)
  unk_hold  같은 정답 중 VLM 이 판단 불가(cannot_tell)로 답한 비율. 경보를 유지하므로 놓침이 아니라 따로 센다
  unk_vlm_wrong  불렸으나 다른 범주로 답한 비율. unk_miss + unk_hold + unk_vlm_wrong + sys_acc_unk = 1
  sys_acc   모든 정답의 최종 범주가 맞은 비율. 최종 범주 = 불린 후보가 있으면 VLM 답, 없으면 conf ≥ --det-conf 인 후보의 탐지 클래스, 둘 다 없으면 놓침.
            탐지 클래스가 이름이 아니면(other_obj) 오답이다 → held-out 점수는 VLM 몫만 남는다
  sys_acc_unk  sys_acc 를 held-out 정답에서만
  bg_filter 불린 배경 후보(정답 없음) 중 VLM 이 '없음'으로 거른 비율
호출률 환산(2026-10-27): --targets-per-min 의 분당 N 회마다 프레임당 호출 수 = N / (fps × 60) 로 바꿔 요약한다. AI-Hub 는 시간축이 없어 분당 단위는 이 환산으로만 쓴다.
신뢰구간: --targets·--targets-per-min 의 호출률마다 장면 부트스트랩 95% 구간(unk_miss, sys_acc)과 무작위 대비 차이(쌍대).

출력: {out}/curves.csv, {out}/summary.json, {out}/curves.png
사용: python scripts/34_trigger_sim.py --cands vlm_cand/ship2_mix_yolo11n_test --runs vlm_cand/.../out_q8_T1.jsonl --out outputs/e3/n_test_q8 \
        [--targets 0.1,0.25] [--targets-per-min 1,2,4] [--no-horizon]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import horizon_y, load_horizons, load_yaml  # noqa: E402

CFG = load_yaml('data.yaml')
V = load_yaml('vlm.yaml')
NONE = ('none_water', 'none_land')
UNNAMED = CFG.get('unnamed_classes') or []
BUDGET = V.get('budget') or {}


def rank01(v):
    """순위를 0–1 로(클수록 1). 단위가 다른 점수에 수평선 배율을 곱할 수 있게 한다."""
    r = np.argsort(np.argsort(v, kind='stable'), kind='stable')
    return r / max(len(v) - 1, 1)


def gate_scores(c, nc, det_key, class_conf=0.25):
    s = np.clip(c[[f's{i}' for i in range(nc)]].values.astype(float), 1e-6, 1 - 1e-6)
    p = s / s.sum(1, keepdims=True)
    ent = -(p * np.log(p)).sum(1) / np.log(nc) if nc > 1 else np.zeros(len(s))
    logit = np.log(s / (1 - s))
    mx = logit.max(1, keepdims=True)
    energy = -(mx[:, 0] + np.log(np.exp(logit - mx).sum(1)))
    conf = c.det_conf.values.astype(float)
    unnamed = np.isin(det_key, UNNAMED).astype(float)
    pri = unnamed * (conf >= class_conf)                    # class_conf: 신뢰도 문턱을 넘은 이름 없는 박스만 먼저
    return {'conf': 1 - conf, 'entropy': ent, 'energy': rank01(energy), 'size': rank01(c.h_px.values),
            'class': unnamed + ent,
            'class_conf': pri * (2 + conf) + (1 - pri) * ent,          # 먼저 부르는 쪽은 신뢰도 순(2 + conf ≥ 2 > ent), 나머지는 엔트로피 순
            'class_x_conf': unnamed * (2 + conf) + (1 - unnamed) * ent}


def horizon_term(c, margin, scale):
    """후보별 수평선 타당성 배율. 박스 좌표·수평선이 없으면 None(항을 끈다)."""
    if not {'x1', 'x2', 'y2'} <= set(c.columns):
        print('주의: 후보에 박스 좌표가 없어 수평선 항을 끈다')
        return None
    hz = {e: load_horizons(e) for e in c.env.unique()}
    if not any(hz.values()):
        print('주의: data/horizons 에 수평선이 없어 수평선 항을 끈다')
        return None
    gate = CFG['tiles'].get('horizon_gate', 0) or 0
    p = np.ones(len(c))
    for i, (e, s, x1, x2, y2) in enumerate(zip(c.env, c.stem, c.x1, c.x2, c.y2)):
        h = hz[e].get(s)
        if h is None or (h[2] is not None and h[2] < gate):
            continue
        below = y2 - horizon_y(h, (x1 + x2) / 2)
        p[i] = 0.1 if below < -margin else 1 + 0.5 * min(max(below, 0.0) / scale, 1.0)
    return p


class Sim:
    """후보·정답·VLM 답을 배열로 들고, 불린 후보 집합(bool 배열)마다 지표를 낸다."""

    def __init__(self, c, gt, vlm_key, n_frames, det_conf, names, held_out, fps):
        self.c, self.gt, self.n_frames, self.fps = c, gt, n_frames, fps
        self.held = gt.gt_cls.isin(held_out).values
        self.gt_key = gt.gt_cls.map(V['gt_map']).fillna('other').values
        gidx = {k: i for i, k in enumerate(zip(gt.env, gt.stem, gt.gt_i))}
        self.cg = np.array([gidx.get((e, s, int(g)), -1) if g >= 0 else -1 for e, s, g in zip(c.env, c.stem, c.gt_i)])
        self.vk = vlm_key
        self.det_key = np.array(names, object)[c.det_cls.values]
        self.conf = c.det_conf.values
        self.det_ok = self.conf >= det_conf
        self.scene_gt = gt.scene.values
        self.has_cand = np.zeros(len(gt), bool)
        self.has_cand[self.cg[self.cg >= 0]] = True

    def metrics(self, called, per_gt=False):
        G = len(self.gt)
        m = called & (self.cg >= 0)
        # 정답마다 불린 후보 중 신뢰도 최고의 VLM 답
        vans = np.full(G, None, object)
        order = np.argsort(self.conf[m])                       # 오름차순으로 덮어써 마지막(최고)이 남는다
        gi, vk = self.cg[m][order], self.vk[m][order]
        vans[gi] = vk
        dans = np.full(G, None, object)
        md = self.det_ok & (self.cg >= 0)
        order = np.argsort(self.conf[md])
        dans[self.cg[md][order]] = self.det_key[md][order]
        called_gt = vans != None  # noqa: E711
        final = np.where(called_gt, vans, dans)
        vs = vans.astype(str)
        none_ans = called_gt & np.isin(vs, NONE)
        hold = called_gt & (vs == 'cannot_tell')
        ok = final == self.gt_key
        wrong_ans = called_gt & ~none_ans & ~hold & ~ok
        caught = called_gt & ~none_ans
        not_called = self.has_cand & ~called_gt
        bg = called & (self.cg < 0)
        H = self.held
        f = (lambda v: float(v[H].mean())) if H.any() else (lambda v: np.nan)  # noqa: E731
        cpf = called.sum() / self.n_frames
        r = dict(calls=int(called.sum()), calls_per_frame=cpf, calls_per_min=cpf * self.fps * 60, call_frac=called.mean() if len(called) else 0.0,
                 unk_miss=f(~caught), unk_no_cand=f(~self.has_cand), unk_not_called=f(not_called), unk_vlm_none=f(none_ans),
                 unk_hold=f(hold), unk_vlm_wrong=f(wrong_ans),
                 sys_acc=float(ok.mean()), sys_acc_unk=f(ok),
                 bg_filter=float(np.isin(self.vk[bg].astype(str), NONE).mean()) if bg.any() else np.nan)
        if per_gt:
            return r, dict(miss=~caught, ok=ok)
        return r


def scene_boot(per, held, scenes, n, seed=0, base=None):
    """장면 부트스트랩: unk_miss·sys_acc 의 95% 구간. base(무작위 게이트의 정답별 결과)가 있으면 (이 조건 − 무작위) 차이의 구간."""
    us = np.unique(scenes)
    sid = np.searchsorted(us, scenes)
    draw = np.random.default_rng(seed).integers(0, len(us), (n, len(us)))
    cnt = np.stack([np.bincount(d, minlength=len(us)) for d in draw])   # 부트스트랩마다 장면별 뽑힌 횟수
    out = {}
    for name, key, mask in (('unk_miss', 'miss', held), ('sys_acc', 'ok', np.ones_like(held))):
        if not mask.any():
            continue
        den = cnt @ np.bincount(sid[mask], minlength=len(us)).astype(float)
        rate = lambda v: (cnt @ np.bincount(sid[mask], weights=v[mask].astype(float), minlength=len(us))) / np.maximum(den, 1e-9)  # noqa: E731
        val = rate(per[key])
        out[name] = [round(float(np.percentile(val, 2.5)), 4), round(float(np.percentile(val, 97.5)), 4)]
        if base is not None:
            dv = val - rate(base[key])
            out[name + '_minus_random'] = [round(float(np.percentile(dv, 2.5)), 4), round(float(np.percentile(dv, 97.5)), 4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', required=True, help='26_make_cand_crops.py 출력 폴더')
    ap.add_argument('--runs', default='', help='32_vlm_run.py 출력 jsonl. 없으면 VLM 이 늘 맞힌다고 본다')
    ap.add_argument('--out', required=True)
    ap.add_argument('--det-conf', type=float, default=0.25, help='부르지 않은 후보를 탐지 결과로 인정할 신뢰도')
    ap.add_argument('--points', type=int, default=60)
    ap.add_argument('--targets', default='0.1,0.25,0.5,1.0', help='요약할 호출률(프레임당 호출 수)')
    ap.add_argument('--targets-per-min', default='0.5,1,2,4', help='요약할 분당 호출 수 N. vlm.yaml budget.calls_per_min 은 늘 포함한다')
    ap.add_argument('--fps', type=float, default=float(BUDGET.get('fps', 1.0)), help='분당 환산에 쓰는 탐지 경로 FPS')
    ap.add_argument('--hz-margin', type=float, default=20, help='수평선 항: 박스 아래 끝이 수평선보다 이만큼(px) 위면 뒤로 미룬다(제안)')
    ap.add_argument('--hz-scale', type=float, default=400, help='수평선 항: 아래 거리 배율이 포화하는 거리(px, 제안)')
    ap.add_argument('--no-horizon', action='store_true', help='수평선 항(+hz) 곡선을 내지 않는다')
    ap.add_argument('--held-out', default='', help='held-out 클래스를 덮어쓴다(쉼표, 예: 부표,기타부유물 = 등대 제외). 기본은 meta.json 의 held_out')
    ap.add_argument('--class-conf', type=float, default=None, help='class_conf 게이트의 신뢰도 문턱(기본 --det-conf)')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--random-seeds', type=int, default=20)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.cands, 'meta.json')))
    c = pd.read_csv(os.path.join(a.cands, 'crops.csv'), dtype={'stem': str})
    gt = pd.read_csv(os.path.join(a.cands, 'gt_objects.csv'), dtype={'stem': str})
    mode_cls = meta.get('class_mode', CFG['class_mode'])
    names = CFG['class_names'][mode_cls]
    nc = len(names)
    if a.runs:
        r = pd.DataFrame([json.loads(l) for l in open(a.runs, encoding='utf-8') if l.strip()])[['crop_id', 'key']]
        c = c.merge(r, on='crop_id', how='left')
        miss = c.key.isna().sum()
        if miss:
            print(f'주의: VLM 답이 없는 후보 {miss}개. 불리면 "판단 불가"로 본다')
        vk = c.key.fillna('cannot_tell').values.astype(object)
        mode = os.path.basename(a.runs)
    else:
        vk = np.where(c.kind == 'object', c.gt_cls.map(V['gt_map']).fillna('other'), 'none_water').astype(object)
        mode = 'assume_perfect_vlm'
    held_out = [x for x in a.held_out.split(',') if x] or meta['held_out']
    if held_out != meta['held_out']:
        print(f'held-out 덮어씀: {meta["held_out"]} → {held_out}')
    sim = Sim(c, gt, vk, meta['frames'], a.det_conf, names, held_out, a.fps)
    N = len(c)
    ks = np.unique(np.round(np.linspace(0, N, a.points)).astype(int))
    sc = gate_scores(c, nc, sim.det_key, a.class_conf if a.class_conf is not None else a.det_conf)
    # alt ⑪ (2026-10-29): class 줄과 entropy 줄을 번갈아 부른다(항구를 모를 때의 절충. 본 항구에서는 class 가, 처음 보는 항구에서는 entropy 가 좋았다).
    #   후보의 호출 순위 = min(2 × class 순위, 2 × entropy 순위 + 1). 점수는 "클수록 먼저"라 음수로 둔다.
    rk = lambda v: np.argsort(np.argsort(-v, kind='stable'), kind='stable')  # noqa: E731
    sc['alt'] = -np.minimum(2 * rk(sc['class']), 2 * rk(sc['entropy']) + 1).astype(float)
    p = None if a.no_horizon else horizon_term(c, a.hz_margin, a.hz_scale)
    if p is not None:
        for g in ('conf', 'entropy', 'class'):
            sc[g + '+hz'] = sc[g] * p
    gates = [g for g in sc if g not in ('energy', 'size')] + ['energy', 'size']
    # 오라클 순서: 탐지기만으로는 틀리는 정답 후보(클래스가 다르거나 신뢰도가 --det-conf 미만) → 배경 후보(오호출) → 나머지
    gkey = np.array([V['gt_map'].get(g, 'other') for g in c.gt_cls], object)
    wrong = np.where((sim.cg >= 0) & ((gkey != sim.det_key) | ~sim.det_ok), 2.0, np.where(sim.cg < 0, 1.0, 0.0))
    rng = np.random.default_rng(0)
    oracle = wrong.astype(float) + rng.random(N) * 1e-3
    rows = []

    def sweep(gate, score):
        order = np.argsort(-score, kind='stable')
        for k in ks:
            called = np.zeros(N, bool)
            called[order[:k]] = True
            rows.append(dict(gate=gate, k=int(k), **sim.metrics(called)))

    for g in gates:
        sweep(g, sc[g])
    sweep('oracle', oracle)
    rr = []
    for s in range(a.random_seeds):
        order = np.random.default_rng(100 + s).permutation(N)
        for k in ks:
            called = np.zeros(N, bool)
            called[order[:k]] = True
            rr.append(dict(k=int(k), **sim.metrics(called)))
    rows += [dict(gate='random', **x) for x in pd.DataFrame(rr).groupby('k').mean().reset_index().to_dict('records')]
    rk = {g: np.argsort(np.argsort(-sc[g], kind='stable'), kind='stable') for g in ('conf', 'entropy')}
    for q in np.linspace(0, 1, a.points):
        called = (rk['conf'] < q * N) | (rk['entropy'] < q * N)
        rows.append(dict(gate='conf_or_entropy', k=int(called.sum()), **sim.metrics(called)))
    for g, called in (('always', np.ones(N, bool)), ('never', np.zeros(N, bool))):
        rows.append(dict(gate=g, k=int(called.sum()), **sim.metrics(called)))
    cur = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    cur.to_csv(os.path.join(a.out, 'curves.csv'), index=False, encoding='utf-8', float_format='%.5f')

    # 목표 호출률(프레임당·분당)에서 요약 + 장면 부트스트랩
    per_min = sorted({float(x) for x in a.targets_per_min.split(',') if x} | {float(BUDGET.get('calls_per_min', 2))})
    targets = [(f'{t:g}/frame', t) for t in (float(x) for x in a.targets.split(',') if x)]
    targets += [(f'{n:g}/min', n / (a.fps * 60)) for n in per_min]
    summ = dict(cands=os.path.abspath(a.cands), vlm=mode, class_mode=mode_cls, held_out=held_out, frames=meta['frames'], candidates=N,
                cand_per_frame=round(N / meta['frames'], 3), gt=len(gt), held_out_gt=int(sim.held.sum()), det_conf=a.det_conf,
                class_conf=a.class_conf if a.class_conf is not None else a.det_conf,
                budget=dict(fps=a.fps, calls_per_min=BUDGET.get('calls_per_min')), horizon_term=p is not None,
                never=sim.metrics(np.zeros(N, bool)), always=sim.metrics(np.ones(N, bool)), targets={})
    for label, t in targets:
        k = int(min(round(t * meta['frames']), N))
        rorder = np.random.default_rng(100).permutation(N)
        rc = np.zeros(N, bool); rc[rorder[:k]] = True
        _, base = sim.metrics(rc, per_gt=True)
        d = {}
        for g in gates + ['oracle', 'random']:
            called = rc if g == 'random' else np.isin(np.arange(N), np.argsort(-(oracle if g == 'oracle' else sc[g]), kind='stable')[:k])
            m, per = sim.metrics(called, per_gt=True)
            m['ci'] = scene_boot(per, sim.held, sim.scene_gt, a.boot, base=None if g == 'random' else base) if a.boot else None
            d[g] = m
        summ['targets'][label] = dict(k=k, calls_per_frame=t, gates=d)
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), ensure_ascii=False, indent=1, default=float)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        # 게이트마다 색을 고정하고 +hz 는 같은 색의 점선으로 (2026-10-28: 기본 색 순환에서 class 와 size 가 같은 파란색이었다)
        colors = {'conf': 'C0', 'entropy': 'C1', 'energy': 'C2', 'size': 'C3', 'class': 'C4', 'conf_or_entropy': 'C5', 'class_conf': 'C6',
                  'random': 'C7', 'oracle': 'C8', 'class_x_conf': 'C9', 'alt': 'black'}
        for g, x in cur[~cur.gate.isin(['always', 'never'])].groupby('gate'):
            x = x.sort_values('calls_per_frame')
            base = g[:-3] if g.endswith('+hz') else g
            ls = '--' if g in ('random', 'oracle') else (':' if g.endswith('+hz') else '-')
            ax[0].plot(x.calls_per_frame, x.unk_miss, ls, color=colors.get(base), label=g)
            ax[1].plot(x.calls_per_frame, x.sys_acc, ls, color=colors.get(base), label=g)
        for n in per_min:
            for x in ax:
                x.axvline(n / (a.fps * 60), color='gray', lw=0.6, alpha=.6)
            ax[0].text(n / (a.fps * 60), 1.0, f'{n:g}/min', fontsize=7, rotation=90, va='top', ha='right', color='gray')
        ax[0].set(xlabel=f'calls per frame ({a.fps:g} FPS)', ylabel='held-out miss rate', title='E3: miss vs call rate')
        ax[1].set(xlabel=f'calls per frame ({a.fps:g} FPS)', ylabel='system category accuracy', title=f'VLM: {mode}')
        ax[0].legend(fontsize=7)
        for x in ax:
            x.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'curves.png'), dpi=120)
    except ImportError:
        pass
    print(json.dumps({k: summ[k] for k in ('vlm', 'class_mode', 'frames', 'candidates', 'cand_per_frame', 'gt', 'held_out_gt', 'horizon_term', 'never', 'always')},
                     ensure_ascii=False, default=float))
    for label, v in summ['targets'].items():
        print(f'호출률 {label} (k={v["k"]}, 후보의 {v["k"] / max(N, 1):.1%}):',
              {g: (round(m['unk_miss'], 3), round(m['sys_acc'], 3)) for g, m in v['gates'].items()})


if __name__ == '__main__':
    main()
