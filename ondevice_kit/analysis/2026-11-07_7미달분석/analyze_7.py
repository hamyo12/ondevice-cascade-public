"""⑦ 미달 분석 (2026-11-07): Always-on 은 맞혔는데 Cascade(분당 2회)는 틀린 held-out 정답이 누구이고 왜 못 불렸나.

34_trigger_sim.py 의 Sim · gate_scores · horizon_term 을 그대로 불러(같은 채점) 정답 물체 단위로 결과를 뽑는다. VLM 을 새로 돌리지 않는다(서버 BF16 저장 답).
- 손실(loss) = Always-on 맞음 & Cascade 틀림. ⑦ 비율(Cascade / Always-on)을 깎는 것은 이것뿐이다(이득 = 반대 방향).
- 손실의 원인: not_called(그 정답의 후보가 하나도 안 불림) / other_cand(다른 후보가 불려 답이 다름).
- not_called 손실 정답의 최고 후보가 게이트 순위에서 어디였나(k = 분당 2회 환산 호출 수 대비), 탐지기가 무엇으로 냈나.
- 예산(k 호출)을 무엇이 가져갔나: 불린 후보를 정답 범주(배경 포함) · 탐지 클래스로.

사용 (ondevice_kit 에서): python analysis/2026-11-07_7미달분석/analyze_7.py > analysis/2026-11-07_7미달분석/analyze_7.out
"""
import importlib.util
import json
import os

import numpy as np
import pandas as pd

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_spec = importlib.util.spec_from_file_location('trig', os.path.join(KIT, 'scripts', '34_trigger_sim.py'))
TS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TS)
HELD = ['부표', '등대', '기타부유물']
SETS = [('본 항구 test', 'ship3o_mix_yolo11n_test', ['class', 'alt']),
        ('처음 보는 항구 여수7·8', 'ship3o_mix_yolo11n_other', ['entropy', 'alt'])]
PER_MIN = 2


def load(name):
    d = os.path.join(KIT, 'vlm_cand', name)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    c = pd.read_csv(os.path.join(d, 'crops.csv'), dtype={'stem': str})
    gt = pd.read_csv(os.path.join(d, 'gt_objects.csv'), dtype={'stem': str})
    r = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, 'out_bf16_T3_224.jsonl'), encoding='utf-8') if l.strip()])[['crop_id', 'key']]
    c = c.merge(r, on='crop_id', how='left')
    names = TS.CFG['class_names'][meta.get('class_mode', TS.CFG['class_mode'])]
    sim = TS.Sim(c, gt, c.key.fillna('cannot_tell').values.astype(object), meta['frames'], 0.25, names, HELD, 1.0)
    sc = TS.gate_scores(c, len(names), sim.det_key, 0.25)
    rk = lambda v: np.argsort(np.argsort(-v, kind='stable'), kind='stable')  # noqa: E731
    sc['alt'] = -np.minimum(2 * rk(sc['class']), 2 * rk(sc['entropy']) + 1).astype(float)
    return meta, c, gt, sim, sc


def size_bin(h):
    return pd.cut(h, [0, 16, 32, 64, 128, 1e9], right=False, labels=['<16', '16–32', '32–64', '64–128', '≥128'])


def run(label, name, gates):
    meta, c, gt, sim, sc = load(name)
    N, F = len(c), meta['frames']
    k = int(min(round(PER_MIN / 60 * F), N))
    H = sim.held
    _, a = sim.metrics(np.ones(N, bool), per_gt=True)
    print(f'\n######## {label} ({name}): 프레임 {F}, 후보 {N}, held-out 정답 {H.sum()}, 분당 {PER_MIN}회 = 호출 {k}개')
    gtk = gt.assign(always_ok=a['ok'], has_cand=sim.has_cand, size=size_bin(gt.h))
    for g in gates:
        order = np.argsort(-sc[g], kind='stable')
        rank = np.empty(N, int)
        rank[order] = np.arange(N)
        called = rank < k
        m, p = sim.metrics(called, per_gt=True)
        df = gtk.assign(casc_ok=p['ok'])
        # 정답별: 불린 후보가 있나, 최고 순위 후보의 순위 · 탐지 클래스 · 신뢰도
        best = pd.DataFrame(dict(gi=sim.cg, rank=rank, det=sim.det_key, conf=sim.conf, called=called))
        best = best[best.gi >= 0].sort_values('rank').groupby('gi').first()
        df = df.join(best, how='left')
        df['any_called'] = df.called.astype('boolean').fillna(False).astype(bool)
        h = df[H]
        loss = h[h.always_ok & ~h.casc_ok]
        gain = h[~h.always_ok & h.casc_ok]
        print(f'\n=== 게이트 {g}: held-out 정확도 Cascade {m["sys_acc_unk"]:.3f} / Always-on {h.always_ok.mean():.3f} = {m["sys_acc_unk"] / h.always_ok.mean():.0%}'
              f' | 손실 {len(loss)} · 이득 {len(gain)} (순 {len(loss) - len(gain)})')
        print(' 손실 원인:', dict(not_called=int((~loss.any_called).sum()), other_cand=int(loss.any_called.sum())))
        for col in ('gt_cls', 'env', 'size'):
            t = pd.DataFrame(dict(held=h.groupby(col, observed=True).size(), always_ok=h.groupby(col, observed=True).always_ok.sum(),
                                  casc_ok=h.groupby(col, observed=True).casc_ok.sum(), loss=loss.groupby(col, observed=True).size())).fillna(0).astype(int)
            t['ratio'] = (t.casc_ok / t.always_ok.replace(0, np.nan)).round(2)
            print(f' [{col}]\n' + t.to_string())
        nc = loss[~loss.any_called]
        if len(nc):
            print(' 못 불린 손실 정답의 최고 후보: 탐지 클래스', nc.det.value_counts().to_dict(),
                  '| 신뢰도 p50', round(float(nc.conf.median()), 2),
                  '| 순위/k p50', round(float((nc['rank'] / k).median()), 1), '· ≤2k', int((nc['rank'] < 2 * k).sum()), '· ≤4k', int((nc['rank'] < 4 * k).sum()))
            print('  탐지 클래스 × 정답', nc.groupby(['gt_cls', 'det']).size().to_dict())
        # 예산을 가져간 것
        cg = sim.cg[called]
        cat = np.where(cg < 0, '배경', gt.gt_cls.values[np.maximum(cg, 0)])
        held_called = np.isin(cat, HELD)
        print(' 불린 후보', int(called.sum()), '→ 정답 범주', pd.Series(cat).value_counts().to_dict())
        print('   탐지 클래스', pd.Series(sim.det_key[called]).value_counts().to_dict(),
              '| held-out 후보 중 VLM 맞힘', int(sum(sim.vk[called][held_called] == sim.gt_key[cg[held_called]])), '/', int(held_called.sum()))
        # 같은 held-out 정답에 여러 번 쓴 호출(중복)
        dup = pd.Series(cg[cg >= 0]).value_counts()
        print('   같은 정답에 2번 이상 불린 호출(중복 몫)', int((dup - 1).sum()), '/ 정답이 있는 호출', int((cg >= 0).sum()))
        if g == gates[0]:
            loss.assign(rank_over_k=(loss['rank'] / k).round(2))[['env', 'stem', 'gt_i', 'gt_cls', 'h', 'det', 'conf', 'rank_over_k', 'any_called']].to_csv(
                os.path.join(os.path.dirname(__file__), f'loss_{name}_{g}.csv'), index=False, encoding='utf-8')
    # 분당 호출 수를 늘리면 (첫 게이트)
    g = gates[0]
    order = np.argsort(-sc[g], kind='stable')
    out = []
    for n in (1, 2, 4, 8, 16, 32):
        kk = int(min(round(n / 60 * F), N))
        called = np.zeros(N, bool)
        called[order[:kk]] = True
        out.append(f'{n}/분 {sim.metrics(called)["sys_acc_unk"] / gtk[H].always_ok.mean():.0%}')
    print(f' {g} 게이트 호출 수별 Always-on 대비:', ' · '.join(out))


if __name__ == '__main__':
    for lab, nm, gs in SETS:
        run(lab, nm, gs)
