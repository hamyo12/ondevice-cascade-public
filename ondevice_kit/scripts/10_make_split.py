"""장면 단위 학습·검증·테스트 분할과 다른 항구 평가 목록을 만든다 (개선안 2.3).

- 대상: 각 항구의 BOX 프레임 전부(anomaly·other·normal 폴더). SEG·hori 는 박스 라벨이 없어 쓰지 않는다.
- 항구 구성(configs/data.yaml): split_envs 는 항구마다 따로 장면 단위로 나누고(항구마다 같은 seed 로 새로 시작하므로
  항구를 더해도 기존 항구의 분할은 그대로다), train_only_envs 는 전부 train, other_envs 는 전부 평가 전용(split = other)이다.
  drop_shared_clips {A: B} 는 A 에서 B 와 clip_id 가 같은 프레임을 뺀다(같은 영상을 두 항구 폴더가 나눠 가진 경우).
- 클립 = 날짜_클립번호(env_data index 의 clip_id). AI-Hub train/val 폴더는 같은 클립을 나눠 가지므로 쓰지 않는다(함정 #23).
- 장면 = 같은 날 클립 번호 차이가 split.scene_gap 이하로 이어지는 클립 묶음. 이웃 클립은 연속 영상이라 클립 단위로 나누면
  test 클립의 77%가 train 과 같은 장면이 된다(2026-10-26). 같은 이미지 짝(dup_with)도 같은 장면으로 합친다(함정 #26).
- 장면을 프레임 수 기준 비율로 나눈다. split.stratify_class 가 있는 장면은 그 클래스 박스 수 기준으로 먼저 나누고
  (val·test 에도 들어가게), 나머지 장면은 날짜별로 나눈다. 큰 장면부터 목표에 가장 모자란 split 에 넣는다.

출력: splits/frames.csv (env, stem, clip_id, group, scene, split, image, label), splits/summary.txt
사용: python scripts/10_make_split.py [--env-data PATH] [--out splits]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, load_index, load_yaml, parse_voc  # noqa: E402

NAMES = ('train', 'val', 'test')


def make_scenes(tr, gap):
    """clip_id → 장면 이름(장면의 첫 클립). 같은 날 번호 차이가 gap 이하인 이웃 클립과 같은 group 의 클립을 합친다."""
    par = {}

    def find(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    cl = tr.drop_duplicates('clip_id')[['clip_id', 'group']].copy()
    cl['date'] = cl.clip_id.str.split('_').str[0]
    cl['num'] = cl.clip_id.str.split('_').str[1].astype(int)
    cl = cl.sort_values(['date', 'num'])
    prev = None
    for r in cl.itertuples():
        find(r.clip_id)
        if prev is not None and prev.date == r.date and r.num - prev.num <= gap:
            par[find(r.clip_id)] = find(prev.clip_id)
        prev = r
    for _, g in cl.groupby('group'):
        for c in g.clip_id.iloc[1:]:
            par[find(c)] = find(g.clip_id.iloc[0])
    first = {}
    for c in cl.clip_id:
        first.setdefault(find(c), c)
    return {c: first[find(c)] for c in cl.clip_id}


def assign_scenes(sc, ratios, rng):
    """sc: 장면별 date, n(프레임 수), k(stratify_class 박스 수). → {장면: split}
    k > 0 인 장면은 k 기준으로 전체에서, 나머지는 날짜별로 n 기준으로 채운다. 큰 장면부터 목표 대비 가장 모자란 split 에 넣는다."""
    out = {}

    def fill(sub, w, target, have):
        order = sub.index[rng.permutation(len(sub))]
        for i in sorted(order, key=lambda i: -w[i]):           # 같은 크기는 무작위 순서
            k = int(np.argmax([t - h for t, h in zip(target, have)]))
            out[i] = NAMES[k]
            have[k] += w[i]

    st = sc[sc.k > 0]
    fill(st, st.k, [r * st.k.sum() for r in ratios], [0.0, 0.0, 0.0])
    for _, sub in sc.groupby('date'):
        have = [float(sub.n[[out.get(i) == nm for i in sub.index]].sum()) for nm in NAMES]
        rest = sub[sub.k == 0]
        fill(rest, rest.n, [r * sub.n.sum() for r in ratios], have)
    return out


def main():
    cfg = load_yaml('data.yaml')
    ap = argparse.ArgumentParser()
    ap.add_argument('--env-data', default=cfg['env_data'])
    ap.add_argument('--out', default=os.path.join(KIT, 'splits'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    split_envs, only_envs, other_envs = cfg['split_envs'], cfg.get('train_only_envs') or [], cfg['other_envs']
    full = load_index(a.env_data)
    idx = full[full.env.isin(split_envs + only_envs + other_envs) & (full.source == 'aihub_BOX')].copy()
    for e1, e2 in (cfg.get('drop_shared_clips') or {}).items():
        drop = (idx.env == e1) & idx.clip_id.isin(set(full[full.env == e2].clip_id))
        print(f'{e1} 에서 {e2} 와 clip_id 가 같은 프레임 {int(drop.sum())}장을 뺀다')
        idx = idx[~drop]

    # 같은 이미지 짝은 클립을 묶는다: 짝의 클립들을 하나의 그룹으로
    grp = {}
    for r in idx[idx.dup_with != ''].itertuples():
        for other in r.dup_with.split(';'):
            e2, s2 = other.split('/', 1)
            c2 = idx[(idx.env == e2) & (idx.stem == s2)].clip_id
            if len(c2):
                a1, a2 = (r.env, r.clip_id), (e2, c2.iloc[0])
                g = grp.get(a1) or grp.get(a2) or a1
                grp[a1] = grp[a2] = g
    idx['group'] = [grp.get((e, c), (e, c)) for e, c in zip(idx.env, idx.clip_id)]
    idx['group'] = idx.group.map(lambda t: f'{t[0]}/{t[1]}')

    S = cfg['split']
    sk = S.get('stratify_class')
    idx['k'] = [sum(b[0] == sk for b in parse_voc(os.path.join(a.env_data, p))[0]) if sk else 0 for p in idx.label]
    parts = []
    for env in split_envs + only_envs + other_envs:
        tr = idx[idx.env == env].copy()
        tr['scene'] = tr.clip_id.map(make_scenes(tr, S['scene_gap']))
        tr['date'] = tr.clip_id.str.split('_').str[0]
        if env in split_envs:
            sc = tr.groupby('scene').agg(date=('date', 'first'), n=('stem', 'size'), k=('k', 'sum'))
            tr['split'] = tr.scene.map(assign_scenes(sc, S['ratios'], np.random.default_rng(S['seed'])))
        else:
            tr['split'] = 'train' if env in only_envs else 'other'
        tr['scene'] = env + '/' + tr.scene
        parts.append(tr)
    out = pd.concat(parts)
    out[['env', 'stem', 'clip_id', 'group', 'scene', 'split', 'category', 'image', 'label', 'n_ship', 'n_nonship']].to_csv(
        os.path.join(a.out, 'frames.csv'), index=False, encoding='utf-8')

    lines = [f'split\tenv\tframes\tclips\tscenes\tship_boxes\t{sk or "-"}_boxes\t{sk or "-"}_scenes']
    order = {n: i for i, n in enumerate(NAMES + ('other',))}
    for (s, e), g in sorted(out.groupby(['split', 'env']), key=lambda t: (order[t[0][0]], t[0][1])):
        lines.append(f'{s}\t{e}\t{len(g)}\t{g.clip_id.nunique()}\t{g.scene.nunique()}\t{pd.to_numeric(g.n_ship).sum()}\t{g.k.sum()}\t{g[g.k > 0].scene.nunique()}')
    for s, g in sorted(out.groupby('split'), key=lambda t: order[t[0]]):
        lines.append(f'{s}\t(합계)\t{len(g)}\t{g.clip_id.nunique()}\t{g.scene.nunique()}\t{pd.to_numeric(g.n_ship).sum()}\t{g.k.sum()}\t{g[g.k > 0].scene.nunique()}')
    leak = set(out[out.split == 'train'].group) & set(out[out.split.isin(['val', 'test', 'other'])].group)
    lines.append(f'같은 이미지 짝 누수(train ∩ val/test/other 그룹): {len(leak)}')
    adj = []
    for env in split_envs:
        cl = out[out.env == env].drop_duplicates('clip_id')
        trn = {(d, int(c.split('_')[1])) for d, c, s in zip(cl.date, cl.clip_id, cl.split) if s == 'train'}
        adj += [any((d, int(c.split('_')[1]) + o) in trn for o in range(-S['scene_gap'], S['scene_gap'] + 1))
                for d, c, s in zip(cl.date, cl.clip_id, cl.split) if s != 'train']
    lines.append(f'이웃 클립 누수(split_envs 의 val/test 클립 중 같은 날 번호 차이 ≤{S["scene_gap"]} 인 train 클립이 있는 것): {sum(adj)}/{len(adj)}')
    txt = '\n'.join(lines)
    open(os.path.join(a.out, 'summary.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
