"""트레이드오프 그림 3장 (2026-11-07, 평가 프로토콜 5절 "트레이드오프 그래프의 축"). 값은 모두 앞선 분석 폴더의 측정값이다(새로 잰 것 없음).

fig1_vlm.png   VLM 형식: (a) 호출 시간 T 대 Pi 답 = 서버 BF16 답, (b) 두 프로세스 메모리 합계 대 범주 정확도(J 포함, 서버 2,881장)
fig2_det.png   탐지기 양자화: Pi 타일 지연 p50 대 타일 mAP50(test)
fig3_gate.png  호출 수 대 ⑦(held-out 정확도 ÷ Always-on), 본 항구 test · 처음 보는 항구 여수7·8, 게이트별 + 예산 상한

사용 (ondevice_kit 에서): python analysis/2026-11-07_트레이드오프그림/make_figs.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK-Regular' in f or 'NotoSansCJK-Bold' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a8a',
                     'axes.labelcolor': '#262626', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.grid': True, 'grid.color': '#e7e6e6', 'grid.linewidth': 0.8, 'savefig.dpi': 200})
INK, MUTED, REF = '#262626', '#52514e', '#9a9a9a'
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'       # 기준 팔레트 1–3번(전체 쌍 검증 통과 순서)
GRAY = '#a6a6a6'


def ref_line(ax, v, axis, text, where):
    (ax.axhline if axis == 'y' else ax.axvline)(v, color=REF, lw=1, ls='--', zorder=1)
    if axis == 'y':
        ax.annotate(text, (where, v), xytext=(0, 3), textcoords='offset points', color=MUTED, fontsize=8.5, ha='left', va='bottom')
    else:
        ax.annotate(text, (v, where), xytext=(3, 0), textcoords='offset points', color=MUTED, fontsize=8.5, ha='left', va='center', rotation=90)


def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    # (a) 3차(11/01) 같은 세션 52장: T · 일치, 5차(11/02) 302장: 빈 점
    pts = [('F16 (기준선 B)', 21.84, 100.0, (93.1, 100.0), C1), ('Q8_0 (확정)', 14.88, 96.2, (87.0, 99.0), C2), ('Q4_K_M (대안)', 15.02, 48.1, (35.0, 61.0), C3)]
    a = ax[0]
    for lab, t, y, (lo, hi), c in pts:
        a.errorbar(t, y, yerr=[[y - lo], [hi - y]], fmt='o', ms=8, color=c, ecolor=c, elinewidth=1.2, capsize=3, zorder=3, mec='white', mew=1.5)
        off = {'Q8_0 (확정)': (-10, 10, 'right'), 'F16 (기준선 B)': (10, 6, 'left'), 'Q4_K_M (대안)': (-10, 0, 'right')}[lab]
        a.annotate(lab, (t, y), xytext=off[:2], textcoords='offset points', fontsize=9, color=INK, va='center', ha=off[2])
    for t, y, lo, hi, c in [(16.70, 95.0, 92.0, 97.0, C2), (16.81, 62.6, 57.0, 67.9, C3)]:
        a.errorbar(t, y, yerr=[[y - lo], [hi - y]], fmt='o', ms=8, mfc='white', color=c, ecolor=c, elinewidth=1.2, capsize=3, zorder=3)
    a.annotate('빈 점: 5차 302장\n(서버와 같은 파일)', (16.81, 62.6), xytext=(10, -14), textcoords='offset points', fontsize=8, color=MUTED, va='top')
    ref_line(a, 95, 'y', '⑩ 일치 ≥ 95%', 26.0)
    ref_line(a, 30, 'x', '⑥ T ≤ 30 s (분당 2회)', 55)
    a.set(xlim=(10, 32), ylim=(30, 104), xlabel='VLM 호출 시간 T p50 (s, Pi 5, 224², 탐지기 동시)', ylabel='Pi 답 = 서버 BF16 답 (%)')
    a.set_title('(a) 속도 대 Pi–서버 답 일치 (3차 52장, 95% CI)', fontsize=10, loc='left', color=INK)
    # (b) 메모리 합계(서버 캐시 끔) 대 범주 정확도(J 포함, 서버 2,881장)
    b = ax[1]
    pts = [('F16 (= BF16 답)', 4968, 61.9, C1), ('Q8_0', 3734, 61.4, C2), ('Q4_K_M', 2988, 58.5, C3)]
    for lab, m, y, c in pts:
        b.plot(m, y, 'o', ms=9, color=c, mec='white', mew=1.5, zorder=3)
        b.annotate(f'{lab}\n{m:,} MB · {y:.1f}%', (m, y), xytext=(0, -12), textcoords='offset points', fontsize=8.5, color=INK, ha='center', va='top')
    ref_line(b, 61.9 - 3, 'y', '③ BF16 − 3%p', 2600)
    ref_line(b, 6144, 'x', '⑤ 메모리 ≤ 6,144 MB', 60.3)
    b.set(xlim=(2500, 6500), ylim=(56.5, 63.5), xlabel='두 프로세스 메모리 합계 최대 (MB, Pi 5, 서버 캐시 끔)', ylabel='범주 정확도 (%, 판단 불가는 오답)')
    b.set_title('(b) 메모리 대 정확도 (서버 2,881장)', fontsize=10, loc='left', color=INK)
    fig.text(0.01, 0.005, 'F16·Q8_0 메모리는 4차(11/01), Q4_K_M은 5차(11/02, 300회) 값. F16 정확도는 Pi F16 답이 서버 BF16과 52/52 같아 BF16 값으로 표시.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, 'fig1_vlm.png'))


def fig2():
    fig, a = plt.subplots(figsize=(6.2, 4.2))
    pts = [('FP32 (기준선)', 186, 52.8, '4K 0.63 FPS', C1), ('INT8 xhead (채택)', 113, 52.1, '4K 0.98 FPS', C2), ('INT8 xdec', 75, 47.0, '4K 1.23 FPS', C3)]
    for lab, t, y, fps, c in pts:
        a.plot(t, y, 'o', ms=9, color=c, mec='white', mew=1.5, zorder=3)
        a.annotate(f'{lab}\n{t} ms · {y:.1f} · {fps}', (t, y), xytext=(0, 12), textcoords='offset points', fontsize=8.5, color=INK, ha='center', va='bottom')
    ref_line(a, 186 / 1.5, 'x', '① FP32의 1.5배 (124 ms)', 47.8)
    ref_line(a, 52.8 - 1, 'y', '② mAP50 −1%p', 158)
    a.set(xlim=(60, 210), ylim=(44.5, 55.5), xlabel='탐지기 타일 지연 p50 (ms, Pi 5, 640², 스레드 4)', ylabel='타일 mAP50 (%, test 86,839타일)')
    a.set_title('탐지기 양자화: 지연 대 정확도', fontsize=10, loc='left', color=INK)
    a.invert_xaxis()
    fig.text(0.01, 0.005, '4K FPS는 10/31 1차, 저장 수평선, VLM 유휴. 수평선 검출 포함 xhead는 0.87 FPS(11/01). 오른쪽일수록 빠름.', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, 'fig2_det.png'))


def fig3():
    import importlib.util
    import numpy as np
    sp = importlib.util.spec_from_file_location('a7', os.path.join(KIT, 'analysis', '2026-11-07_7미달분석', 'analyze_7.py'))
    A7 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(A7)
    sets = [('본 항구 (test)', 'ship3o_mix_yolo11n_test', 'class'), ('처음 보는 항구 (여수항7·8)', 'ship3o_mix_yolo11n_other', 'entropy')]
    per_min = np.unique(np.r_[np.geomspace(0.4, 128, 41), [1, 2, 4, 8, 16, 32, 64]])
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    lines = [('class', C1), ('entropy', C2), ('alt', C3), ('random', GRAY)]
    for a, (title, name, best) in zip(ax, sets):
        meta, c, gt, sim, sc = A7.load(name)
        N, F = len(c), meta['frames']
        H = sim.held
        al = sim.metrics(np.ones(N, bool))['sys_acc_unk']
        n_ok = al * H.sum()
        ks = np.unique(np.minimum(np.round(per_min / 60 * F).astype(int), N))
        rng = np.random.default_rng(100)
        rorders = [rng.permutation(N) for _ in range(10)]
        for g, col in lines:
            ys = []
            for k in ks:
                if g == 'random':
                    v = []
                    for o in rorders:
                        called = np.zeros(N, bool); called[o[:k]] = True
                        v.append(sim.metrics(called)['sys_acc_unk'])
                    ys.append(np.mean(v))
                else:
                    called = np.zeros(N, bool); called[np.argsort(-sc[g], kind='stable')[:k]] = True
                    ys.append(sim.metrics(called)['sys_acc_unk'])
            lab = {'alt': 'alt (시스템 기본값)', 'random': '무작위'}.get(g, g)
            a.plot(ks * 60 / F, 100 * np.array(ys) / al, color=col, lw=2.6 if g == best else 1.6, ls='--' if g == 'random' else '-', label=lab, zorder=3)
            if g in (best, 'alt'):
                k2 = int(round(2 / 60 * F))
                called = np.zeros(N, bool); called[np.argsort(-sc[g], kind='stable')[:k2]] = True
                v2 = 100 * sim.metrics(called)['sys_acc_unk'] / al
                a.plot(2, v2, 'o', ms=7, color=col, mec='white', mew=1.5, zorder=4)
                a.annotate(f'{v2:.0f}%', (2, v2), xytext=(-8, 7 if g == best else -7), textcoords='offset points', fontsize=9, color=INK, ha='right', va='center')
        a.plot(ks * 60 / F, 100 * np.minimum(ks / n_ok, 1), color=INK, lw=1, ls=':', label='예산 상한 (호출 1회 = 정답 1개)', zorder=2)
        ref_line(a, 80, 'y', '⑦ 80%', 0.42)
        ref_line(a, 2, 'x', '분당 2회', 90)
        a.set_xscale('log')
        a.set(xlim=(0.4, 130), ylim=(0, 105), xlabel='분당 VLM 호출 수 (1 fps 환산, 로그)')
        a.set_title(f'{title}\nAlways-on held-out 정확도 {al:.3f} (= 100%)', fontsize=10, loc='left', color=INK)
        a.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64, 120])
        a.set_xticklabels(['0.5', '1', '2', '4', '8', '16', '32', '64', '120'])
    ax[0].set_ylabel('⑦ held-out 정확도 ÷ Always-on (%)')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, '서버 재생(E3, BF16 저장 답). 굵은 선: 그 항구에서 가장 좋은 게이트. 약 120회/분 = Always-on(후보 전부). 프레임 단위 채점이라 같은 물체도 프레임마다 따로 센다.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(os.path.join(OUT, 'fig3_gate.png'))


if __name__ == '__main__':
    fig1(); fig2(); fig3()
    print('saved', [f for f in sorted(os.listdir(OUT)) if f.endswith('.png')])
