"""Pi 5 기준선 원본(logs_pi/rasp_1031/)에서 표를 뽑는다. 2026-10-31.
사용: python analysis/2026-10-31_Pi_baseline/analyze.py [원본 폴더]  (ondevice_kit/ 에서)
읽는 것: baseline_1031_1721/(2차 전체), baseline_1031_1405/(1차 HF Q4_K_M), baseline_int8_1031_1447/, run_state_*.txt, smoke_vlm.jsonl,
         pi_inputs/vlm_eval/ref_bf16_T3_{448,224}.jsonl(서버 BF16 답), vlm_eval/out_{q8_0,q4_k_m}_T3_224.jsonl(서버 양자화 답)."""
import json, os, sys, glob, re
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else 'logs_pi/rasp_1031'
B2, B1, BI = f'{R}/baseline_1031_1721', f'{R}/baseline_1031_1405', f'{R}/baseline_int8_1031_1447'

def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()] if os.path.exists(p) else []
def jf(p):
    return json.load(open(p)) if os.path.exists(p) else {}
def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float('nan')

PHASES = [('f16', 'F16 단독', 448), ('f16_det', 'F16+탐지기', 448), ('q8_0_det', 'Q8_0+탐지기', 448), ('q4_k_m_det', 'Q4_K_M+탐지기', 448),
          ('f16_det_224', 'F16+탐지기', 224), ('q8_0_det_224', 'Q8_0+탐지기', 224), ('q4_k_m_det_224', 'Q4_K_M+탐지기', 224)]
IMG_TOK = {448: 196, 224: 49}

print('## A. 호출 시간 분해 (2차, 워밍업 2회 제외; 서버 timings 기준)')
print('| 단계 | crop | n | T p50 / p95 s | prompt_ms p50 | prompt tok/s | 토큰(이미지+글) | decode ms/tok | T−prompt−decode p50 s |')
print('|---|---|---|---|---|---|---|---|---|')
for tag, name, img in PHASES:
    rs = jl(f'{B2}/vlm_{tag}.jsonl')[2:]
    if not rs:
        print(f'| {name} | {img}² | 0 | 없음 | | | | | |'); continue
    T = np.array([r['elapsed_s'] for r in rs]); pm = np.array([r['timings']['prompt_ms'] for r in rs]); pn = np.array([r['timings']['prompt_n'] for r in rs])
    dm = np.array([r['timings']['predicted_ms'] / max(r['timings']['predicted_n'], 1) for r in rs])
    other = T - pm / 1000 - np.array([r['timings']['predicted_ms'] for r in rs]) / 1000
    print(f"| {name} | {img}² | {len(rs)} | {pct(T,50):.1f} / {pct(T,95):.1f} | {pct(pm,50)/1000:.1f} s | {float(np.median(pn/(pm/1000))):.1f} | {int(np.median(pn))} = {IMG_TOK[img]} + {int(np.median(pn))-IMG_TOK[img]} | {pct(dm,50):.0f} | {pct(other,50):.2f} |")

print('\n## B. VLM 도는 동안 배경 탐지기(스레드 2, 프레임 반복) 지연 vs 단독(스레드 4)')
d0 = jf(f'{B2}/det_frame_t4.json'); d1 = jf(f'{B1}/det_frame_t4.json')
print(f"단독 FP32 프레임 8장: 2차 p50 {d0['total_ms']['p50']:.0f} ms ({d0['fps']} FPS), 1차 {d1['total_ms']['p50']:.0f} ms ({d1['fps']} FPS)")
print('| VLM 단계 | 배경 탐지기 프레임 p50 / p95 ms | FPS | 처리 프레임 수 | 단독(2차) 대비 |')
print('|---|---|---|---|---|')
for tag, name, img in PHASES:
    d = jf(f'{B2}/det_bg_{tag}.json')
    if d: print(f"| {name} {img}² | {d['total_ms']['p50']:.0f} / {d['total_ms']['p95']:.0f} | {d['fps']} | {d['frames']} | ×{d['total_ms']['p50']/d0['total_ms']['p50']:.2f} |")

print('\n## C. 메모리·스왑 (mem_*.jsonl 0.1 s 표본)')
print('| 단계 | 표본 수(시간) | llama-server RSS 최대 | 우리 프로세스 VmSwap 최대 | MemAvailable 최소 | 시스템 스왑 사용 시작→최대 | 주요 폴트 |')
print('|---|---|---|---|---|---|---|')
for tag, name, img in PHASES:
    rs = jl(f'{B2}/mem_{tag}.jsonl')
    if not rs: continue
    rss = max(max(p['VmRSS'] for p in r['procs'].values()) if r['procs'] else 0 for r in rs)
    vsw = max(max(p.get('VmSwap', 0) for p in r['procs'].values()) if r['procs'] else 0 for r in rs)
    avail = min(r['mem_mb']['MemAvailable'] for r in rs)
    sw = [r['mem_mb']['SwapTotal'] - r['mem_mb']['SwapFree'] for r in rs]
    pf = max(r.get('pgmajfault', 0) for r in rs)
    print(f"| {name} {img}² | {len(rs)} ({rs[-1]['t']/60:.0f}분) | {rss:.0f} MB | {vsw:.0f} MB | {avail:.0f} MB | {sw[0]:.0f} → {max(sw):.0f} MB | {pf} |")

print('\n## D. 서버 로그: 모델 적재 시간, 첫 호출')
for tag, name, img in PHASES:
    p = f'{B2}/server_{tag}.log'
    if not os.path.exists(p): continue
    txt = open(p, encoding='utf-8', errors='replace').read()
    def ts(pat):  # 로그 시각 형식 M.SS.mmm.uuu
        m = re.search(r'^(\d+)\.(\d+)\.(\d+)\.\d+ .*' + pat, txt, re.M)
        return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000 if m else None
    t0, t1, t2 = ts(r'load_model: loading model'), ts(r'llama_server: listening'), ts(r'launch_slot_: id  0 \| task 0 ')
    nt = re.search(r'n_threads = (\d+)', txt)
    fmt = lambda a, b: ('%.1f s' % (b - a)) if a is not None and b is not None else '?'
    print(f"- {name} {img}²: 적재(모델+mmproj → 대기) {fmt(t0, t1)}, 첫 요청까지 {fmt(t0, t2)}, n_threads {nt.group(1) if nt else '?'}")

print('\n## E. crop별 답 (키), 서버 BF16 답과 비교')
ref448 = {r['crop_id']: r['key'] for r in jl('pi_inputs/vlm_eval/ref_bf16_T3_448.jsonl')}
ref224 = {r['crop_id']: r['key'] for r in jl('pi_inputs/vlm_eval/ref_bf16_T3_224.jsonl')}
srv = {}
for f in ('q8_0', 'q4_k_m'):
    srv[f] = {r['crop_id']: r['key'] for r in jl(f'vlm_eval/out_{f}_T3_224.jsonl')}
hf448 = {r['crop_id']: r['key'] for r in jl(f'{B1}/vlm_q4_k_m_det.jsonl')}; hf224 = {r['crop_id']: r['key'] for r in jl(f'{B1}/vlm_q4_k_m_det_224.jsonl')}
cols448 = [('f16', 'F16'), ('f16_det', 'F16+det'), ('q8_0_det', 'Q8_0'), ('q4_k_m_det', 'Q4_K_M(Pi빌드)')]
cols224 = [('f16_det_224', 'F16'), ('q8_0_det_224', 'Q8_0'), ('q4_k_m_det_224', 'Q4_K_M(Pi빌드)')]
ans = {tag: {r['crop_id']: r['key'] for r in jl(f'{B2}/vlm_{tag}.jsonl')} for tag, _, _ in PHASES}
crops = [r['crop_id'] for r in jl(f'{B2}/vlm_f16.jsonl')]
def mark(a, ref):
    return f"{a}" + ('' if a == ref else ' ✗')
print('\n### 448² (서버 BF16 448² 답 기준; ✗ = 다름)')
print('| crop | BF16(서버) | ' + ' | '.join(n for _, n in cols448) + ' | Q4_K_M(HF, 1차) |'); print('|---|---|' + '---|' * (len(cols448) + 1))
for c in crops:
    print(f"| {c} | {ref448.get(c)} | " + ' | '.join(mark(ans[t].get(c), ref448.get(c)) for t, _ in cols448) + f" | {mark(hf448.get(c), ref448.get(c))} |")
print('\n### 224² (서버 BF16 224² 답 기준; 서버 Q8_0·Q4_K_M 224² 답도 함께)')
print('| crop | BF16(서버) | ' + ' | '.join(n for _, n in cols224) + ' | Q4_K_M(HF, 1차) | Q8_0(서버 CUDA) | Q4_K_M(서버 CUDA) |'); print('|---|---|' + '---|' * (len(cols224) + 3))
for c in crops:
    print(f"| {c} | {ref224.get(c)} | " + ' | '.join(mark(ans[t].get(c), ref224.get(c)) for t, _ in cols224)
          + f" | {mark(hf224.get(c), ref224.get(c))} | {mark(srv['q8_0'].get(c), ref224.get(c))} | {mark(srv['q4_k_m'].get(c), ref224.get(c))} |")
def agree(d, ref):
    ks = [c for c in crops if c in d and c in ref]; return f"{sum(d[c] == ref[c] for c in ks)}/{len(ks)}"
print('\n일치 요약 448²: ' + ', '.join(f"{n} {agree(ans[t], ref448)}" for t, n in cols448) + f", Q4_K_M(HF) {agree(hf448, ref448)}")
print('일치 요약 224²: ' + ', '.join(f"{n} {agree(ans[t], ref224)}" for t, n in cols224) + f", Q4_K_M(HF) {agree(hf224, ref224)}, 서버 Q8_0 {agree(srv['q8_0'], ref224)}, 서버 Q4_K_M {agree(srv['q4_k_m'], ref224)}")
# Pi 빌드 vs HF 빌드 vs 서버 CUDA Q4_K_M 끼리
pi4 = ans['q4_k_m_det_224']
print(f"Q4_K_M 끼리(224²): Pi빌드 vs HF {sum(pi4.get(c)==hf224.get(c) for c in crops)}/20, Pi빌드 vs 서버CUDA {sum(pi4.get(c)==srv['q4_k_m'].get(c) for c in crops)}/20, HF vs 서버CUDA {sum(hf224.get(c)==srv['q4_k_m'].get(c) for c in crops)}/20")

print('\n## F. 연기 시험 0.58 s 건')
for r in jl(f'{R}/smoke_vlm.jsonl'):
    t = r['timings']; print(f"- {r['crop_id']}: {r['key']} elapsed {r['elapsed_s']} s, prompt_n {t['prompt_n']}, cache_n {t['cache_n']}, prompt_ms {t['prompt_ms']:.0f}")
print(f"  1차 43(HF Q4_K_M 448², 전부 계산)의 g00124 답: {hf448.get('g00124')}, b00208: {hf448.get('b00208')}")

print('\n## G. 상태 기록')
for p in sorted(glob.glob(f'{R}/run_state_*.txt')):
    t = open(p, encoding='utf-8').read()
    def g(k):
        m = re.search(k + r'[=:]\s*([^\n]+)', t)
        return m.group(1).strip() if m else '?'
    sw = re.search(r'Swap:\s+\d+\s+(\d+)', t)
    swap_used = sw.group(1) if sw else '?'
    freq = g(r'frequency\(0\)')
    name = os.path.basename(p)
    print(f"- {name}: governor {g('governor')}, throttled {g('throttled')}, {freq} Hz, temp {g('temp')}, 스왑 사용 {swap_used} MB, load {g('load')[:16]}")
