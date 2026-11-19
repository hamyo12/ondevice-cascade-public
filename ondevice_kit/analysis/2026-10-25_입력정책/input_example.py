# 4K 프레임 하나로 실제 동작 입력 비교 그림을 만든다: 원본+밴드 / 탐지기 입력 7장 / 같은 객체의 세 가지 입력
import sys, glob, os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, horizon_y
env, stem, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
S, NB, CTX, MIN, VS = 640, 6, 3.0, 64, 448
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
f = lambda n: ImageFont.truetype(FONT, n, index=1)          # index 1 = KR
hz = load_horizons(env)[stem]
p = glob.glob(f'{ROOT}/env_data/{env}/*/labels/{stem}.xml')[0]
img = cv2.imread(p.replace('/labels/', '/images/')[:-4] + '.jpg'); H, W = img.shape[:2]
boxes = parse_voc(p)[0]

# 탐지기 입력: 밴드 타일(11_build_yolo_tiles.py 와 같은 규칙) + 전체 축소 타일
tiles = []
for i in range(NB):
    xc = (i + 0.5) * W / NB; x0 = int(round(min(max(xc - S / 2, 0), W - S)))
    y0 = int(round(min(max(horizon_y(hz, xc) - S / 2, 0), H - S))); tiles.append((x0, y0))
sf = S / max(W, H); full = cv2.resize(img, (round(W * sf), round(H * sf)), interpolation=cv2.INTER_AREA)
lb = np.full((S, S, 3), 114, np.uint8); pad = (S - full.shape[0]) // 2; lb[pad:pad + full.shape[0]] = full

def in_band(b):
    # 박스와 겹치는 밴드 타일 번호들
    return [i for i, (x0, y0) in enumerate(tiles) if b[1] < x0 + S and b[3] > x0 and b[2] < y0 + S and b[4] > y0]

# 비교할 객체: 수평선 선박(가장 큰 것), 부표, 밴드 밖 어망부표(가장 작은 것)
ship = max([b for b in boxes if b[0] == '선박'], key=lambda b: b[3] - b[1])
buoy = [b for b in boxes if b[0] == '부표']
flo = min([b for b in boxes if b[0] == '어망부표' and not in_band(b)] or [b for b in boxes if b[0] == '어망부표'], key=lambda b: b[3] - b[1])
objs = [('선박 (수평선)', ship)] + ([('부표·등표 (수평선)', buoy[0])] if buoy else []) + [('어망부표 (밴드 밖)', flo)]

BG, FG, MUT = (250, 250, 248), (30, 30, 30), (110, 110, 110)
CW = 1800; canvas = Image.new('RGB', (CW, 3400), BG); d = ImageDraw.Draw(canvas)
d.text((40, 24), f'실제 동작 입력 비교 — {stem} (4K 3840×2160)', font=f(34), fill=FG)

# 1) 원본 + 수평선 + 밴드 타일 영역
ds = (CW - 80) / W; ov = img.copy()
xs = np.arange(0, W, 8); ys = np.interp(xs, hz[0], hz[1])
cv2.polylines(ov, [np.stack([xs, ys], 1).astype(np.int32)], False, (80, 220, 80), 5)
for i, (x0, y0) in enumerate(tiles):
    cv2.rectangle(ov, (x0 + 6, y0), (x0 + S - 6, y0 + S), (0, 200, 255), 6)
for n, (_, b) in enumerate(objs):
    cv2.rectangle(ov, (int(b[1]) - 10, int(b[2]) - 10), (int(b[3]) + 10, int(b[4]) + 10), (40, 40, 255), 6)
    cv2.putText(ov, str(n + 1), (int(b[3]) + 18, int(b[2]) + 30), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (40, 40, 255), 6)
top = cv2.resize(ov, (CW - 80, round(H * ds)), interpolation=cv2.INTER_AREA)
canvas.paste(Image.fromarray(top[:, :, ::-1]), (40, 80)); y = 80 + top.shape[0] + 10
d.text((40, y), '노랑 = 탐지기 밴드 타일 640² × 6 (수평선 ±320 px, 원해상도)   초록 = 자동 검출 수평선   빨강 = 아래 ②에서 비교하는 객체(번호)', font=f(22), fill=MUT)

# 2) 탐지기 입력 7장 (같은 축척으로 표시)
y += 50; d.text((40, y), '① 탐지기 입력: 프레임당 640×640 × 7회 (ONNX 입력 고정)', font=f(28), fill=FG); y += 46
tw = (CW - 80 - 6 * 10) // 7
for i in range(7):
    t = img[tiles[i][1]:tiles[i][1] + S, tiles[i][0]:tiles[i][0] + S] if i < 6 else lb
    canvas.paste(Image.fromarray(cv2.resize(t, (tw, tw), interpolation=cv2.INTER_AREA)[:, :, ::-1]), (40 + i * (tw + 10), y))
    d.text((40 + i * (tw + 10), y + tw + 6), f'밴드 {i + 1}' if i < 6 else f'전체 축소 ({full.shape[1]}×{full.shape[0]}, 1/6)\n+ 레터박스 회색 44%', font=f(20), fill=MUT)
y += tw + 80

# 3) 같은 객체가 세 입력에서 어떻게 보이나 (같은 화면 범위 = VLM crop 범위)
d.text((40, y), '② 같은 객체, 세 가지 입력 (세 칸 모두 같은 장면 범위: VLM crop 영역)', font=f(28), fill=FG); y += 50
P = 330; cols = [('탐지기 · 밴드 타일 (원해상도)', 300), ('탐지기 · 전체 축소 타일 (1/6)', 300 + P + 40), ('VLM 입력 · crop 448² (196토큰)', 300 + 2 * (P + 40))]
for t, cx in cols: d.text((40 + cx, y), t, font=f(22), fill=FG)
y += 40
for n, (name, b) in enumerate(objs):
    bw, bh = b[3] - b[1], b[4] - b[2]
    side = max(max(bw, bh) * CTX, MIN); cx_, cy_ = (b[1] + b[3]) / 2, (b[2] + b[4]) / 2
    s = int(round(side)); x0 = int(round(min(max(cx_ - s / 2, 0), W - s))); y0 = int(round(min(max(cy_ - s / 2, 0), H - s)))
    reg = img[y0:y0 + s, x0:x0 + s]; k = VS / s
    d.text((40, y + 10), f'{n + 1}. {name}', font=f(26), fill=FG)
    d.text((40, y + 50), f'박스 {bw:.0f}×{bh:.0f} px\nd = {b[4] - horizon_y(hz, cx_):+.0f} px\ncrop 한 변 {s} px\nk = {k:.1f}배', font=f(21), fill=MUT)
    # (a) 밴드 타일: 원본 픽셀 그대로(최근접 확대로 표시)
    ti = in_band(b)
    if ti:
        a = cv2.resize(reg, (P, P), interpolation=cv2.INTER_NEAREST)
        if len(ti) > 1:   # 타일 경계에 걸리면 경계선을 그리고 조각 폭을 적는다
            xb = tiles[ti[1]][0]; px = int(round((xb - x0) * P / s)); cv2.line(a, (px, 0), (px, P), (0, 200, 255), 3)
            cap = f'타일 {ti[0] + 1}·{ti[1] + 1} 경계에서 잘림 ({xb - b[1]:.0f} + {b[3] - xb:.0f} px)'
        else:
            cap = f'객체 {bw:.0f}×{bh:.0f} px (타일 {ti[0] + 1}, 640² 안)'
    else:
        a = np.full((P, P, 3), 200, np.uint8); cv2.putText(a, 'outside band', (60, P // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (90, 90, 90), 2); cap = '밴드 밖 → 여기서는 안 보임'
    # (b) 전체 축소 타일: 1/6 픽셀(최근접 확대로 표시)
    small = full[int(y0 * sf):int((y0 + s) * sf) + 1, int(x0 * sf):int((x0 + s) * sf) + 1]
    bb = cv2.resize(small, (P, P), interpolation=cv2.INTER_NEAREST)
    # (c) VLM crop: 12_make_vlm_crops.py 와 같은 보간
    c = cv2.resize(reg, (VS, VS), interpolation=cv2.INTER_CUBIC if s < VS else cv2.INTER_AREA); c = cv2.resize(c, (P, P), interpolation=cv2.INTER_AREA)
    for im, (t, cx), cp in [(a, cols[0], cap), (bb, cols[1], f'객체 {bw * sf:.0f}×{bh * sf:.0f} px'), (c, cols[2], f'객체 {bw * k:.0f}×{bh * k:.0f} px (448² 안)')]:
        canvas.paste(Image.fromarray(im[:, :, ::-1]), (40 + cx, y)); d.text((40 + cx, y + P + 4), cp, font=f(20), fill=MUT)
    y += P + 50
canvas = canvas.crop((0, 0, CW, y + 10)); canvas.save(out_path, quality=92); print(out_path, canvas.size)
