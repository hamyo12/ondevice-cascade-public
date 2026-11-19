# 새 타일 배치(data.yaml)로 실제 동작 입력 비교 그림: 원본+배치 / 탐지기 입력 8장 / 같은 객체의 네 가지 입력
import sys, glob, os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from common import load_horizons, parse_voc, horizon_y, load_yaml, band_tiles, near_layout
env, stem, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
T = load_yaml('data.yaml')['tiles']; S, CTX, MIN, VS = T['size'], 3.0, 64, 448
f = lambda n: ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', n, index=1)
hz = load_horizons(env)[stem]
p = glob.glob(f'{ROOT}/env_data/{env}/*/labels/{stem}.xml')[0]
img = cv2.imread(p.replace('/labels/', '/images/')[:-4] + '.jpg'); H, W = img.shape[:2]; boxes = parse_voc(p)[0]

bands = band_tiles(W, H, hz, T); nl = near_layout(W, H, bands, T)
sf = S / max(W, H); full = cv2.resize(img, (round(W * sf), round(H * sf)), interpolation=cv2.INTER_AREA)
def letterbox(t):
    o = np.full((S, S, 3), 114, np.uint8); y = (S - t.shape[0]) // 2; o[y:y + t.shape[0], :t.shape[1]] = t; return o
near = np.full((nl['out_h'], nl['out_w'], 3), 114, np.uint8)
for j, (sx0, sw) in enumerate(nl['strips']):
    xa, xb = int(round(sx0)), min(int(round(sx0 + sw)), W); oy = j * (nl['strip_h'] + nl['gap'])
    near[oy:oy + nl['strip_h']] = cv2.resize(img[nl['y_top']:H, xa:xb], (nl['out_w'], nl['strip_h']), interpolation=cv2.INTER_AREA)
def vis(b, x0, y0, x1, y1):
    iw = max(0, min(b[3], x1) - max(b[1], x0)); ih = max(0, min(b[4], y1) - max(b[2], y0)); return iw * ih / ((b[3] - b[1]) * (b[4] - b[2]))

ship = max([b for b in boxes if b[0] == '선박'], key=lambda b: b[3] - b[1])
buoy = [b for b in boxes if b[0] == '부표']
flo = min([b for b in boxes if b[0] == '어망부표'], key=lambda b: b[3] - b[1])
objs = [('선박 (수평선)', ship)] + ([('부표·등표 (수평선)', buoy[0])] if buoy else []) + [('어망부표 (근거리)', flo)]

BG, FG, MUT = (250, 250, 248), (30, 30, 30), (110, 110, 110)
CW = 1800; canvas = Image.new('RGB', (CW, 3600), BG); d = ImageDraw.Draw(canvas)
d.text((40, 24), f'실제 동작 입력 비교 (새 배치) — {stem} (4K 3840×2160)', font=f(34), fill=FG)
ov = img.copy(); xs = np.arange(0, W, 8)
cv2.polylines(ov, [np.stack([xs, np.interp(xs, hz[0], hz[1])], 1).astype(np.int32)], False, (80, 220, 80), 5)
cv2.rectangle(ov, (6, nl['y_top']), (W - 6, H - 6), (255, 200, 0), 8)
for x0, y0 in bands: cv2.rectangle(ov, (x0 + 6, y0), (x0 + S - 6, y0 + S), (0, 200, 255), 6)
for n, (_, b) in enumerate(objs):
    cv2.rectangle(ov, (int(b[1]) - 10, int(b[2]) - 10), (int(b[3]) + 10, int(b[4]) + 10), (40, 40, 255), 6)
    cv2.putText(ov, str(n + 1), (int(b[3]) + 18, int(b[2]) + 30), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (40, 40, 255), 6)
top = cv2.resize(ov, (CW - 80, round(H * (CW - 80) / W)), interpolation=cv2.INTER_AREA)
canvas.paste(Image.fromarray(top[:, :, ::-1]), (40, 80)); y = 80 + top.shape[0] + 10
d.text((40, y), f'노랑 = 수평선 타일 640² × 6 (수평선 −160 … +480 px, 원해상도)   하늘 = 근거리 타일 영역 (×{nl["s"]:.2f} 축소)   초록 = 수평선   빨강 = 아래 ② 객체', font=f(22), fill=MUT)
y += 50; d.text((40, y), '① 탐지기 입력: 프레임당 640² × 8회 (수평선 타일 6 + 근거리 타일 1 + 전체 타일 1)', font=f(28), fill=FG); y += 46
tw = (CW - 80 - 7 * 10) // 8
ins = [img[y0:y0 + S, x0:x0 + S] for x0, y0 in bands] + [letterbox(near), letterbox(full)]
caps = [f'수평선 타일 {i + 1}' for i in range(6)] + [f'근거리 타일 ×{nl["s"]:.2f}\n({len(nl["strips"])}조각 쌓음, {nl["out_w"]}×{nl["out_h"]})', f'전체 타일 ×{sf:.3f}\n({full.shape[1]}×{full.shape[0]})']
for i, (t, c) in enumerate(zip(ins, caps)):
    canvas.paste(Image.fromarray(cv2.resize(t, (tw, tw), interpolation=cv2.INTER_AREA)[:, :, ::-1]), (40 + i * (tw + 10), y))
    d.text((40 + i * (tw + 10), y + tw + 6), c, font=f(18), fill=MUT)
y += tw + 80
d.text((40, y), '② 같은 객체, 네 가지 입력 (네 칸 모두 같은 장면 범위: VLM crop 영역, 탐지기 칸은 해당 픽셀을 최근접 확대)', font=f(26), fill=FG); y += 46
P = 300; cols = [('수평선 타일 (원해상도)', 250), ('근거리 타일 (×0.3)', 250 + P + 30), ('전체 타일 (×1/6)', 250 + 2 * (P + 30)), ('VLM crop 448² (196토큰)', 250 + 3 * (P + 30))]
for t, cx in cols: d.text((40 + cx, y), t, font=f(22), fill=FG)
y += 38
def gray(msg):
    a = np.full((P, P, 3), 200, np.uint8); return a, msg
for n, (name, b) in enumerate(objs):
    bw, bh = b[3] - b[1], b[4] - b[2]; s = int(round(max(max(bw, bh) * CTX, MIN)))
    cx_, cy_ = (b[1] + b[3]) / 2, (b[2] + b[4]) / 2
    x0 = int(round(min(max(cx_ - s / 2, 0), W - s))); y0 = int(round(min(max(cy_ - s / 2, 0), H - s))); reg = img[y0:y0 + s, x0:x0 + s]; k = VS / s
    d.text((40, y + 6), f'{n + 1}. {name}', font=f(24), fill=FG)
    d.text((40, y + 44), f'박스 {bw:.0f}×{bh:.0f} px\nd = {b[4] - horizon_y(hz, cx_):+.0f} px\ncrop 한 변 {s} px', font=f(20), fill=MUT)
    tb = [i for i, (bx, by) in enumerate(bands) if vis(b, bx, by, bx + S, by + S) > 0]
    if tb:
        a = cv2.resize(reg, (P, P), interpolation=cv2.INTER_NEAREST)
        if len(tb) > 1:
            xb = bands[tb[1]][0]; cv2.line(a, (int((xb - x0) * P / s), 0), (int((xb - x0) * P / s), P), (0, 200, 255), 3)
            ca = f'타일 {tb[0] + 1}·{tb[1] + 1} 경계에서 잘림'
        else:
            v = vis(b, *bands[tb[0]], bands[tb[0]][0] + S, bands[tb[0]][1] + S); ca = f'{bw:.0f}×{bh:.0f} px' + ('' if v > 0.99 else f' (타일 안 {v:.0%})')
    else:
        a, ca = gray('수평선 타일 밖')
    if vis(b, 0, nl['y_top'], W, H) > 0:
        ns = cv2.resize(img[y0:y0 + s, x0:x0 + s], (max(1, round(s * nl['s'])), max(1, round(s * nl['s']))), interpolation=cv2.INTER_AREA)
        nn = cv2.resize(ns, (P, P), interpolation=cv2.INTER_NEAREST); cn = f'{bw * nl["s"]:.0f}×{bh * nl["s"]:.0f} px'
        v = vis(b, 0, nl['y_top'], W, H); cn += '' if v > 0.99 else f' (타일 영역 안 {v:.0%})'
    else:
        nn, cn = gray('근거리 타일 밖')
    small = full[int(y0 * sf):int((y0 + s) * sf) + 1, int(x0 * sf):int((x0 + s) * sf) + 1]
    fb = cv2.resize(small, (P, P), interpolation=cv2.INTER_NEAREST); cf = f'{bw * sf:.0f}×{bh * sf:.0f} px'
    c = cv2.resize(reg, (VS, VS), interpolation=cv2.INTER_CUBIC if s < VS else cv2.INTER_AREA); c = cv2.resize(c, (P, P), interpolation=cv2.INTER_AREA)
    for im, (t, cx), cp in [(a, cols[0], ca), (nn, cols[1], cn), (fb, cols[2], cf), (c, cols[3], f'{bw * k:.0f}×{bh * k:.0f} px (×{k:.1f})')]:
        if im.mean() == 200: 
            pi = Image.fromarray(im); dp = ImageDraw.Draw(pi); m = cp if cp.endswith('밖') else ''; dp.text(((P - dp.textlength(m, font=f(24))) // 2, P // 2 - 16), m, font=f(24), fill=(90, 90, 90)); canvas.paste(pi, (40 + cx, y))
        else:
            canvas.paste(Image.fromarray(im[:, :, ::-1]), (40 + cx, y))
        d.text((40 + cx, y + P + 4), cp, font=f(19), fill=MUT)
    y += P + 46
canvas.crop((0, 0, CW, y + 10)).save(out_path); print(out_path)
