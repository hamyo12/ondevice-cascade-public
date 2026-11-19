"""프레임 단위 탐지 (개선안 2.1·4절): 입력 8장 만들기 → 추론 → 원본 좌표로 되돌리기 → 입력 사이 박스 합치기.
서버(24_detect_frames.py, torch)와 Pi(Cascade 실행, ONNX Runtime)가 같은 함수를 쓴다.

- 모델 원출력은 (B, 4 + nc, A): 입력 640² 기준 cx·cy·w·h 와 클래스별 점수(시그모이드). YOLO11 의 Ultralytics 원출력과
  ONNX 내보내기 출력이 같은 모양이다(2026-10-26 확인). Ultralytics predict 는 최고 클래스 점수만 주므로 원출력을 직접 푼다.
- 박스마다 클래스 점수 전체를 남긴다(호출 조건의 엔트로피·에너지용).
- 합치기 규칙(제안, 2026-10-26):
  1) 입력마다 클래스 구분 없는 NMS(IoU 0.7, Ultralytics 기본값과 같음). 한 물체에 박스 하나와 점수 벡터 하나를 남긴다.
  2) 원본 좌표에서 입력 사이 NMS: 신뢰도 순으로 IoU ≥ iou 이거나 작은 박스 기준 겹침(IoS) ≥ ios 이면 합친다.
     입력 경계에 잘린 박스(cut)는 맞닿은 이웃 입력의 잘린 박스와도 합친다(수평선 타일 사이 세로 경계).
  3) 합친 무리에서 점수 벡터는 신뢰도가 가장 높은 박스 것을 쓰고, 좌표는 잘린 박스가 있으면 무리의 합집합, 없으면 그 박스 것을 쓴다.
"""
import cv2
import numpy as np

from common import band_tiles, make_near_tile, near_layout

KINDS = ('band', 'near', 'full')


def frame_specs(W, H, hz, T):
    """입력마다 dict(kind, idx, region=(x0, y0, x1, y1) 원본 좌표, ...). 순서: 수평선 타일 → 근거리 → 전체."""
    S = T['size']
    bands = band_tiles(W, H, hz, T)
    specs = [dict(kind='band', idx=i, x0=x0, y0=y0, region=(x0, y0, min(x0 + S, W), min(y0 + S, H))) for i, (x0, y0) in enumerate(bands)]
    nl = near_layout(W, H, bands, T)
    if nl is not None:
        specs.append(dict(kind='near', idx=0, nl=nl, region=(0, nl['y_top'], W, H)))
    if T['full_frame']:
        specs.append(dict(kind='full', idx=0, s=S / max(W, H), region=(0, 0, W, H)))
    return specs


def _letterbox(img, S):
    """letterbox 와 같은 규약으로 S×S 에 넣고 (이미지, r, left, top) 을 돌려준다."""
    h, w = img.shape[:2]
    r = S / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((S, S, 3), 114, np.uint8)
    top, left = (S - nh) // 2, (S - nw) // 2
    out[top:top + nh, left:left + nw] = img if (nh, nw) == (h, w) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def build_inputs(img, specs, S):
    """입력 이미지(S×S, BGR uint8)를 만들고 spec 에 letterbox 정보(lb)와 근거리 조각(parts)을 채운다."""
    H, W = img.shape[:2]
    out = []
    for sp in specs:
        if sp['kind'] == 'band':
            x0, y0, x1, y1 = sp['region']
            im = img[y0:y1, x0:x1]
        elif sp['kind'] == 'near':
            im, sp['parts'] = make_near_tile(img, sp['nl'])
        else:
            im = cv2.resize(img, (round(W * sp['s']), round(H * sp['s'])), interpolation=cv2.INTER_AREA)
        x, r, left, top = _letterbox(im, S)
        sp['lb'] = (r, left, top)
        out.append(x)
    return out


def to_tensor(inputs):
    """BGR uint8 S×S 목록 → (N, 3, S, S) float32 RGB 0–1."""
    return np.ascontiguousarray(np.stack(inputs)[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def nms(boxes, conf, iou):
    """클래스 구분 없는 탐욕 NMS. 남길 인덱스(신뢰도 순)."""
    order = np.argsort(-conf)
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        ix1 = np.maximum(boxes[i, 0], boxes[rest, 0]); iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[rest, 2]); iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) < iou]
    return np.array(keep, int)


def decode(raw, conf_min, iou=0.7, max_det=300):
    """원출력 한 장 (4 + nc, A) → (박스 xyxy 입력 px, 점수 (n, nc)). 최고 클래스 점수 ≥ conf_min 만, NMS 후 max_det 개."""
    sc = raw[4:].T
    conf = sc.max(1)
    m = conf >= conf_min
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros((0, sc.shape[1]), np.float32)
    cx, cy, w, h = raw[:4, m]
    b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    k = nms(b, conf[m], iou)[:max_det]
    return b[k], sc[m][k]


def to_frame(b, sp):
    """입력 px 박스 → 원본 px 박스. 입력 영역 밖으로 나간 부분은 영역에 맞춰 자른다."""
    r, left, top = sp['lb']
    b = (b - [left, top, left, top]) / r                      # 입력 이미지(letterbox 전) 좌표
    if sp['kind'] == 'band':
        b = b + [sp['x0'], sp['y0'], sp['x0'], sp['y0']]
    elif sp['kind'] == 'full':
        b = b / sp['s']
    else:                                                     # 근거리: 박스 중심이 든 조각으로 되돌린다
        nl, out = sp['nl'], np.empty_like(b)
        sy = nl['strip_h'] / (sp['region'][3] - nl['y_top'])
        for i, (x1, y1, x2, y2) in enumerate(b):
            j = int(np.clip(((y1 + y2) / 2) // (nl['strip_h'] + nl['gap']), 0, len(sp['parts']) - 1))
            xa, xb, oy = sp['parts'][j]
            sx = nl['out_w'] / (xb - xa)
            y1, y2 = np.clip([y1 - oy, y2 - oy], 0, nl['strip_h'])
            out[i] = [xa + x1 / sx, nl['y_top'] + y1 / sy, xa + x2 / sx, nl['y_top'] + y2 / sy]
            out[i, [0, 2]] = np.clip(out[i, [0, 2]], xa, xb)
        b = out
    x0, y0, x1, y1 = sp['region']
    return np.stack([np.clip(b[:, 0], x0, x1), np.clip(b[:, 1], y0, y1), np.clip(b[:, 2], x0, x1), np.clip(b[:, 3], y0, y1)], 1)


def cut_sides(b, region, W, H, tol=2.0):
    """박스가 입력 영역의 안쪽 경계(프레임 가장자리가 아닌 쪽)에 닿았는지: (n, 4) bool [왼, 위, 오른, 아래]."""
    x0, y0, x1, y1 = region
    return np.stack([(b[:, 0] <= x0 + tol) & (x0 > 0), (b[:, 1] <= y0 + tol) & (y0 > 0),
                     (b[:, 2] >= x1 - tol) & (x1 < W), (b[:, 3] >= y1 - tol) & (y1 < H)], 1)


def merge(boxes, scores, kinds, cuts, iou=0.5, ios=0.7, touch_px=4.0):
    """입력 사이 합치기. 반환: (박스, 점수, 대표 입력 종류, 합친 박스 수, 잘림 여부)."""
    n = len(boxes)
    if not n:
        return boxes, scores, np.array([], object), np.zeros(0, int), np.zeros(0, bool)
    conf = scores.max(1)
    order = list(np.argsort(-conf))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    used = np.zeros(n, bool)
    ob, os_, ok, on, oc = [], [], [], [], []
    for i in order:
        if used[i]:
            continue
        grp = [i]
        used[i] = True
        cur = boxes[i].copy()
        cut_any = cuts[i].any()
        for j in order:
            if used[j]:
                continue
            ix = min(cur[2], boxes[j, 2]) - max(cur[0], boxes[j, 0])
            iy = min(cur[3], boxes[j, 3]) - max(cur[1], boxes[j, 1])
            inter = max(ix, 0) * max(iy, 0)
            a_cur = (cur[2] - cur[0]) * (cur[3] - cur[1])
            hit = inter / (a_cur + area[j] - inter + 1e-9) >= iou or inter / (min(a_cur, area[j]) + 1e-9) >= ios
            if not hit and (cut_any or cuts[j].any()):          # 잘린 박스끼리 맞닿음: 가로 경계 또는 세로 경계
                hmin, wmin = min(cur[3] - cur[1], boxes[j, 3] - boxes[j, 1]), min(cur[2] - cur[0], boxes[j, 2] - boxes[j, 0])
                hit = (-touch_px <= ix and iy >= 0.5 * hmin) or (-touch_px <= iy and ix >= 0.5 * wmin)
            if hit:
                grp.append(j)
                used[j] = True
                if cut_any or cuts[j].any():
                    cur = np.array([min(cur[0], boxes[j, 0]), min(cur[1], boxes[j, 1]), max(cur[2], boxes[j, 2]), max(cur[3], boxes[j, 3])])
                cut_any = cut_any or cuts[j].any()
        ob.append(cur); os_.append(scores[i]); ok.append(kinds[i]); on.append(len(grp)); oc.append(bool(cut_any))
    return np.array(ob, np.float32), np.array(os_, np.float32), np.array(ok, object), np.array(on), np.array(oc)


def postprocess(raws, specs, W, H, conf_min, M):
    """한 프레임의 원출력 목록 → 합친 박스. M: data.yaml detect 설정(nms_iou, merge_iou, merge_ios, max_det)."""
    bs, ss, ks, cs = [], [], [], []
    for raw, sp in zip(raws, specs):
        b, s = decode(raw, conf_min, M['nms_iou'], M['max_det'])
        if not len(b):
            continue
        fb = to_frame(b, sp)
        ok = (fb[:, 2] - fb[:, 0] >= 1) & (fb[:, 3] - fb[:, 1] >= 1)
        bs.append(fb[ok]); ss.append(s[ok]); ks += [sp['kind']] * int(ok.sum()); cs.append(cut_sides(fb[ok], sp['region'], W, H))
    if not bs:
        nc = raws[0].shape[0] - 4
        return np.zeros((0, 4), np.float32), np.zeros((0, nc), np.float32), np.array([], object), np.zeros(0, int), np.zeros(0, bool)
    return merge(np.concatenate(bs), np.concatenate(ss), np.array(ks, object), np.concatenate(cs), M['merge_iou'], M['merge_ios'])


class TorchRunner:
    """Ultralytics .pt 를 원출력으로 돌린다(서버 GPU)."""

    def __init__(self, weights, device):
        import torch
        from ultralytics import YOLO
        self.torch = torch
        self.dev = torch.device(f'cuda:{device}' if str(device).isdigit() and torch.cuda.is_available() else 'cpu')
        self.m = YOLO(weights).model.float().eval().to(self.dev)
        self.names = self.m.names

    def __call__(self, x):
        with self.torch.no_grad():
            y = self.m(self.torch.from_numpy(x).to(self.dev))
        return (y[0] if isinstance(y, (list, tuple)) else y).float().cpu().numpy()


class OnnxRunner:
    """ONNX Runtime CPU(Pi 와 같은 경로). 입력 배치가 1 로 고정된 모델이면 한 장씩 돌린다."""

    def __init__(self, path, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        self.inp = self.s.get_inputs()[0]
        self.batch1 = self.inp.shape[0] == 1
        self.names = None

    def __call__(self, x):
        if self.batch1:
            return np.concatenate([self.s.run(None, {self.inp.name: x[i:i + 1]})[0] for i in range(len(x))])
        return self.s.run(None, {self.inp.name: x})[0]
