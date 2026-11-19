"""실행용 수평선 (파이프라인 ①, 2026-11-01). Pi 에서 매 프레임 영상으로 수평선을 찾고, 못 믿을 때는 직전 값 → IMU → 세로 가운데로 대체한다.

- 검출은 aa_roi/aa_roi/data/horizon_detect.py 의 detect_horizon 과 같은 계산이다(질감 계단 → RANSAC 직선 → 열별 정밀화 3회 → 중앙값 평활).
  열마다 돌던 파이썬 고리를 numpy 로 바꿨고 결과는 같다(tests/test_horizon_rt.py 가 aa_roi 원본과 비교한다). aa_roi·torch 없이 numpy·cv2 만 쓴다.
- 작업 폭 기본 640(입력정책 문서 7.2 추천). 4K 면 전체 타일(640×360)과 같은 축소 영상이라 `small=` 으로 넘기면 축소를 한 번만 한다.
  data/horizons 저장값은 960 폭이라 640 폭과 몇 px 다르다(정자항 중앙값 2 px, 대천항 상위 10% 48 px).
- 대체 규칙(입력정책 문서 7.2, 설계현황 2절 ①): 검출 inlier ≥ gate 이고 직전 채택값과 위치·기울기 차가 작으면 채택(지수 평활)
  → 아니면 직전 채택값을 hold_frames 프레임까지 유지 → 그래도 없으면 IMU 수평선(있을 때) → 세로 가운데(hz=None).
  처음 프레임은 비교할 직전 값이 없으므로 inlier 만 본다.

반환 형식은 common.load_horizons 와 같은 (xs, ys, inlier) 이고 common.horizon_y·band_tiles 가 그대로 쓴다.
"""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def fit_line_ransac(xs, ys, thr=3.0, iters=400, seed=0):
    """y = a x + b RANSAC 적합 (aa_roi.geometry.fit_line_ransac 와 같다). 반환 (a, b, inlier_mask)."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    n = len(xs)
    if n < 2 or np.ptp(xs) < 1e-9:
        raise ValueError('직선 적합 불가')
    if n == 2:
        a, b = np.polyfit(xs, ys, 1)
        return float(a), float(b), np.ones(n, bool)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, 2))
    idx = idx[idx[:, 0] != idx[:, 1]]
    x1, y1, x2, y2 = xs[idx[:, 0]], ys[idx[:, 0]], xs[idx[:, 1]], ys[idx[:, 1]]
    dx, dy = x2 - x1, y2 - y1
    norm = np.hypot(dx, dy)
    ok = norm > 1e-9
    x1, y1, dx, dy, norm = x1[ok], y1[ok], dx[ok], dy[ok], norm[ok]
    d = np.abs(dy[:, None] * (xs[None, :] - x1[:, None]) - dx[:, None] * (ys[None, :] - y1[:, None])) / norm[:, None]
    inl = d < thr
    mask = inl[int(np.argmax(inl.sum(1)))]
    if mask.sum() < 2:
        mask = np.ones(n, bool)
    a, b = np.polyfit(xs[mask], ys[mask], 1)
    for _ in range(2):
        res = ys - (a * xs + b)
        m2 = np.abs(res) < thr
        if m2.sum() < 2:
            break
        mask = m2
        a, b = np.polyfit(xs[mask], ys[mask], 1)
    return float(a), float(b), mask


def _texture_step(gray, win, std_ksize=9, sky_penalty=1.0):
    g = gray.astype(np.float32)
    mu = cv2.boxFilter(g, -1, (std_ksize, std_ksize), normalize=True)
    mu2 = cv2.boxFilter(g * g, -1, (std_ksize, std_ksize), normalize=True)
    std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    cs = np.vstack([np.zeros((1, std.shape[1]), np.float32), np.cumsum(std, axis=0)])
    h = std.shape[0]
    ys = np.arange(h)
    lo = np.clip(ys - win, 0, h)
    hi = np.clip(ys + win + 1, 0, h)
    above = (cs[ys] - cs[lo]) / np.maximum(ys - lo, 1)[:, None]
    below = (cs[hi] - cs[ys + 1]) / np.maximum(hi - ys - 1, 1)[:, None]
    d = below - above - sky_penalty * above
    d[: win + 1] = -np.inf
    d[h - win - 1:] = -np.inf
    return d


def _refine(gy, base, rh, k, clamp):
    """직선(또는 앞 곡선) 근방 ±rh 에서 열마다 |Sobel_y|² 가중 중심. aa_roi refine() 의 numpy 판."""
    h, w = gy.shape
    lo = np.maximum(0, base - rh).astype(int)
    hi = np.minimum(h, base + rh + 1).astype(int)
    L = 2 * rh + 2
    rows = lo[:, None] + np.arange(L)[None, :]
    valid = rows < hi[:, None]
    seg = gy[np.clip(rows, 0, h - 1), np.arange(w)[:, None]].astype(np.float64)
    wgt = np.where(valid, seg ** 2, 0.0)
    tot = wgt.sum(1)
    ok = (hi - lo >= 3) & (tot > 1e-9)
    cen = (np.arange(L)[None, :] * wgt).sum(1) / np.where(tot > 1e-9, tot, 1.0)
    out = np.where(ok, lo + cen, base)
    res = out - base
    mad = float(np.median(np.abs(res - np.median(res)))) or 1.0
    thr = 4.0 * mad if clamp else 8.0 * mad
    bad = np.abs(res - np.median(res)) > thr
    if clamp:
        bad |= np.abs(res) > rh * 0.75
    out[bad] = base[bad] + np.median(res)
    pad = k // 2
    return np.median(sliding_window_view(np.pad(out, pad, mode='edge'), k), axis=1)


def detect(img, work_width=640, small=None, ransac_thr=3.0, win_frac=0.02, sky_penalty=1.0, refine_halfwin_frac=0.02, smooth_cols=51):
    """원본 BGR 프레임 → (xs, ys 원본 좌표, dict(inlier, tilt_deg)). small: 이미 work_width 폭으로 줄인 영상(있으면 다시 줄이지 않는다)."""
    H, W = img.shape[:2]
    if small is None or small.shape[1] != work_width:
        small = cv2.resize(img, (work_width, max(1, int(round(H * work_width / W)))), interpolation=cv2.INTER_AREA)
    s = small.shape[1] / W
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    h, w = gray.shape[:2]
    win = max(4, int(round(h * win_frac)))
    d = _texture_step(gray, win, sky_penalty=sky_penalty)
    ys = np.argmax(d, axis=0).astype(np.float64) + win / 2.0
    step = d[ys.astype(int), np.arange(w)]
    xs = np.arange(w, dtype=np.float64)
    keep = step >= np.percentile(step, 30)
    a, b, inliers = fit_line_ransac(xs[keep], ys[keep], thr=ransac_thr)
    inlier = float(np.mean(inliers)) if len(inliers) else 0.0
    rh = max(3, int(round(h * refine_halfwin_frac)))
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(gray, (5, 5), 0), cv2.CV_32F, 0, 1, ksize=3))
    k = max(3, smooth_cols | 1)
    sm = _refine(gy, a * xs + b, rh, k, True)
    sm = _refine(gy, sm, rh, k, False)
    sm = _refine(gy, sm, rh, k, False)
    return xs / s, sm / s, dict(inlier=inlier, tilt_deg=float(np.degrees(np.arctan(a))))


def line_of(hz, W):
    """(xs, ys, _) → (가운데 높이, 기울기 deg). 대체 규칙의 비교용."""
    xs, ys, _ = hz
    yl, yr = np.interp([0, W - 1], xs, ys)
    return float(np.interp(W / 2, xs, ys)), float(np.degrees(np.arctan2(yr - yl, W - 1)))


class HorizonKeeper:
    """검출값 채택 · 직전 값 유지 · IMU · 세로 가운데 대체 (설정은 configs/e4.yaml horizon).
    update() 반환: (hz 또는 None, 출처 'detect' | 'hold' | 'imu' | 'center', 진단 dict)."""

    def __init__(self, C):
        self.C = C
        self.prev = None          # 마지막 채택값 (xs, ys, inlier)
        self.prev_line = None
        self.age = 0              # 마지막 채택 뒤 지난 프레임 수

    def update(self, det, W, H, imu=None):
        C = self.C
        info = {}
        if det is not None:
            xs, ys, dg = det
            yc, tilt = line_of((xs, ys, None), W)
            info = dict(inlier=round(dg['inlier'], 3), yc=round(yc, 1), tilt=round(tilt, 2))
            ok = dg['inlier'] >= C['gate'] and 0 <= yc < H
            if ok and self.prev_line is not None and self.age <= C['hold_frames']:
                dy, dt = abs(yc - self.prev_line[0]), abs(tilt - self.prev_line[1])
                info.update(dy=round(dy, 1), dtilt=round(dt, 2))
                ok = dy <= C['max_jump_frac'] * H and dt <= C['max_tilt_jump_deg']
            if ok:
                a = C['smooth']
                if self.prev is not None and self.age <= C['hold_frames'] and a > 0 and len(self.prev[0]) == len(xs):
                    ys = a * self.prev[1] + (1 - a) * ys
                self.prev, self.age = (xs, ys, dg['inlier']), 0
                self.prev_line = line_of(self.prev, W)
                return self.prev, 'detect', info
        self.age += 1
        if self.prev is not None and self.age <= C['hold_frames']:
            return self.prev, 'hold', info
        if imu is not None:
            return imu, 'imu', info
        return None, 'center', info
