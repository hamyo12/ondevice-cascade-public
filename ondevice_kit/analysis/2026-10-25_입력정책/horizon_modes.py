# 작업 해상도·추적(직전 수평선 주변 띠만 탐색) 모드별 시간과, 저장된 960 결과(학습 타일에 쓴 수평선)와의 차이(4K px)
import sys, time, glob, os, cv2, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/aa_roi'); sys.path.insert(0, f'{ROOT}/ondevice_kit/scripts')
from aa_roi.data.horizon_detect import detect_horizon
from common import load_horizons
cv2.setNumThreads(1)
for env in ['jeongja1', 'daecheon2']:
    hz = load_horizons(env)
    fs = [f for f in sorted(glob.glob(f'{ROOT}/env_data/{env}/*/images/*.jpg')) if os.path.basename(f)[:-4] in hz][::200][:60]
    res = {k: ([], []) for k in ['960', '640', '480', 'track960']}
    for f in fs:
        im = cv2.imread(f); H, W = im.shape[:2]; ref = hz[os.path.basename(f)[:-4]]
        xq = np.linspace(0.1 * W, 0.9 * W, 9); yref = np.interp(xq, ref[0], ref[1])
        for k in ['960', '640', '480']:
            w = int(k); small = cv2.resize(im, (w, w * H // W), interpolation=cv2.INTER_AREA)
            t = time.perf_counter(); xs, ys, info = detect_horizon(small, work_width=w); dt = time.perf_counter() - t
            s = W / w; res[k][0].append(dt); res[k][1].append(np.median(np.abs(np.interp(xq, xs * s, ys * s) - yref)))
        # 추적: 960 축소 영상에서 직전 수평선(여기서는 저장값) ±10% 높이 띠만 잘라 검출
        small = cv2.resize(im, (960, 960 * H // W), interpolation=cv2.INTER_AREA); s = W / 960
        yc = np.interp(480, ref[0] / s, ref[1] / s); hh = int(0.1 * small.shape[0]) + int(abs(ref[1][-1] - ref[1][0]) / s / 2)
        y0 = int(max(0, yc - hh)); crop = small[y0:int(min(small.shape[0], yc + hh))]
        t = time.perf_counter(); xs, ys, info = detect_horizon(crop, work_width=960); dt = time.perf_counter() - t
        res['track960'][0].append(dt); res['track960'][1].append(np.median(np.abs(np.interp(xq, xs * s, (ys + y0) * s) - yref)))
    print(env, ' | '.join(f'{k}: {np.median(v[0])*1e3:5.1f} ms, 960 결과와 차이 중앙값 {np.median(v[1]):5.1f} px(4K), p90 {np.percentile(v[1],90):6.1f}' for k, v in res.items()))
