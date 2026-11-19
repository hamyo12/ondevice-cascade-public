# aa_roi 수평선 검출기의 단계별 시간(이 PC, OpenCV 1스레드). Pi 5 환산은 따로
import sys, time, glob, cv2, numpy as np
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # ondevice_kit 의 상위 폴더
sys.path.insert(0, f'{ROOT}/aa_roi')
from aa_roi.data.horizon_detect import detect_horizon
cv2.setNumThreads(1)
fs = sorted(glob.glob(f'{ROOT}/env_data/daecheon2/*/images/*.jpg'))[:20]
imgs = [cv2.imread(f) for f in fs]
t_dec = []; 
for f in fs[:10]:
    t = time.perf_counter(); cv2.imread(f); t_dec.append(time.perf_counter() - t)
t_rs, t_det = [], []
for im in imgs:
    t = time.perf_counter(); small = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA); t_rs.append(time.perf_counter() - t)
    t = time.perf_counter(); detect_horizon(small, work_width=960); t_det.append(time.perf_counter() - t)
for w in (640, 480):
    tt = []
    for im in imgs:
        small = cv2.resize(im, (w, w * 9 // 16), interpolation=cv2.INTER_AREA)
        t = time.perf_counter(); detect_horizon(small, work_width=w); tt.append(time.perf_counter() - t)
    print(f'검출 work_width {w}: {np.median(tt)*1e3:.1f} ms')
print(f'4K JPEG 디코드 {np.median(t_dec)*1e3:.1f} ms | 4K→960 축소 {np.median(t_rs)*1e3:.1f} ms | 검출(960×540) {np.median(t_det)*1e3:.1f} ms')
import platform; print(platform.processor(), cv2.__version__)
