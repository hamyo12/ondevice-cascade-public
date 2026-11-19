"""학습한 YOLO 를 ONNX FP32 로 내보내고 ONNX Runtime 사후 정적 양자화로 INT8 을 만든다 (개선안 3.1).

- FP32: Ultralytics export(format=onnx, opset=train.yaml export.opset, imgsz 640, 정적 입력).
- INT8: onnxruntime.quantization.quantize_static, QDQ, 채널별 가중치. 보정 데이터는 학습 타일 calib_tiles 장(개선안 3.1):
  타일 종류를 실행 비율(수평선 6 : 근거리 1 : 전체 1)로, 각 종류 안에서 소형 객체(타일 안 높이 ≤ 32 px) 포함·그 밖의 객체·빈 타일을 같은 수로 뽑는다.
- --exclude-head: 검출 헤드 전체(이름에 /model.23/ 이 든 노드, YOLO11 기준)를 양자화에서 뺀다(헤드 conv 포함, 84개).
- --exclude-decode (2026-10-29): 헤드의 디코드 부분만 뺀다(/model.23/ 중 cv2.·cv3. 가지의 conv 가 아닌 노드: DFL·Split·Sub/Add·Sigmoid·Concat).
  2026-10-29 ship3o 11n 을 전부 양자화하니 클래스 점수가 전부 0 이 됐다: 마지막 Concat 이 박스 좌표(0–640)와 클래스 확률(0–1)을 한 텐서로
  합쳐 같은 스케일(약 2.5/단계)로 양자화돼 확률이 0 으로 뭉개진다. 디코드만 float 로 두면 헤드 conv 는 INT8 로 남는다.
- --tag: 출력 이름 best_int8{tag}.onnx (변형을 나란히 만들 때).
- 양자화 뒤 보정 타일 1장으로 FP32·INT8 의 최대 클래스 점수를 찍어 망가졌는지 바로 본다.

사용: python scripts/21_export_onnx.py --weights outputs/train/ship2_mix_yolo11n/weights/best.pt --dataset datasets/ship2_mix [--exclude-head | --exclude-decode] [--tag _xdec]
출력: weights 와 같은 폴더에 best.onnx(FP32), best_int8{tag}.onnx
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import letterbox, load_yaml  # noqa: E402


def calib_files(ds, n, small_px=32, seed=0):
    """보정 타일: 종류(수평선 6 : 근거리 1 : 전체 1) × 내용(소형 객체 포함 / 그 밖의 객체 / 빈 타일)으로 층화해 n 장."""
    m = pd.read_csv(os.path.join(ds, 'manifest.csv'))
    m = m[m.split == 'train']
    rng = np.random.default_rng(seed)
    pick = []
    for kind, w in (('band', 6), ('near', 1), ('full', 1)):
        g = m[m.kind == kind]
        hmin = []
        for t, oh in zip(g.tile, g.out_h):
            p = os.path.join(ds, 'labels', 'train', t + '.txt')
            hs = [float(l.split()[4]) * oh for l in open(p) if l.strip()]
            hmin.append(min(hs) if hs else np.inf)
        g = g.assign(content=np.where(np.isinf(hmin), 'empty', np.where(np.array(hmin) <= small_px, 'small', 'other')))
        k = n - 2 * int(round(n / 8)) if kind == 'band' else int(round(n / 8))
        for c, (_, gc) in enumerate(g.groupby('content')):
            q = k // 3 + (1 if c < k % 3 else 0)
            pick += [os.path.join(ds, 'images', 'train', t + '.jpg') for t in gc.tile.values[rng.permutation(len(gc))[:q]]]
    return pick


def main():
    cfg = load_yaml('train.yaml')
    E = cfg['export']
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--dataset', required=True, help='11_build_yolo_tiles.py 출력 폴더(manifest.csv, images·labels/train)')
    ap.add_argument('--exclude-head', action='store_true', help='헤드 전체(/model.23/)를 양자화에서 뺀다')
    ap.add_argument('--exclude-decode', action='store_true', help='헤드의 디코드 부분(/model.23/ 중 cv2.·cv3. 가지가 아닌 노드)만 뺀다')
    ap.add_argument('--tag', default='', help='출력 이름 best_int8{tag}.onnx')
    a = ap.parse_args()

    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics import YOLO
    import onnx

    fp32 = YOLO(a.weights).export(format='onnx', opset=E['opset'], imgsz=cfg['imgsz'], dynamic=False, simplify=True)
    base = os.path.splitext(fp32)[0]
    pre = base + '_pre.onnx'
    quant_pre_process(fp32, pre)

    files = calib_files(a.dataset, E['calib_tiles'])
    inp = onnx.load(pre).graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(files)

        def get_next(self):
            f = next(self.it, None)
            if f is None:
                return None
            x = letterbox(cv2.imread(f), cfg['imgsz'])[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            return {inp: x}

    exclude = []
    nodes = onnx.load(pre).graph.node
    if a.exclude_head:
        exclude = [n.name for n in nodes if '/model.23/' in n.name]
    elif a.exclude_decode:
        exclude = [n.name for n in nodes if '/model.23/' in n.name and not ('/cv2.' in n.name or '/cv3.' in n.name)]
    if exclude:
        print('양자화에서 뺀 노드:', len(exclude), exclude[:4], '...')
    out = base + f'_int8{a.tag}.onnx'
    quantize_static(pre, out, Reader(), quant_format=QuantFormat.QDQ if E['quant_format'] == 'QDQ' else QuantFormat.QOperator,
                    per_channel=E['per_channel'], weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    nodes_to_exclude=exclude)
    print('FP32:', fp32, '\nINT8:', out, f'(보정 {len(files)}장, 뺀 노드 {len(exclude)})')
    # 망가짐 확인: 객체가 있는 보정 타일(FP32 최대 클래스 점수 ≥ 0.3 인 첫 타일, 최대 30장 탐색) 1장으로 FP32·INT8 의 최대 클래스 점수를 비교한다.
    #   INT8 이 0 에 가까우면 클래스 점수가 뭉개진 것(2026-10-29: 전부 양자화 → 0.000, 디코드 제외 → FP32 와 비슷).
    import onnxruntime as ort
    sess = {tag: ort.InferenceSession(path, providers=['CPUExecutionProvider']) for tag, path in (('FP32', fp32), ('INT8', out))}
    run1 = lambda tag, x: sess[tag].run(None, {sess[tag].get_inputs()[0].name: x})[0]  # noqa: E731
    rd = Reader()
    for _ in range(30):
        d = rd.get_next()
        if d is None:
            break
        x = d[inp]
        y32 = run1('FP32', x)
        if float(y32[0, 4:].max()) >= 0.3:
            y8 = run1('INT8', x)
            print(f'  객체 타일 점검: FP32 최대 클래스 점수 {float(y32[0, 4:].max()):.3f} (점수 > 0.25 인 위치 {int((y32[0, 4:].max(0) > 0.25).sum())}) / '
                  f'INT8 {float(y8[0, 4:].max()):.3f} ({int((y8[0, 4:].max(0) > 0.25).sum())}), 박스 좌표 범위 {float(y8[0, :4].min()):.1f}–{float(y8[0, :4].max()):.1f}')
            break
    else:
        print('  객체 타일 점검: 30장 안에 FP32 점수 ≥ 0.3 인 타일이 없어 건너뜀')


if __name__ == '__main__':
    main()
