"""탐지기 mAP 평가 (Ultralytics val). 클래스별 P·R·AP50·AP50-95 를 json 으로 남긴다.

- --split 은 dataset.yaml 의 키(test, other 등). 11_build_yolo_tiles.py 가 만든 dataset.yaml 을 그대로 쓴다.
- 크기 구간별 recall·오검출 수는 22_eval_sizes.py 로 따로 본다.

출력: {project}/{name}/ (PR 곡선·혼동행렬), {project}/{name}/metrics.json
사용: python scripts/23_eval_map.py --weights outputs/train/ship2_yolo11n/weights/best.pt --data datasets/ship2/dataset.yaml --split test --device 1
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, unpin_workers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--device', default='0')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--project', default=os.path.join(KIT, 'outputs', 'eval'))
    ap.add_argument('--name', default='', help='기본: {학습 이름}_{데이터셋 폴더}_{split}')
    a = ap.parse_args()

    from ultralytics import YOLO

    unpin_workers()
    run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.weights))))
    name = a.name or f'{run}_{os.path.basename(os.path.dirname(os.path.abspath(a.data)))}_{a.split}'
    r = YOLO(a.weights).val(data=a.data, split=a.split, device=a.device, batch=a.batch, workers=a.workers, imgsz=640,
                            project=a.project, name=name, exist_ok=True, plots=True)
    names = r.names
    per = {names[c]: dict(P=round(float(r.box.p[i]), 4), R=round(float(r.box.r[i]), 4), AP50=round(float(r.box.ap50[i]), 4),
                          AP50_95=round(float(r.box.ap[i]), 4)) for i, c in enumerate(r.box.ap_class_index)}
    rec = dict(weights=os.path.abspath(a.weights), data=os.path.abspath(a.data), split=a.split,
               mAP50=round(float(r.box.map50), 4), mAP50_95=round(float(r.box.map), 4), per_class=per,
               speed_ms=r.speed)
    out = os.path.join(a.project, name, 'metrics.json')
    json.dump(rec, open(out, 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(rec, ensure_ascii=False))
    print('저장:', out)


if __name__ == '__main__':
    main()
