"""YOLO 탐지기 학습 (개선안 2.1, E1). configs/train.yaml 의 models 를 차례로 학습한다.

사용: python scripts/20_train_yolo.py --data datasets/ship2/dataset.yaml [--project outputs/train] [--models yolo11n.pt] [--device 2]
이어서: python scripts/20_train_yolo.py --resume outputs/train/ship2_yolo11n/weights/last.pt [--device 1]
기록: {project}/{name}/env_record.json 에 라이브러리 버전·GPU·설정을 남긴다(개선안 6.6 측정 규약).
"""
import argparse
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KIT, load_yaml, unpin_workers  # noqa: E402


def main():
    cfg = load_yaml('train.yaml')
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', help='새로 학습할 때 필요')
    ap.add_argument('--resume', default='', help='끊긴 학습의 weights/last.pt. 이어서 학습한다(device·workers 만 바꿀 수 있다)')
    ap.add_argument('--project', default=os.path.join(KIT, 'outputs', 'train'))
    ap.add_argument('--models', default=','.join(cfg['models']))
    ap.add_argument('--epochs', type=int, default=cfg['epochs'])
    ap.add_argument('--device', default=str(cfg['device']), help='GPU 번호(train.yaml 의 device 대신). 다른 작업이 쓰는 GPU 는 피한다')
    a = ap.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO

    unpin_workers()
    if a.resume:
        YOLO(a.resume).train(resume=True, device=a.device, workers=cfg['workers'])
        print('학습 완료:', os.path.dirname(os.path.dirname(os.path.abspath(a.resume))))
        return
    if not a.data:
        ap.error('--data 또는 --resume 이 필요하다')
    keys = ['imgsz', 'patience', 'batch', 'workers', 'seed', 'deterministic', 'device', 'optimizer', 'cos_lr',
            'scale', 'mosaic', 'close_mosaic', 'fliplr', 'flipud']
    args = {k: cfg[k] for k in keys if k in cfg}
    args['device'] = a.device
    data_mode = os.path.basename(os.path.dirname(os.path.abspath(a.data)))
    for m in a.models.split(','):
        name = f'{data_mode}_{os.path.splitext(m)[0]}'
        model = YOLO(m)
        model.train(data=a.data, epochs=a.epochs, project=a.project, name=name, exist_ok=False, **args)
        rec = dict(model=m, data=os.path.abspath(a.data), args=args, epochs=a.epochs, ultralytics=ultralytics.__version__,
                   torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(int(a.device.split(',')[0])) if torch.cuda.is_available() and a.device[:1].isdigit() else None,
                   python=platform.python_version(), host=platform.node())
        out_dir = os.path.join(a.project, name)
        os.makedirs(out_dir, exist_ok=True)
        json.dump(rec, open(os.path.join(out_dir, 'env_record.json'), 'w'), indent=2, ensure_ascii=False)
        print('학습 완료:', out_dir)


if __name__ == '__main__':
    main()
