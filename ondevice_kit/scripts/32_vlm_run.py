"""crop 마다 llama-server 에 1차 질의(범주)를, 조건이 맞으면 2차 질의(상황)를 보내고 출력을 저장한다 (개선안 2.2·2.5, E2·E2b).

- 질의문·선택지·요청 설정은 configs/vlm.yaml 에서 읽는다.
- --text T0 | T1 | T2: T0 은 질문과 선택지만, T1 은 크기·위치 맥락 문장을 앞에 붙인다. T2(2026-10-28)는 vlm.yaml variants.T2 의
  문구 수정판(맥락이 물체를 전제하지 않음, 어망부표·항로표지·기타 선택지 문구 수정, h 모르면 크기 문장 생략).
- --shuffle SEED: 선택지 순서를 crop 마다 섞는다(pin_last 는 마지막 고정). 글자 → key 대응을 함께 저장한다.
- 출력은 문법 제약(grammar)으로 한 글자(1차), 두 글자(2차)만 나오게 한다.
- --layout image_first | text_first (2026-10-27): text_first 는 고정 문장(질문·선택지)을 이미지 앞에, 맥락(T1 의 h·k)을 이미지 뒤에 둔다.
  llama-server 의 프롬프트 캐시(cache_prompt)는 공통 앞부분만 다시 쓰므로, 이미지가 앞이면 매번 전부 다시 계산한다. 캐시 재사용과
  정확도 차이는 E2 에서 확인한다(확인 필요). 선택지를 섞는 조건(--shuffle)에서는 앞부분이 매번 달라 캐시 이득이 없다.
- --img-size N (2026-10-27): crop 을 N×N 으로 줄여 보낸다(224 → 이미지 토큰 49, 448² 의 1/4). 작은 crop 조건(data.yaml crops.small).
- 결과를 jsonl 에 한 줄씩 덧붙인다. 이미 있는 crop_id 는 건너뛰므로 중단 후 다시 실행하면 이어서 한다.

출력 한 줄: crop_id, text, layout, img_size, shuffle, letters(글자→key), answer, key, situation, timings, usage, model, elapsed_s
사용: python scripts/32_vlm_run.py --crops vlm_eval/crops.csv --out vlm_eval/out_bf16_T1.jsonl --text T1 [--model-tag bf16] [--limit N] [--dry-run]
        [--layout text_first] [--img-size 224] [--url http://127.0.0.1:18080/v1/chat/completions]
"""
import argparse
import base64
import json
import os
import string
import sys
import time

import cv2

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_yaml  # noqa: E402

V = load_yaml('vlm.yaml')
URL = [V['server']['url']]


def build_primary(row, text_level, rng):
    P = V['primary']
    var = V.get('variants', {}).get(text_level, {})  # T2(2026-10-28): vlm.yaml variants 의 문구 수정판. key 는 그대로, 문구만 바꾼다
    over = var.get('options', {})
    opts = [dict(o, text=over.get(o['key'], o['text'])) for o in P['options']]
    if rng is not None:
        pinned = [o for o in opts if o['key'] in P['pin_last']]
        rest = [o for o in opts if o['key'] not in P['pin_last']]
        opts = [rest[i] for i in rng.permutation(len(rest))] + pinned
    letters = {string.ascii_uppercase[i]: o['key'] for i, o in enumerate(opts)}
    context = ''
    if text_level != 'T0':
        h = 'unknown' if pd.isna(row.h_px) else f'{row.h_px:.0f}'
        context = var.get('context', P['context'])
        if 'size_sentence' in var and h != 'unknown':  # T2: h 를 모르는 crop(배경)에는 크기 문장을 붙이지 않는다
            context = context + ' ' + var['size_sentence']
        context = context.format(h=h, k=f'{row.k:g}')
    fixed = '\n'.join([var.get('question', P['question'])] + [f'{L}. {o["text"]}' for L, o in zip(letters, opts)])
    grammar = f'root ::= [A-{string.ascii_uppercase[len(opts) - 1]}]'
    return fixed, context, letters, grammar


def ask(img_b64, text, grammar, dry, context='', layout='image_first'):
    """image_first: [이미지, 맥락+질문+선택지] (이전과 같은 한 덩어리). text_first: [질문+선택지, 이미지, 맥락] (고정 앞부분을 캐시에 남긴다)."""
    img = dict(type='image_url', image_url=dict(url=f'data:image/jpeg;base64,{img_b64}'))
    if layout == 'text_first':
        content = [dict(type='text', text=text), img] + ([dict(type='text', text=context)] if context else [])
    else:
        content = [img, dict(type='text', text='\n'.join([context, text]) if context else text)]
    body = dict(messages=[dict(role='user', content=content)], grammar=grammar, **V['request'])
    if dry:
        return dict(dry_run=True, content=[x.get('text', '<image>') for x in content], grammar=grammar, body_bytes=len(json.dumps(body))), 0.0
    t0 = time.time()
    r = requests.post(URL[0], json=body, timeout=V['server']['timeout_s'])
    r.raise_for_status()
    return r.json(), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crops', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--text', choices=['T0', 'T1'] + sorted(V.get('variants', {})), default='T1',
                    help='T2·T3… 는 vlm.yaml variants 의 문구 수정판(2026-10-28). 적지 않은 항목은 T1 과 같다')
    ap.add_argument('--shuffle', type=int, default=-1, help='0 이상이면 그 시드로 선택지를 섞는다')
    ap.add_argument('--model-tag', default='')
    ap.add_argument('--no-situation', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--url', default='', help='vlm.yaml 의 server.url 대신(예: 모의 서버 http://127.0.0.1:18080/v1/chat/completions)')
    ap.add_argument('--layout', choices=['image_first', 'text_first'], default='image_first', help='메시지 안 이미지·글 순서(프롬프트 캐시)')
    ap.add_argument('--img-size', type=int, default=0, help='crop 을 이 크기로 줄여 보낸다(예: 224). 0 이면 저장된 crop 그대로')
    a = ap.parse_args()
    if a.url:
        URL[0] = a.url

    crops = pd.read_csv(a.crops)
    if a.limit:
        crops = crops.head(a.limit)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            done = {json.loads(l)['crop_id'] for l in f if l.strip()}
    crop_dir = os.path.join(os.path.dirname(os.path.abspath(a.crops)), 'crops')
    rng_base = None if a.shuffle < 0 else a.shuffle
    S = V['situation']
    with open(a.out, 'a', encoding='utf-8') as fo:
        for row in crops.itertuples():
            if row.crop_id in done:
                continue
            rng = None if rng_base is None else np.random.default_rng([rng_base, int(row.crop_id[1:]), ord(row.crop_id[0])])
            text, context, letters, grammar = build_primary(row, a.text, rng)
            raw = open(os.path.join(crop_dir, row.crop_id + '.jpg'), 'rb').read()
            if a.img_size:
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                im = cv2.resize(im, (a.img_size, a.img_size), interpolation=cv2.INTER_AREA if a.img_size < im.shape[0] else cv2.INTER_CUBIC)
                raw = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            img_b64 = base64.b64encode(raw).decode()
            resp, dt = ask(img_b64, text, grammar, a.dry_run, context, a.layout)
            ans = '' if a.dry_run else resp['choices'][0]['message']['content'].strip()[:1]
            rec = dict(crop_id=row.crop_id, text=a.text, layout=a.layout, img_size=a.img_size or None, shuffle=a.shuffle, model=a.model_tag,
                       letters=letters, answer=ans, key=letters.get(ans), elapsed_s=round(dt, 3), timings=resp.get('timings'), usage=resp.get('usage'))
            if a.dry_run:
                rec['dry'] = resp
            if (not a.no_situation and rec['key'] == 'vessel' and not pd.isna(row.h_px) and row.h_px >= S['min_box_h']):
                r2, dt2 = ask(img_b64, S['text'], S['grammar'], a.dry_run)
                rec['situation'] = dict(answer=r2['choices'][0]['message']['content'].strip()[:2], elapsed_s=round(dt2, 3),
                                        timings=r2.get('timings'), usage=r2.get('usage'))
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fo.flush()
    print('완료:', a.out)


if __name__ == '__main__':
    main()
