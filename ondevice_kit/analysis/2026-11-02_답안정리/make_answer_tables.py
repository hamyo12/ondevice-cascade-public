"""crop · 프레임 단위 VLM 답 정리 (2026-11-02). 저장된 답만 쓰고 VLM 을 다시 부르지 않는다.

1) 답 표(csv): crop 한 줄에 원본 프레임 · crop 위치 · 정답 · BF16/Q8_0/Q4_K_M 답 · 위험 등급(35_risk_score.py 와 같은 규칙)
   - answers_vlm_eval.csv            : 정답 crop 2,881장(E2). pi302 열 = Pi 5차 302장에 든 순서(없으면 빈칸)
   - answers_e3_<세트>.csv.gz         : E3 탐지기 후보 crop(본 항구 test 20,693장, 여수항7·8 11,201장)
2) 그림: gallery_<범주>.jpg(정답 범주마다 BF16 맞음 6장 · 틀림 6장), gallery_quant_changed.jpg(양자화로 답이 바뀐 것)
3) E4(Pi 4차, MODS 13 시퀀스) 호출 34회: e4_calls.csv, e4_calls_sheet.jpg(호출한 crop), e4_frames/<n>.jpg(원본 프레임에 박스)

사용(ondevice_kit 에서): python analysis/2026-11-02_답안정리/make_answer_tables.py
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(KIT, 'scripts'))
import cv2  # noqa: E402
from common import crop_square, load_yaml  # noqa: E402

FMTS = ['bf16', 'q8_0', 'q4_k_m']
ALARM = ('critical', 'obstacle', 'near', 'caution', 'hold')
GT_MAP = load_yaml('vlm.yaml')['gt_map']
KO = {'vessel': '선박', 'net_float': '어망부표', 'nav_mark': '항로표지', 'lighthouse': '등대', 'debris': '기타부유물',
      'person': '사람', 'animal': '동물', 'none_water': '없음(물)', 'none_land': '없음(육지)', 'cannot_tell': '모름(J)',
      'none': '배경', 'other_obj': '기타 물체', 'other': '기타 물체', 'background': '배경'}
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
E4_RUN = os.path.join(KIT, 'logs_pi/rasp_1101d/logs/mem_1101_2054/e4/cas_q8_0_t2')
MODS = os.path.join(KIT, '..', 'data', 'MODS')


def font(size):
    return ImageFont.truetype(FONT, size, index=1)


def jl(p):
    op = gzip.open if p.endswith('.gz') else open
    with op(p, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def answers(path):
    return {r['crop_id']: r.get('key') or '' for r in jl(path)}


def risk(crops_csv, runs):
    """35_risk_score.py --report 로 crop 단위 위험 등급을 받는다(규칙을 두 군데 두지 않으려고)."""
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as t:
        rep = t.name
    subprocess.run([sys.executable, os.path.join(KIT, 'scripts', '35_risk_score.py'), '--crops', crops_csv, '--runs', runs,
                    '--report', rep], check=True, cwd=KIT, stdout=subprocess.DEVNULL)
    r = pd.read_csv(rep)[['crop_id', 'risk_rule', 'risk_pred', 'box_h', 'below_px']]
    os.unlink(rep)
    return r


def ok_of(gt_key, key):
    if gt_key == 'none':
        return key in ('none_water', 'none_land')
    return key == gt_key


def table(crop_dir, extra_cols):
    c = pd.read_csv(os.path.join(KIT, crop_dir, 'crops.csv'), dtype={'stem': str})
    out = c[[x for x in extra_cols if x in c.columns]].copy()
    out['gt_key'] = c.gt_cls.map(GT_MAP).fillna('')
    out['crop_file'] = crop_dir + '/crops/' + c.crop_id + '.jpg'
    for f in FMTS:
        a = answers(os.path.join(KIT, crop_dir, f'out_{f}_T3_224.jsonl'))
        out[f'ans_{f}'] = c.crop_id.map(a).fillna('')
        out[f'ok_{f}'] = [ok_of(g, k) if g else '' for g, k in zip(out.gt_key, out[f'ans_{f}'])]
        r = risk(os.path.join(crop_dir, 'crops.csv'), os.path.join(crop_dir, f'out_{f}_T3_224.jsonl'))
        r = r.set_index('crop_id')
        if f == 'bf16':
            out['risk_rule'] = c.crop_id.map(r.risk_rule)
            out['alarm_rule'] = out.risk_rule.isin(ALARM)
        out[f'risk_{f}'] = c.crop_id.map(r.risk_pred)
        out[f'alarm_{f}'] = out[f'risk_{f}'].isin(ALARM)
    out['q8_0_changed'] = out.ans_q8_0 != out.ans_bf16
    out['q4_k_m_changed'] = out.ans_q4_k_m != out.ans_bf16
    return out


def label_tile(img, lines, w=224, colors=None):
    img = img.convert('RGB').resize((w, w))
    f = font(15)
    pad, lh = 4, 19
    tile = Image.new('RGB', (w, w + pad * 2 + lh * len(lines)), 'white')
    tile.paste(img, (0, 0))
    d = ImageDraw.Draw(tile)
    for i, s in enumerate(lines):
        d.text((pad, w + pad + i * lh), s, fill=(colors or {}).get(i, 'black'), font=f)
    return tile


def sheet(tiles, ncol, title, path):
    if not tiles:
        return
    tw, th = tiles[0].size
    nrow = (len(tiles) + ncol - 1) // ncol
    g = 6
    S = Image.new('RGB', (ncol * (tw + g) + g, 40 + nrow * (th + g) + g), (235, 235, 235))
    ImageDraw.Draw(S).text((g, 8), title, fill='black', font=font(20))
    for i, t in enumerate(tiles):
        S.paste(t, (g + (i % ncol) * (tw + g), 40 + g + (i // ncol) * (th + g)))
    S.save(path, quality=85)


def crop_lines(r):
    return [f"{r.crop_id} · {r.env} · {r.h_px:.0f}px" if r.h_px == r.h_px else f"{r.crop_id} · {r.env}",
            f"정답 {KO.get(r.gt_key, r.gt_key)}",
            f"BF16 {KO.get(r.ans_bf16, r.ans_bf16)}",
            f"Q8_0 {KO.get(r.ans_q8_0, r.ans_q8_0)} · Q4 {KO.get(r.ans_q4_k_m, r.ans_q4_k_m)}"]


def galleries(t):
    red = {2: (190, 0, 0)}
    for g in ['vessel', 'net_float', 'nav_mark', 'lighthouse', 'debris', 'none']:
        s = t[t.gt_key == g]
        good = s[s.ok_bf16 == True].sample(min(6, (s.ok_bf16 == True).sum()), random_state=0)  # noqa: E712
        bad = s[s.ok_bf16 == False]  # noqa: E712
        # 틀린 것은 답 종류가 고르게 보이게: 답마다 돌아가며 하나씩
        bad = bad.sample(frac=1, random_state=0)
        pick, seen = [], Counter()
        for _ in range(6):
            cand = bad[~bad.crop_id.isin([p.crop_id for p in pick])]
            if cand.empty:
                break
            cand = cand.assign(n=cand.ans_bf16.map(seen)).sort_values('n', kind='stable')
            p = cand.iloc[0]
            pick.append(p)
            seen[p.ans_bf16] += 1
        tiles = [label_tile(Image.open(os.path.join(KIT, r.crop_file)), crop_lines(r)) for r in good.itertuples()]
        tiles += [label_tile(Image.open(os.path.join(KIT, p.crop_file)), crop_lines(p), colors=red) for p in pick]
        n, acc = len(s), (s[s.ans_bf16 != 'cannot_tell'].ok_bf16 == True).mean()  # noqa: E712
        sheet(tiles, 6, f"정답 {KO[g]} ({n}장, BF16 정확도 {acc:.2f}) — 윗줄 BF16 맞음, 아랫줄 BF16 틀림(빨강). 무작위 seed 0",
              os.path.join(HERE, f'gallery_{g}.jpg'))
    ch = t[t.q8_0_changed].sample(frac=1, random_state=0).head(6)
    c4 = t[t.q4_k_m_changed & ~t.q8_0_changed].sample(frac=1, random_state=0).head(6)
    tiles = [label_tile(Image.open(os.path.join(KIT, r.crop_file)), crop_lines(r), colors={3: (0, 70, 180)})
             for r in pd.concat([ch, c4]).itertuples()]
    sheet(tiles, 6, f"양자화로 답이 바뀐 crop — 윗줄 Q8_0≠BF16 ({int(t.q8_0_changed.sum())}장 중), "
                    f"아랫줄 Q4_K_M만 바뀜 ({int((t.q4_k_m_changed & ~t.q8_0_changed).sum())}장 중, Q4_K_M 전체 변경 {int(t.q4_k_m_changed.sum())}장)", os.path.join(HERE, 'gallery_quant_changed.jpg'))


def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(ix, 0) * max(iy, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def vlm_input(bgr, box):
    """44_e4_run.py make_crop 과 같은 과정(경계에 걸리면 안쪽으로 민 정사각형 → 448² → JPEG → 224²)으로 VLM 이 본 그림을 다시 만든다."""
    CR = load_yaml('e4.yaml')['crop']
    side = max(max(box[2] - box[0], box[3] - box[1]) * CR['context'], CR['min_side'])
    c = crop_square(bgr, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side)[0]
    B, S = CR['base_size'], CR['send_size']
    c = cv2.resize(c, (B, B), interpolation=cv2.INTER_CUBIC if c.shape[0] < B else cv2.INTER_AREA)
    c = cv2.imdecode(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
    c = cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)
    return Image.fromarray(c[:, :, ::-1].copy())


def e4():
    cfg = json.load(open(os.path.join(E4_RUN, 'config.json')))
    calls = jl(os.path.join(E4_RUN, 'calls.jsonl'))
    frames = {f['frame_id']: f for f in jl(os.path.join(E4_RUN, 'frames.jsonl'))}
    dets = jl(os.path.join(E4_RUN, 'dets.jsonl.gz'))
    clips, gt, img = {}, {}, {}
    for cp in cfg['args']['clip']:
        for r in jl(os.path.join(KIT, 'data/mods/clips', os.path.basename(cp))):
            gt[r['frame_id']] = [b for b in r['boxes'] if not b[6]]
            img[r['frame_id']] = r['image']
    # 트랙 → 정답 클래스(45_e4_score.py 와 같은 다수결, IoU ≥ 0.3, 없으면 배경)
    track_gt = {}
    for d in dets:
        g = gt.get(d['frame_id'], [])
        for k, db in enumerate(d['boxes']):
            m = max(((iou(b[2:6], db), b[0]) for b in g), default=(0, None))
            track_gt.setdefault(d['tracks'][k], Counter())[m[1] if m[0] >= 0.3 else 'background'] += 1
    ok_map = load_yaml('e4.yaml')['mods_answer_ok']
    rows, tiles = [], []
    os.makedirs(os.path.join(HERE, 'e4_frames'), exist_ok=True)
    for c in calls:
        # 호출한 crop 의 프레임: calls 의 box 는 답이 온 때의 트랙 박스라 crop 박스가 아니다. crop 은 h_px(crop 때 박스 높이)를 남기므로
        # 호출 시작 전에 들어온 프레임 중 이 트랙의 박스 높이가 h_px 와 같은 마지막 프레임을 찾는다
        best, cbox = None, None
        for d in dets:
            if frames[d['frame_id']]['cap_wall'] > c['start_wall']:
                continue
            for k, tr in enumerate(d['tracks']):
                if tr == c['track'] and abs((d['boxes'][k][3] - d['boxes'][k][1]) - c['h_px']) < 0.2:
                    best, cbox = d['frame_id'], d['boxes'][k]
        g = track_gt.get(c['track'], Counter()).most_common(1)
        g = g[0][0] if g else 'background'
        key = c.get('key') or ''
        ok = key in ('none_water', 'none_land') if g == 'background' else key in ok_map.get(g, [])
        b = cbox or [np.nan] * 4
        rows.append(dict(n=c['n'], seq=best.split('/')[0] if best else '', frame_id=best or '', image=img.get(best, ''), track=c['track'],
                         x1=b[0], y1=b[1], x2=b[2], y2=b[3], h_px=c['h_px'], det_key=c['det_key'],
                         det_conf=c['det_conf'], answer=c.get('answer'), key=key, risk=c.get('risk'), track_gt=g,
                         ok=ok if key != 'cannot_tell' else 'hold', wait_s=c['wait_s'], T_s=c['T_s'], since_first_s=c['since_first_s']))
        if not best:
            continue
        im = Image.open(os.path.join(MODS, img[best])).convert('RGB')
        x1, y1, x2, y2 = cbox
        cr = vlm_input(np.asarray(im)[:, :, ::-1], cbox)
        col = {3: (0, 120, 0) if ok is True else (190, 0, 0)} if key != 'cannot_tell' else {}
        tiles.append(label_tile(cr, [f"#{c['n']} {best.split('/')[0].split('-')[0]} {best.split('/')[1]}",
                                     f"탐지 {KO.get(c['det_key'], c['det_key'])} {c['det_conf']:.2f} · {c['h_px']:.0f}px",
                                     f"MODS 정답 {KO.get(g, g)}",
                                     f"VLM {KO.get(key, key)} → {c.get('risk')}"], colors=col))
        fr = im.copy()
        d = ImageDraw.Draw(fr)
        d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=3)
        d.text((x1, max(0, y1 - 26)), f"#{c['n']} VLM {KO.get(key, key)} ({c.get('risk')}) / 정답 {KO.get(g, g)}",
               fill=(255, 40, 40), font=font(20), stroke_width=2, stroke_fill='black')
        fr.resize((960, int(960 * fr.height / fr.width))).save(os.path.join(HERE, 'e4_frames', f"{c['n']:02d}.jpg"), quality=80)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'e4_calls.csv'), index=False, encoding='utf-8')
    sheet(tiles, 7, "E4 Pi 4차 VLM 호출 34회(Q8_0, MODS 13 시퀀스) — 초록 맞음, 빨강 틀림, 검정 모름(J). 정답은 트랙이 겹친 MODS 박스의 다수결",
          os.path.join(HERE, 'e4_calls_sheet.jpg'))
    return pd.DataFrame(rows)


def main():
    cols = ['crop_id', 'env', 'stem', 'split', 'gt_cls', 'h_px', 'size_bin', 'crop_x0', 'crop_y0', 'crop_side', 'k']
    t = table('vlm_eval', cols)
    p302 = pd.read_csv(os.path.join(KIT, 'pi_inputs/vlm_eval302/crops.csv'))
    t.insert(1, 'pi302', t.crop_id.map({c: i for i, c in enumerate(p302.crop_id)}).astype('Int64'))
    t.to_csv(os.path.join(HERE, 'answers_vlm_eval.csv'), index=False, encoding='utf-8')
    print('answers_vlm_eval.csv', len(t))
    galleries(t)
    e3c = ['crop_id', 'env', 'stem', 'split', 'x1', 'y1', 'x2', 'y2', 'det_conf', 'det_cls', 'kind', 'gt_cls', 'gt_iou', 'h_px', 'size_bin',
           'crop_x0', 'crop_y0', 'crop_side', 'k']
    for s in ['ship3o_int8_xhead_test', 'ship3o_mix_yolo11n_other']:
        e = table(f'vlm_cand/{s}', e3c)
        e['det_cls'] = e.det_cls.map(dict(enumerate(load_yaml('data.yaml')['class_names']['ship3o'])))
        e.to_csv(os.path.join(HERE, f'answers_e3_{s}.csv.gz'), index=False, encoding='utf-8', compression='gzip')
        print(f'answers_e3_{s}.csv.gz', len(e))
    r = e4()
    print('e4_calls.csv', len(r), '프레임 못 찾음', int((r.frame_id == '').sum()), dict(Counter(r.ok.astype(str))))


if __name__ == '__main__':
    main()
