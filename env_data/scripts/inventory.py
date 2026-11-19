"""AI-Hub 원본의 환경별 이미지·라벨 대응과 클래스 구성을 집계한다.

출력: <out>/inventory.csv (이미지 1행), 표준출력에 환경별 요약.
"""
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

JH = os.environ.get("JH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = f"{JH}/data"

# (환경, 세트, split, 이미지 루트, 라벨 루트 목록)
SOURCES = [
    ("jeongja1", "BOX", "train", f"{D}/aihub_175/images_train", [f"{D}/aihub_175/labels_train"]),
    ("jeongja1", "BOX", "val", f"{D}/aihub_175/images_val", [f"{D}/aihub_175/labels_val"]),
    ("yeosu5", "BOX", "val", f"{D}/aihub_ports/ext/남해_여수항5구역_BOX_원천데이터_new_220104", [f"{D}/aihub_ports/ext/남해_여수항5구역_BOX_라벨링데이터"]),
    ("yeosu5", "SEG", "val", f"{D}/aihub_ports/ext/남해_여수항_5구역_SEG_원천데이터_new_220104", [f"{D}/aihub_ports/ext/남해_여수항_5구역_SEG_라벨링데이터"]),
    ("yeosu7", "BOX", "val", f"{D}/aihub_ports/ext/남해_여수항7구역_BOX_원천데이터_new_220104", [f"{D}/aihub_ports/ext/남해_여수항7구역_BOX_라벨링데이터"]),
    ("yeosu7", "SEG", "val", f"{D}/aihub_ports/ext/남해_여수항_7구역_SEG_원천데이터_new_220104", [f"{D}/aihub_ports/ext/남해_여수항_7구역_SEG_라벨링데이터"]),
    ("jeju1", "BOX", "val", f"{D}/aihub_ports/ext/동해_제주항1구역_BOX_원천데이터_new_220104", [f"{D}/aihub_ports/ext/동해_제주항1구역_BOX_라벨링데이터/동해_제주항1구역_BOX"]),
    ("yeosu8", "BOX", "val", f"{D}/yeosu8_raw/ext/2.Validation_남해_여수항8구역_BOX_원천", [f"{D}/aihub_screen/ext/남해_여수항8구역_BOX"]),
    ("yeosu8", "SEG", "train", f"{D}/yeosu8_raw/ext/1.Training_남해_여수항_8구역_SEG_원천", [f"{D}/yeosu8_raw/ext/1.Training_남해_여수항_8구역_SEG_라벨"]),
    ("yeosu8", "SEG", "val", f"{D}/yeosu8_raw/ext/2.Validation_남해_여수항_8구역_SEG_원천", [f"{D}/aihub_screen/ext/남해_여수항_8구역_SEG"]),
    ("daecheon2", "BOX", "val", f"{D}/daecheon2_raw/ext/대천항2_BOX_원천", [f"{D}/aihub_screen/ext/서해_대천항_2구역_BOX"]),
]


def walk(root, exts):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            stem, ext = os.path.splitext(f)
            if ext.lower() in exts and not stem.endswith("_meta"):
                out.setdefault(stem, os.path.join(dp, f))
    return out


def parse(args):
    kind, path = args
    labels = []
    try:
        if kind == "BOX":
            r = ET.parse(path).getroot()
            for o in r.iter("object"):
                n = (o.findtext("name") or "").replace("﻿", "").strip()
                labels.append(n)
        else:
            d = json.load(open(path, encoding="utf-8-sig"))
            for s in d.get("shapes", []):
                labels.append((s.get("label") or "").replace("﻿", "").strip())
    except Exception as e:  # noqa: BLE001
        return path, None, repr(e)
    return path, labels, None


def main(out_dir):
    rows = []
    for env, kind, split, iroot, lroots in SOURCES:
        imgs = walk(iroot, {".jpg", ".jpeg", ".png"})
        labs = {}
        for lr in lroots:
            labs.update(walk(lr, {".xml"} if kind == "BOX" else {".json"}))
        for stem, ip in imgs.items():
            rows.append(dict(env=env, kind=kind, split=split, stem=stem, img=ip, label=labs.get(stem, "")))
        print(f"{env:10s} {kind} {split:5s} img={len(imgs):6d} lab={len(labs):6d} matched={sum(s in labs for s in imgs):6d}", flush=True)

    todo = [(r["kind"], r["label"]) for r in rows if r["label"]]
    with ProcessPoolExecutor(16) as ex:
        res = {p: (l, e) for p, l, e in ex.map(parse, todo, chunksize=256)}
    errs = 0
    for r in rows:
        l, e = res.get(r["label"], (None, "nolabel"))
        if e:
            errs += 1
        r["classes"] = "|".join(l) if l else ""
        r["err"] = e or ""
    print("parse errors / missing:", errs)

    with open(os.path.join(out_dir, "inventory.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agg = defaultdict(Counter)
    for r in rows:
        key = (r["env"], r["kind"])
        for c in set(filter(None, r["classes"].split("|"))):
            agg[key][c] += 1
    for key, c in agg.items():
        print(key, dict(c.most_common()))


if __name__ == "__main__":
    main(sys.argv[1])
