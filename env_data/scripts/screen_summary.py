"""이미지 없이 라벨만 받은 AI-Hub 구역(aihub_screen 등)의 구역별 요약을 만든다.

사용: python3 -I screen_summary.py <out.csv>
"""
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

JH = os.environ.get("JH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = f"{JH}/data"
LAND = {"island", "coastline", "rock", "wharf"}
ZONES = [(z, f"{D}/aihub_screen/ext/{z}") for z in sorted(os.listdir(f"{D}/aihub_screen/ext"))]
ZONES.append(("동해_제주항1구역_SEG", f"{D}/aihub_ports/ext/동해_제주항1구역_BOX_라벨링데이터/동해_제주항1구역_SEG"))


def parse(p):
    try:
        if p.endswith(".xml"):
            r = ET.parse(p).getroot()
            out = []
            for o in r.iter("object"):
                n = (o.findtext("name") or "").replace("﻿", "").strip()
                b = o.find("bndbox")
                h = float(b.findtext("ymax")) - float(b.findtext("ymin")) if b is not None else np.nan
                out.append((n, h))
            return "BOX", out
        d = json.load(open(p, encoding="utf-8-sig"))
        return "SEG", [((s.get("label") or "").strip(), np.nan) for s in d.get("shapes", [])]
    except Exception:  # noqa: BLE001
        return "ERR", []


def files(root):
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith("_meta.json"):
                continue
            if f.endswith(".xml") or ("_SEG" in root and f.endswith(".json")):
                yield os.path.join(dp, f)


def main(out):
    res = []
    with ProcessPoolExecutor(16) as ex:
        for zone, root in ZONES:
            fl = list(files(root))
            parsed = list(ex.map(parse, fl, chunksize=512))
            kind = "SEG" if "_SEG" in zone else "BOX"
            row = dict(zone=zone, kind=kind, n_label_files=len(fl), n_err=sum(k == "ERR" for k, _ in parsed),
                       n_clips=len({os.path.basename(os.path.dirname(p)) + os.path.basename(os.path.dirname(os.path.dirname(p))) for p in fl}))
            if kind == "BOX":
                hs = np.array([h for _, objs in parsed for n, h in objs if n == "선박"])
                row.update(frames_with_ship=sum(any(n == "선박" for n, _ in objs) for _, objs in parsed),
                           frames_empty=sum(not objs for _, objs in parsed), n_ship_boxes=len(hs),
                           ship_h_p25=np.percentile(hs, 25) if len(hs) else "", ship_h_p50=np.median(hs) if len(hs) else "",
                           ship_h_p75=np.percentile(hs, 75) if len(hs) else "", ship_le16px=int((hs <= 16).sum()))
            else:
                sets = [{n for n, _ in objs} for _, objs in parsed]
                row.update(frames_open=sum(not (s & LAND) for s in sets), frames_land=sum(bool(s & LAND) for s in sets),
                           frames_with_horizon=sum("horizon" in s for s in sets),
                           class_frames=json.dumps(dict(Counter(c for s in sets for c in s)), ensure_ascii=False))
            res.append(row)
            print(row, flush=True)
    cols = ["zone", "kind", "n_label_files", "n_err", "n_clips", "frames_with_ship", "frames_empty", "n_ship_boxes",
            "ship_h_p25", "ship_h_p50", "ship_h_p75", "ship_le16px", "frames_open", "frames_land", "frames_with_horizon", "class_frames"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    main(sys.argv[1])
