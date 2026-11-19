"""inventory.csv 를 읽어 환경별 normal/anomaly/other 폴더에 하드링크로 정리하고 index.csv 를 쓴다.

사용: python3 -I organize.py <inventory.csv> <out_root>
"""
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

JH = os.environ.get("JH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HORI = f"{JH}/data/hori_clean"
LAND = {"island", "coastline", "rock", "wharf"}
PAT = re.compile(r"^(.+?)_(.+?)_(\d{8})_(\d+)_(\d+)$")
PREV_MAP = {"hori": "jeongja1", "jeongja": "jeongja1", "yeosu7": "yeosu7", "yeosu8": "yeosu8", "daecheon2": "daecheon2"}


def link(src, dst):
    if os.path.exists(dst):
        if os.path.samefile(src, dst):
            return
        raise FileExistsError(dst)
    os.link(src, dst)


def prev_sets():
    out = {}
    for name, tag in (("normal_horizon", "prev_normal"), ("anomaly_horizon", "prev_anomaly")):
        with open(f"{JH}/{name}/manifest.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                env = PREV_MAP.get(r["source"])
                if env:
                    out[(env, r["frame_id"])] = tag
    return out


def main(inv, root):
    prev = prev_sets()
    rows = []
    with open(inv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cls = [c for c in r["classes"].split("|") if c]
            cnt = Counter(cls)
            if r["kind"] == "BOX":
                n_ship = cnt.get("선박", 0)
                cat = "anomaly" if n_ship else ("other" if cls else "normal")
                scene, has_hz = "", 0
            else:
                n_ship = 0
                cat = "normal"
                scene = "land" if set(cls) & LAND else "open"
                has_hz = int("horizon" in cnt)
            meta = os.path.join(os.path.dirname(r["label"]), r["stem"] + "_meta.json")
            rows.append(dict(env=r["env"], category=cat, source=f"aihub_{r['kind']}", aihub_split=r["split"],
                             stem=r["stem"], src_img=r["img"], src_label=r["label"],
                             src_meta=meta if os.path.exists(meta) else "",
                             n_ship=n_ship, n_nonship=sum(cnt.values()) - n_ship if r["kind"] == "BOX" else 0,
                             classes=json.dumps(dict(cnt), ensure_ascii=False), scene=scene, has_horizon_label=has_hz))
    # hori_clean: 정자항 SEG 출신 정상(수평선 GT 보유, 자동 선별 + 육안 검증)
    for fn in sorted(os.listdir(f"{HORI}/images/all")):
        stem = os.path.splitext(fn)[0]
        rows.append(dict(env="jeongja1", category="normal", source="hori", aihub_split="", stem=stem,
                         src_img=f"{HORI}/images/all/{fn}", src_label=f"{HORI}/labels/all/{stem}.txt", src_meta="",
                         n_ship=0, n_nonship=0, classes="{}", scene="open", has_horizon_label=1))

    clips = defaultdict(lambda: defaultdict(set))
    for r in rows:
        m = PAT.match(r["stem"])
        r["clip_id"] = f"{m.group(3)}_{m.group(4)}"
        r["weather"] = m.group(2)
        clips[r["env"]][r["clip_id"]].add(r["category"])
    for r in rows:
        cats = clips[r["env"]][r["clip_id"]]
        r["clip_shared"] = int("normal" in cats and "anomaly" in cats)
        r["prev_set"] = prev.get((r["env"], r["stem"]), "")

    seen = set()
    for r in rows:
        key = (r["env"], r["stem"])
        if key in seen:
            raise ValueError(f"중복 stem: {key}")
        seen.add(key)
        d = f"{root}/{r['env']}/{r['category']}"
        os.makedirs(f"{d}/images", exist_ok=True)
        os.makedirs(f"{d}/labels", exist_ok=True)
        ext = os.path.splitext(r["src_img"])[1].lower()
        r["image"] = f"{r['env']}/{r['category']}/images/{r['stem']}{ext}"
        link(r["src_img"], f"{root}/{r['image']}")
        lext = os.path.splitext(r["src_label"])[1].lower()
        r["label"] = f"{r['env']}/{r['category']}/labels/{r['stem']}{lext}"
        link(r["src_label"], f"{root}/{r['label']}")
        if r["src_meta"]:
            r["meta"] = f"{r['env']}/{r['category']}/labels/{r['stem']}_meta.json"
            link(r["src_meta"], f"{root}/{r['meta']}")
        else:
            r["meta"] = ""

    cols = ["env", "category", "source", "aihub_split", "clip_id", "stem", "image", "label", "meta",
            "n_ship", "n_nonship", "classes", "scene", "has_horizon_label", "weather", "clip_shared", "prev_set",
            "src_img", "src_label", "src_meta"]
    rows.sort(key=lambda r: (r["env"], r["category"], r["stem"]))
    with open(f"{root}/index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    tab = defaultdict(Counter)
    for r in rows:
        tab[r["env"]][r["category"]] += 1
        tab[r["env"]][f"{r['category']}_clips"] = 0
    for env in sorted(tab):
        cc = {c: len({r["clip_id"] for r in rows if r["env"] == env and r["category"] == c}) for c in ("normal", "anomaly", "other")}
        print(env, {k: v for k, v in tab[env].items() if not k.endswith("_clips")}, "clips", cc)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
