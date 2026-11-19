"""env_data 의 각 프레임에 밴드 기준 클래스를 매기고, index.csv 에 열을 더하고, 클래스별 파일 이름 목록(md)을 쓴다.

밴드: 수평선(BOX 는 자동 검출, aa_roi work_*/horizons_auto.jsonl) ±w. w 는 환경별 기준 폭
(work_*/splits/w1/splits.json, w = 1.5 × 밴드 부근 선박 높이 p75). 선박과 밴드의 관계는 aa_roi 의
Horizon.box_relation 과 같은 규칙(박스 좌/중/우 x 의 부호 거리)이다.

사용: python -I band_classes.py   (JH_ROOT = env_data 의 상위 폴더, 기본은 이 파일 기준)
"""
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import pandas as pd

JH = os.environ.get("JH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AA = f"{JH}/aa_roi"
ROOT = f"{JH}/env_data"
sys.path.insert(0, AA)

WORKS = {"jeongja1": "work_jeongja", "daecheon2": "work_daecheon2", "yeosu5": "work_yeosu5",
         "yeosu7": "work_yeosu7", "yeosu8": "work_yeosu8", "jeju1": "work_jeju1"}
GATE = 0.3
SMALL = 16.0

CLASSES = [
    ("N1", "정상", "객체 라벨 없음 · SEG/hori", "SEG 세트(선박 클래스 없음)와 hori_clean. 수평선 GT 보유"),
    ("N2", "정상", "객체 0개 · BOX", "BOX 라벨에 박스가 하나도 없음"),
    ("N3", "정상", "비선박만 · BOX", "선박 없이 어망부표·부표·등대·기타부유물만 있음(무시 영역)"),
    ("N4", "정상", "out · 밴드 아래", "선박이 있으나 모두 밴드 아래. 대부분 근거리가 아니라 수평선 오검출(섬 능선·가장자리)로 밀려난 먼 배다"),
    ("N5", "정상", "out · 밴드 위 포함", "밴드 안 선박은 없고, 밴드 위에 있는 선박이 하나 이상. 거의 전부 수평선 오검출이다"),
    ("A1", "이상", "밴드 안 선박", "선박 박스가 밴드(수평선 ±w)에 하나 이상 걸림"),
    ("X", "제외", "수평선 검출 실패", "자동 검출이 실패해 밴드를 정할 수 없음"),
]
NAME = {c[0]: c[2] for c in CLASSES}


def relations(hz, boxes, w):
    return [hz.box_relation(b, w) for b in boxes]


def main():
    idx = pd.read_csv(f"{ROOT}/index.csv", dtype=str, keep_default_na=False)
    for c in ("band_w_px", "band_class", "horizon_inlier", "n_ship_in_band", "h_min_in_band", "nonship_in_band"):
        idx[c] = ""
    stats = {}
    for env, work in WORKS.items():
        wd = f"{AA}/{work}"
        w = float(json.load(open(f"{wd}/splits/w1/splits.json"))["band"]["w"])
        with open(f"{wd}/index.pkl", "rb") as f:
            recs = {r.frame_id: r for r in pickle.load(f)["records"]}
        inl = {}
        with open(f"{wd}/horizons_auto.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                inl[r["frame_id"]] = r.get("inlier")
        stats[env] = dict(w=w)
        m = idx.env == env
        for i in idx.index[m]:
            row = idx.loc[i]
            idx.at[i, "band_w_px"] = f"{w:g}"
            if row.source in ("aihub_SEG", "hori"):
                idx.at[i, "band_class"] = "N1"
                continue
            rec = recs.get(row.stem)
            if rec is None:
                idx.at[i, "band_class"] = "X"
                continue
            idx.at[i, "horizon_inlier"] = "" if inl.get(row.stem) is None else f"{inl[row.stem]:.3f}"
            hz = rec.horizon()
            rel = relations(hz, rec.boxes, w)
            h_in = [b.height for b, x in zip(rec.boxes, rel) if x == "in_band"]
            idx.at[i, "n_ship_in_band"] = str(len(h_in))
            idx.at[i, "h_min_in_band"] = f"{min(h_in):g}" if h_in else ""
            idx.at[i, "nonship_in_band"] = str(sum(x == "in_band" for x in relations(hz, rec.ignore_boxes, w)))
            if h_in:
                cls = "A1"
            elif rec.boxes:
                cls = "N5" if "above" in rel else "N4"
            else:
                cls = "N3" if row.category == "other" else "N2"
            idx.at[i, "band_class"] = cls
    assert (idx.band_class != "").all()
    idx.to_csv(f"{ROOT}/index.csv", index=False)
    write_md(idx, stats)


def write_md(idx, stats):
    envs = list(WORKS)
    cnt = {e: Counter(idx[idx.env == e].band_class) for e in envs}
    clips = {e: {c: idx[(idx.env == e) & (idx.band_class == c)].clip_id.nunique() for c in NAME} for e in envs}
    a = idx[idx.band_class == "A1"]
    small = {e: int((pd.to_numeric(a[a.env == e].h_min_in_band) <= SMALL).sum()) for e in envs}
    lowc = defaultdict(Counter)
    for _, r in idx[idx.horizon_inlier != ""].iterrows():
        if float(r.horizon_inlier) < GATE:
            lowc[r.env][r.band_class] += 1
    nsb = defaultdict(Counter)
    for _, r in idx[(idx.nonship_in_band != "") & (idx.nonship_in_band != "0")].iterrows():
        nsb[r.env][r.band_class] += 1

    os.makedirs(f"{ROOT}/band_class_lists", exist_ok=True)
    for e in envs:
        sub = idx[idx.env == e].sort_values("stem")
        L = [f"# {e} — 밴드 기준 클래스별 이미지 파일 이름", "",
             f"밴드 반폭 w = {stats[e]['w']:g} px. 정의는 [`../밴드기준_클래스.md`](../밴드기준_클래스.md). "
             "파일은 `env_data/{env}/{category}/images/` 에 있다(`category` 는 normal/anomaly/other).", ""]
        L += ["| 클래스 | 이름 | 장수 | 클립 | 폴더(category) |", "|---|---|---|---|---|"]
        for c, grp, nm, _ in CLASSES:
            g = sub[sub.band_class == c]
            if len(g):
                L.append(f"| [{c}](#{c.lower()}) | {grp} · {nm} | {len(g):,} | {g.clip_id.nunique():,} | {', '.join(sorted(set(g.category)))} |")
        for c, grp, nm, desc in CLASSES:
            g = sub[sub.band_class == c]
            if not len(g):
                continue
            L += ["", f"## {c}", "", f"**{grp} · {nm}** — {desc}. {len(g):,}장.", "", "```"]
            L += [f"{r.category}/images/{os.path.basename(r.image)}" for r in g.itertuples()]
            L.append("```")
        with open(f"{ROOT}/band_class_lists/{e}.md", "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")

    T = []
    T.append("| 환경 | w (px) | " + " | ".join(f"{c} {NAME[c]}" for c in NAME) + " | 정상 합 | 이상 합 |")
    T.append("|---|---|" + "---|" * (len(NAME) + 2))
    tot = Counter()
    for e in envs:
        c = cnt[e]
        n_norm = sum(c[k] for k in ("N1", "N2", "N3", "N4", "N5"))
        T.append(f"| [{e}](band_class_lists/{e}.md) | {stats[e]['w']:g} | " + " | ".join(f"{c[k]:,}" for k in NAME) + f" | **{n_norm:,}** | **{c['A1']:,}** |")
        tot.update(c)
    n_norm = sum(tot[k] for k in ("N1", "N2", "N3", "N4", "N5"))
    T.append("| 합계 | | " + " | ".join(f"{tot[k]:,}" for k in NAME) + f" | **{n_norm:,}** | **{tot['A1']:,}** |")

    C = ["| 환경 | " + " | ".join(NAME) + " |", "|---|" + "---|" * len(NAME)]
    for e in envs:
        C.append(f"| {e} | " + " | ".join(f"{clips[e][k]:,}" if cnt[e][k] else "—" for k in NAME) + " |")

    S = ["| 환경 | A1 중 밴드 안 최소 선박 ≤16 px | 저신뢰 수평선(inlier < 0.3) | 밴드 안 비선박 객체가 있는 정상(N2–N5) |", "|---|---|---|---|"]
    for e in envs:
        lc = ", ".join(f"{k} {v:,}" for k, v in sorted(lowc[e].items())) or "0"
        nn = sum(v for k, v in nsb[e].items() if k != "A1")
        S.append(f"| {e} | {small[e]:,} | {lc} | {nn:,} |")

    print("\n".join(T)); print(); print("\n".join(C)); print(); print("\n".join(S))


if __name__ == "__main__":
    main()
