"""Clean and group-split helm_finetune_dataset-20261221 (original merged total_final_dataset, 80/10/10).

- Excludes the 3 images without labels (kept in place, never treated as negatives).
- Transcodes the 3 JPX images to PNG for the split dirs; original JPX files stay intact.
- Groups by source/site/series (filename family, Pexels photographer/ID cluster,
  compiled hard_hat_workers photos as single images) and keeps groups intact.
- Fixed seed 20261222; writes train/val/test symlink dirs, YAML, manifest, summary.

Usage:
  .venv/bin/python utils/split_total_final_dataset.py
  .venv/bin/python utils/split_total_final_dataset.py --self-check
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import re
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "helm_finetune_dataset-20261221"
SEED = 20261222
SPLITS = ("train", "val", "test")
TARGETS = {
    "val": {"n": 119, "base": 34, "b1215": 7, "b1207": 78, "head_imgs": 11, "head_boxes": 27, "night": 1.5, "color": 4},
    "test": {"n": 120, "base": 33, "b1215": 7, "b1207": 80, "head_imgs": 10, "head_boxes": 27, "night": 1.5, "color": 4},
}
WEIGHTS = {"n": 1000, "base": 8, "b1215": 8, "b1207": 8, "head_imgs": 12, "head_boxes": 1.5, "night": 2, "color": 1.5}
KEYS = ("n", "base", "b1215", "b1207", "head_imgs", "head_boxes", "helmet_boxes", "night", "color")
COLOR_PREFIXES = ("color_", "green_", "yellow_", "orange_", "red_", "purple_", "pink_", "brown_", "blue_")

SOURCE_RULES = [
    ("web_shwd_", "web_shwd"),
    ("clark", "clark"),
    ("studson", "studson"),
    ("klein", "klein"),
    ("msb", "msb"),
    ("habitat", "color_habitat"),
    ("brazil", "color_purple_brazil"),
    ("cornelissen", "green_web_cornelissen"),
    ("maple", "green_web_maple"),
    ("sellen10", "sellen10"),
    ("sellen12", "sellen12"),
    ("rescue", "rescue"),
    ("latimes", "latimes"),
    ("barnoli", "barnoli"),
    ("elmix", "elmix"),
    ("milwaukee", "milwaukee"),
    ("welspun", "welspun"),
    ("streamlight", "streamlight"),
    ("ironwear", "ironwear"),
    ("lumonite", "lumonite"),
    ("documentary", "documentary"),
    ("bter", "bter"),
    ("fnv", "fnv"),
    ("fozia", "fozia"),
    ("pink_safe", "pink_safe"),
    ("skanska", "skanska"),
    ("tunel", "tunel"),
    ("pdf_q4", "green_pdf_q4"),
    ("pdf_vbi", "green_pdf_vbi"),
    ("warehouse", "web2_warehouse"),
    ("morley", "web2_morley"),
    ("cormac", "web2_cormac"),
    ("heidelberg", "web2_heidelberg"),
    ("peri", "web2_peri"),
    ("japan", "web2_japan"),
    ("mccarthy", "web2_mccarthy"),
    ("miners", "web2_miners"),
    ("national", "web2_national"),
    ("nuclear", "web2_nuclear"),
    ("foreman", "web2_foreman"),
    ("scol", "web2_scol"),
    ("srp", "web2_srp"),
    ("inspect", "web2_inspect"),
]


def source_batch(src: str) -> str:
    if src.startswith("batch_20261207_800/"):
        return "b1207"
    if src.startswith("batch_20261215_dark/"):
        return "b1215"
    return "base"


def load_info() -> dict:
    rows = list(csv.DictReader(open(DATA / "merge_manifest.csv", encoding="utf-8-sig")))
    info = {}
    for r in rows:
        name = Path(r["image"]).name
        lp = DATA / "labels" / (Path(name).stem + ".txt")
        head = helmet = 0
        if lp.exists():
            for line in lp.read_text().splitlines():
                if not line.strip():
                    continue
                c = line.split()[0]
                if c == "0":
                    head += 1
                elif c == "1":
                    helmet += 1
                else:
                    raise ValueError(f"unexpected class {c!r} in {lp}")
        info[name] = {"row": r, "head": head, "helmet": helmet, "batch": source_batch(r["source_image"]), "excluded": not lp.exists()}
    return info


def pexels_artist(name: str) -> str | None:
    ex = Image.open(DATA / "images" / name).getexif()
    a = ex.get(315) or ex.get(33432)
    if not a:
        return None
    s = str(a).replace("\x00", "").strip()
    if sum(ch.isalpha() for ch in s) < 2 or s.startswith("Copyright"):
        return None
    return s.lower()


def build_groups(info: dict) -> dict[str, tuple[str, str]]:
    pexels = [n for n in info if n.startswith("pexels_")]
    parent = {n: n for n in pexels}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    clusters: dict[str, list[str]] = collections.defaultdict(list)
    for n in pexels:
        a = pexels_artist(n)
        if a:
            clusters["artist:" + a].append(n)
    ids = sorted((int(re.search(r"(\d+)", n).group(1)), n) for n in pexels)
    cur = [ids[0]]
    for x in ids[1:]:
        if x[0] - cur[-1][0] <= 30:
            cur.append(x)
        else:
            clusters[f"prox:{cur[0][0]}"] = [n for _, n in cur]
            cur = [x]
    clusters[f"prox:{cur[0][0]}"] = [n for _, n in cur]
    for v in clusters.values():
        for n in v[1:]:
            union(v[0], n)
    merged = collections.defaultdict(list)
    for n in pexels:
        merged[find(n)].append(n)
    out = {}
    for members in merged.values():
        artists = collections.Counter(pexels_artist(n) for n in members if pexels_artist(n))
        if artists:
            gid = "pexels_artist_" + re.sub(r"[^a-z0-9]+", "_", artists.most_common(1)[0][0]).strip("_")
        else:
            gid = f"pexels_id_{min(int(re.search(r'(\d+)', n).group(1)) for n in members)}"
        base, k = gid, 2
        while gid in out:
            gid = f"{base}_{k}"
            k += 1
        for n in members:
            out[n] = (gid, "pexels photographer / consecutive-id series")
    for n in info:
        if n in out:
            continue
        m = re.search(r"hard_hat_workers(\d+)", n)
        if m:
            out[n] = (f"pp_{m.group(1)}", "compiled hard_hat_workers photo; no continuous series/near-duplicate found")
            continue
        stem, low, gid = Path(n).stem, Path(n).stem.lower(), None
        for token, group in SOURCE_RULES:
            if token in low:
                gid = group
                break
        if gid:
            out[n] = (gid, "named source/series")
        else:
            out[n] = (stem, "single web/color image")
    return out


def group_stats(members: list[str], info: dict) -> dict:
    return {
        "n": len(members),
        "base": sum(info[m]["batch"] == "base" for m in members),
        "b1215": sum(info[m]["batch"] == "b1215" for m in members),
        "b1207": sum(info[m]["batch"] == "b1207" for m in members),
        "head_imgs": sum(info[m]["head"] > 0 for m in members),
        "head_boxes": sum(info[m]["head"] for m in members),
        "helmet_boxes": sum(info[m]["helmet"] for m in members),
        "night": sum("night" in m.lower() for m in members),
        "color": sum(m.lower().startswith(COLOR_PREFIXES) for m in members),
    }


def split_cost(agg: dict, split: str) -> float:
    return sum(WEIGHTS[k] * abs(agg[k] - TARGETS[split][k]) for k in WEIGHTS)


def choose_splits(gstats: dict) -> dict[str, str]:
    allg = sorted(gstats)
    bysize = collections.defaultdict(list)
    for g in allg:
        bysize[gstats[g]["n"]].append(g)
    sizes = [s for s in bysize if len(bysize[s]) > 1]
    best, bestc = None, 1e18
    for restart in range(60):
        rng = random.Random(SEED + restart)
        assign = {g: "train" for g in allg}
        pool = list(allg)
        rng.shuffle(pool)
        for sp, target in (("val", 119), ("test", 120)):
            rem = target
            while rem > 0:
                cands = [g for g in pool if assign[g] == "train" and gstats[g]["n"] <= rem]
                g = rng.choice(cands)
                assign[g] = sp
                rem -= gstats[g]["n"]
        agg = {sp: {k: 0 for k in KEYS} for sp in ("val", "test")}
        for g, sp in assign.items():
            if sp in agg:
                for k in KEYS:
                    agg[sp][k] += gstats[g][k]
        c = split_cost(agg["val"], "val") + split_cost(agg["test"], "test")
        for it in range(120000):
            s = rng.choice(sizes)
            g1, g2 = rng.sample(bysize[s], 2)
            sp1, sp2 = assign[g1], assign[g2]
            if sp1 == sp2:
                continue
            old = c
            changed = {}
            for sp in (sp1, sp2):
                if sp in agg:
                    add, sub = (g2, g1) if sp == sp1 else (g1, g2)
                    newagg = {k: agg[sp][k] + gstats[add][k] - gstats[sub][k] for k in KEYS}
                    changed[sp] = newagg
                    c = c - split_cost(agg[sp], sp) + split_cost(newagg, sp)
            temp = 15.0 * (1 - it / 120000) + 0.01
            if c <= old or rng.random() < math.exp((old - c) / temp):
                assign[g1], assign[g2] = sp2, sp1
                agg.update(changed)
            else:
                c = old
        if c < bestc:
            bestc, best = c, dict(assign)
        if bestc <= 2.0:
            break
    assert bestc <= 2.0, f"split optimization ended at cost {bestc}"
    return best


def make_outputs(info: dict, groups: dict, gstats: dict, assign: dict) -> None:
    for sp in SPLITS:
        d = DATA / sp
        if d.exists() or d.is_symlink():
            if d.is_symlink():
                raise RuntimeError(f"refusing to replace symlink {d}")
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)

    counts = {sp: collections.Counter() for sp in SPLITS}
    batch_counts = {sp: collections.Counter() for sp in SPLITS}
    head_imgs = collections.Counter()
    night = collections.Counter()
    color = collections.Counter()
    manifest_rows = []
    jpx_map = []
    excluded = []

    for name in sorted(info):
        r = info[name]
        stem = Path(name).stem
        gid, basis = groups[name]
        if r["excluded"]:
            excluded.append(name)
            manifest_rows.append({
                "image": "images/" + name, "label": "", "source_image": r["row"]["source_image"], "source_label": "",
                "split": "excluded", "group": gid, "group_basis": basis, "source_batch": r["batch"],
                "boxes_head": 0, "boxes_helmet": 0, "boxes_total": 0, "note": "missing_label_excluded",
            })
            continue
        sp = assign[gid]
        src_img = DATA / "images" / name
        src_lbl = DATA / "labels" / (stem + ".txt")
        if src_img.suffix.lower() == ".jpx":
            out_img = DATA / sp / "images" / (stem + ".png")
            im = Image.open(src_img)
            size = im.size
            im.convert("RGB").save(out_img, format="PNG")
            assert Image.open(out_img).size == size
            out_img_rel = f"{sp}/images/{stem}.png"
            note = f"converted_jpx_to_png:{name}"
            jpx_map.append({"source_image": "images/" + name, "converted_image": out_img_rel, "label": f"{sp}/labels/{stem}.txt"})
        else:
            out_img = DATA / sp / "images" / name
            os.symlink(os.path.relpath(src_img, out_img.parent), out_img)
            out_img_rel = f"{sp}/images/{name}"
            note = ""
        out_lbl = DATA / sp / "labels" / (stem + ".txt")
        os.symlink(os.path.relpath(src_lbl, out_lbl.parent), out_lbl)
        counts[sp]["images"] += 1
        counts[sp]["labels"] += 1
        counts[sp]["boxes_head"] += r["head"]
        counts[sp]["boxes_helmet"] += r["helmet"]
        batch_counts[sp][r["batch"]] += 1
        head_imgs[sp] += int(r["head"] > 0)
        night[sp] += int("night" in name.lower())
        color[sp] += int(name.lower().startswith(COLOR_PREFIXES))
        manifest_rows.append({
            "image": out_img_rel, "label": f"{sp}/labels/{stem}.txt", "source_image": r["row"]["source_image"],
            "source_label": r["row"]["source_label"], "split": sp, "group": gid, "group_basis": basis,
            "source_batch": r["batch"], "boxes_head": r["head"], "boxes_helmet": r["helmet"],
            "boxes_total": r["head"] + r["helmet"], "note": note,
        })

    with open(DATA / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)
    (DATA / "excluded_missing_labels.txt").write_text("\n".join(excluded) + "\n", encoding="utf-8")
    (DATA / "total_final_dataset-20261221.yaml").write_text(
        f"path: {DATA}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: 2\nnames: ['head', 'helmet']\n",
        encoding="utf-8",
    )

    audit = {}
    base_rows = [r for r in manifest_rows if r["source_batch"] == "base" and r["split"] != "excluded"]
    areas = []
    for r in base_rows:
        lp = DATA / "labels" / (Path(r["source_image"]).stem + ".txt")
        for line in lp.read_text().splitlines():
            if line.strip():
                _, _, _, bw, bh = line.split()
                areas.append(float(bw) * float(bh))
    areas.sort()
    audit = {
        "first_batch_labeled_images": len(base_rows),
        "first_batch_boxes": len(areas),
        "first_batch_head_boxes": sum(r["boxes_head"] for r in base_rows),
        "first_batch_helmet_boxes": sum(r["boxes_helmet"] for r in base_rows),
        "first_batch_median_box_area": round(areas[len(areas) // 2], 5),
        "first_batch_boxes_area_lt_0.002": sum(a < 0.002 for a in areas),
        "first_batch_boxes_area_gt_0.3": sum(a > 0.3 for a in areas),
        "first_batch_max_box_area": round(max(areas), 4),
        "note": "第一批判定可能存在候选框/主目标粗框：仅头盔类且小框占比高；未重标，保留原标签并记录",
    }

    summary = {
        "dataset": DATA.name,
        "processed_date": "2026-12-22",
        "timezone": "Asia/Hong_Kong",
        "purpose": "20261222 微调实验 B/C 组共用的新数据划分（B 仅新数据 train；C 另加 V6 train 回放）；新数据 test 为独立测试",
        "seed": SEED,
        "split_ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
        "counts": {
            "total_images_in_source": len(info),
            "usable_images": sum(counts[sp]["images"] for sp in SPLITS),
            "excluded_missing_label": len(excluded),
            "splits": {
                sp: {
                    "images": counts[sp]["images"], "labels": counts[sp]["labels"],
                    "boxes": counts[sp]["boxes_head"] + counts[sp]["boxes_helmet"],
                    "head_boxes": counts[sp]["boxes_head"], "helmet_boxes": counts[sp]["boxes_helmet"],
                    "head_images": head_imgs[sp],
                    "source_batches": dict(batch_counts[sp]),
                    "night_name_proxy": night[sp],
                    "color_name_prefix_proxy": color[sp],
                } for sp in SPLITS
            },
        },
        "groups": {
            "usable_groups": len(gstats),
            "group_basis": "filename source/series, Pexels photographer/ID cluster, compiled hard_hat_workers photos as single images",
            "integrity": "每个 group 仅出现在一个 split",
        },
        "excluded_missing_labels": ["images/" + n for n in excluded],
        "jpx_conversions": jpx_map,
        "label_audit": audit,
        "outputs": {
            "yaml": "total_final_dataset-20261221.yaml",
            "manifest": "split_manifest.csv",
            "summary": "split_summary.json",
            "excluded_list": "excluded_missing_labels.txt",
        },
    }
    (DATA / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def self_check() -> None:
    info = load_info()
    rows = list(csv.DictReader(open(DATA / "split_manifest.csv", encoding="utf-8")))
    assert len(rows) == len(info) == 1196
    assert len([r for r in rows if r["split"] == "excluded"]) == 3
    seen = set()
    group_split = {}
    totals = collections.Counter()
    for r in rows:
        if r["split"] == "excluded":
            continue
        sp = r["split"]
        assert sp in SPLITS
        p_img, p_lbl = DATA / r["image"], DATA / r["label"]
        assert p_img.exists(), p_img
        assert p_lbl.exists(), p_lbl
        stem = Path(r["image"]).stem
        assert stem not in seen, stem
        seen.add(stem)
        if r["group"] in group_split:
            assert group_split[r["group"]] == sp, r["group"]
        group_split[r["group"]] = sp
        totals[sp] += 1
        totals[sp + "_head"] += int(r["boxes_head"])
        totals[sp + "_helmet"] += int(r["boxes_helmet"])
    assert totals["train"] == 954 and totals["val"] == 119 and totals["test"] == 120, totals
    for sp in SPLITS:
        n_img = len(list((DATA / sp / "images").iterdir()))
        n_lbl = len(list((DATA / sp / "labels").iterdir()))
        assert n_img == n_lbl == totals[sp], (sp, n_img, n_lbl, totals[sp])
        assert not any(p.is_symlink() and not p.exists() for p in (DATA / sp).rglob("*"))
    assert totals["train_head"] + totals["val_head"] + totals["test_head"] == 268
    assert totals["train_helmet"] + totals["val_helmet"] + totals["test_helmet"] == 3744
    summary = json.loads((DATA / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["seed"] == SEED
    assert summary["counts"]["excluded_missing_label"] == 3
    assert len(summary["jpx_conversions"]) == 3
    for item in summary["jpx_conversions"]:
        assert (DATA / item["converted_image"]).exists()
        assert Image.open(DATA / "images" / Path(item["source_image"]).name).size == Image.open(DATA / item["converted_image"]).size
    yaml_text = (DATA / "total_final_dataset-20261221.yaml").read_text(encoding="utf-8")
    assert "train: train/images" in yaml_text and "val: val/images" in yaml_text and "test: test/images" in yaml_text
    print("self-check OK:", dict(totals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return
    info = load_info()
    groups = build_groups(info)
    usable = {n: v for n, v in groups.items() if not info[n]["excluded"]}
    g2 = collections.defaultdict(list)
    for n, (gid, _) in usable.items():
        g2[gid].append(n)
    gstats = {g: group_stats(ms, info) for g, ms in g2.items()}
    assign = choose_splits(gstats)
    make_outputs(info, groups, gstats, assign)
    self_check()


if __name__ == "__main__":
    main()
