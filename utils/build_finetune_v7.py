"""Build C-group helm-finetune-v7: full new train + V6 train replay.

Semantic boxes (helmet : bare_head : soft_hat) target: 60% : 22% : 18%
- New data train 954 images kept in full (helmet 2,973, head 214).
- New data head boxes are recorded as semantic bare_head (visual sample check;
  the new dataset has no separate soft-hat semantic annotation).
- V6 train 1,102 images kept in full; semantic counts reconstructed from V6
  manifest + soft_hat labelme JSON; V6 hard-sample head boxes count as bare.
- V6 bare + hat images are repeated once, then selected bare/hat images are
  repeated once more so the combined semantic box ratio hits 60/22/18.
- Validation/test symlink to the same new-data val/test as B group; V6 val is
  not included.

Usage:
  .venv/bin/python utils/build_finetune_v7.py
  .venv/bin/python utils/build_finetune_v7.py --self-check
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NEW = DATA / "helm_finetune_dataset-20261221"
V6 = DATA / "helm-finetune-v6"
SOFT = DATA / "soft_hat"
OUT = DATA / "helm-finetune-v7"
SEED = 20261222
TARGET_RATIOS = {"helmet": 60.0, "bare_head": 22.0, "soft_hat": 18.0}
RATIO_RANGES = {"helmet": (55.0, 65.0), "bare_head": (20.0, 25.0), "soft_hat": (15.0, 20.0)}


def load_soft_counts() -> dict[str, collections.Counter]:
    out = {}
    for p in SOFT.glob("*.json"):
        doc = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = collections.Counter(s["label"] for s in doc["shapes"])
    return out


def load_rows() -> list[dict]:
    soft_counts = load_soft_counts()
    new_man = list(csv.DictReader(open(NEW / "split_manifest.csv", encoding="utf-8")))
    rows = []
    for r in new_man:
        if r["split"] != "train":
            continue
        name = Path(r["image"]).name
        head, helmet = int(r["boxes_head"]), int(r["boxes_helmet"])
        rows.append({
            "image": name, "label": Path(name).stem + ".txt",
            "source_dataset": "helm_finetune_dataset-20261221",
            "source_split": "train",
            "source_image": r["image"], "source_label": r["label"],
            "source_category": "new_20261221",
            "scene": Path(name).stem,
            "semantic_helmet": helmet, "semantic_bare": head, "semantic_hat": 0,
            "head": head, "helmet": helmet,
            "note": "new data train; head counted as bare_head (visual spot check)",
        })
    v6_man = list(csv.DictReader(open(V6 / "manifest.csv", encoding="utf-8")))
    for r in v6_man:
        src = r["source"]
        head, helmet = int(r["head"] or 0), int(r["helmet"] or 0)
        if src == "hat":
            c = soft_counts[r["scene"]]
            bare, hat, sem_hel = c["head"], c["hat"], c["helmet"]
            assert head == bare + hat and helmet == sem_hel, r
        elif src == "bare":
            bare, hat, sem_hel = head, 0, 0
        elif src == "helmet":
            bare, hat, sem_hel = 0, 0, helmet
        elif src == "hard":
            bare, hat, sem_hel = head, 0, helmet
        else:
            raise ValueError(f"unexpected V6 source {src!r}")
        rows.append({
            "image": r["image"], "label": Path(r["image"]).stem + ".txt",
            "source_dataset": "helm-finetune-v6",
            "source_split": "train",
            "source_image": f"images/train/{r['image']}", "source_label": f"labels/train/{Path(r['image']).stem}.txt",
            "source_category": src,
            "scene": r["scene"],
            "semantic_helmet": sem_hel, "semantic_bare": bare, "semantic_hat": hat,
            "head": head, "helmet": helmet,
            "note": "v6 hard head counted as bare_head" if src == "hard" and bare else "",
        })
    return rows


def pick_bare_extra(rows: list[dict], target: int) -> list[dict]:
    cands = sorted([r for r in rows if r["source_category"] == "bare"], key=lambda r: r["image"])
    dp: dict[int, list[int]] = {0: []}
    for idx, r in enumerate(cands):
        add = r["semantic_bare"]
        for s, chosen in sorted(list(dp.items()), reverse=True):
            ns = s + add
            if ns > target:
                continue
            cand = chosen + [idx]
            if ns not in dp or (len(cand), [cands[i]["image"] for i in cand]) < (len(dp[ns]), [cands[i]["image"] for i in dp[ns]]):
                dp[ns] = cand
    assert target in dp, f"cannot form bare repeat target {target}"
    return [cands[i] for i in dp[target]]


def pick_hat_extra(rows: list[dict], target: int) -> list[dict]:
    cands = sorted(
        [r for r in rows if r["source_category"] == "hat"
         and r["semantic_hat"] == 1 and r["semantic_bare"] == 0 and r["semantic_helmet"] == 0],
        key=lambda r: (r["scene"], r["image"]),
    )
    chosen, seen = [], set()
    for r in cands:
        if r["scene"] in seen:
            continue
        chosen.append(r)
        seen.add(r["scene"])
        if len(chosen) == target:
            return chosen
    raise AssertionError(f"not enough distinct hat scenes: {len(chosen)} < {target}")


def out_name(row: dict, repeat_index: int, used: set[str]) -> str:
    p = Path(row["image"])
    if repeat_index == 1:
        name = p.name
    else:
        name = f"{p.stem}_r{repeat_index}{p.suffix}"
    if name in used:
        k = repeat_index
        while name in used:
            k += 1
            name = f"{p.stem}_r{k}{p.suffix}"
    used.add(name)
    return name


def build(force: bool = False) -> None:
    if OUT.exists():
        if not force:
            raise SystemExit(f"{OUT} exists; pass --force to rebuild")
        shutil.rmtree(OUT)
    for sp in ("train", "val", "test"):
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
    # val/test are shared with B group; make them directory symlinks like v6 val.
    for sp in ("val", "test"):
        for kind in ("images", "labels"):
            d = OUT / kind / sp
            shutil.rmtree(d)
            target = NEW / sp / kind
            os.symlink(os.path.relpath(target, d.parent), d)

    base_rows = load_rows()
    assert len([r for r in base_rows if r["source_dataset"] == "helm_finetune_dataset-20261221"]) == 954
    assert len([r for r in base_rows if r["source_dataset"] == "helm-finetune-v6"]) == 1102
    bare_extra = pick_bare_extra(base_rows, 139)
    hat_extra = pick_hat_extra(base_rows, 29)

    entries = []
    for r in base_rows:
        entries.append((r, 1))
    for r in base_rows:
        if r["source_category"] in ("bare", "hat"):
            entries.append((r, 2))
    for r in bare_extra + hat_extra:
        entries.append((r, 3))

    used: set[str] = set()
    manifest = []
    for r, rep in entries:
        name = out_name(r, rep, used)
        if r["source_dataset"] == "helm_finetune_dataset-20261221":
            src_img = NEW / r["source_image"]
            src_lbl = NEW / r["source_label"]
        else:
            src_img = V6 / r["source_image"]
            src_lbl = V6 / r["source_label"]
        dst_img = OUT / "images" / "train" / name
        dst_lbl = OUT / "labels" / "train" / (Path(name).stem + ".txt")
        os.symlink(os.path.relpath(src_img, dst_img.parent), dst_img)
        os.symlink(os.path.relpath(src_lbl, dst_lbl.parent), dst_lbl)
        manifest.append({
            "image": f"images/train/{name}",
            "label": f"labels/train/{Path(name).stem}.txt",
            "source_dataset": r["source_dataset"],
            "source_split": r["source_split"],
            "source_image": (f"helm_finetune_dataset-20261221/{r['source_image']}" if r["source_dataset"] == "helm_finetune_dataset-20261221" else f"helm-finetune-v6/{r['source_image']}"),
            "source_label": (f"helm_finetune_dataset-20261221/{r['source_label']}" if r["source_dataset"] == "helm_finetune_dataset-20261221" else f"helm-finetune-v6/{r['source_label']}"),
            "source_category": r["source_category"],
            "scene": r["scene"],
            "replay_index": rep,
            "semantic_helmet": r["semantic_helmet"],
            "semantic_bare": r["semantic_bare"],
            "semantic_hat": r["semantic_hat"],
            "head": r["head"],
            "helmet": r["helmet"],
            "note": r["note"],
        })

    fields = list(manifest[0])
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest)
    (OUT / "split_dataset_C.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnc: 2\nnames: ['head', 'helmet']\n",
        encoding="utf-8",
    )

    sem = collections.Counter()
    cls = collections.Counter()
    cats = collections.Counter()
    reps = collections.Counter()
    for m in manifest:
        sem["helmet"] += m["semantic_helmet"]
        sem["bare_head"] += m["semantic_bare"]
        sem["soft_hat"] += m["semantic_hat"]
        cls["head"] += m["head"]
        cls["helmet"] += m["helmet"]
        cats[m["source_category"]] += 1
        reps[m["replay_index"]] += 1
    total_sem = sum(sem.values())
    ratios = {k: round(100 * sem[k] / total_sem, 3) for k in ("helmet", "bare_head", "soft_hat")}
    for k, (lo, hi) in RATIO_RANGES.items():
        assert lo <= ratios[k] <= hi, (k, ratios[k], lo, hi)
    assert len(manifest) == len(list((OUT / "images" / "train").iterdir())) == len(list((OUT / "labels" / "train").iterdir()))
    summary = {
        "dataset": "helm-finetune-v7",
        "purpose": "20261222 微调实验 C 组训练数据：新数据 train + V6 train 回放/重复采样",
        "seed": SEED,
        "target_ratios_percent": TARGET_RATIOS,
        "actual_semantic_boxes": dict(sem),
        "actual_semantic_ratios_percent": ratios,
        "target_ratio_ranges_percent": {k: list(v) for k, v in RATIO_RANGES.items()},
        "model_class_boxes": dict(cls),
        "train_images": len(manifest),
        "source_images": dict(cats),
        "replay_index_images": dict(reps),
        "new_train_images": 954,
        "v6_train_images": 1102,
        "extra_repeat_images": len(manifest) - 954 - 1102,
        "extra_repeat_rule": "V6 bare+hat images repeated once (replay_index=2); +22 bare images summing 139 bare boxes and +29 distinct-scene hat images with 1 hat box each (replay_index=3)",
        "new_data_head_semantic": "new data head boxes counted as bare_head after visual spot check; new dataset has no soft-hat semantic labels",
        "v6_semantic_source": "V6 manifest + data/soft_hat JSON; V6 hard head boxes counted as bare_head",
        "val": "directory symlink to helm_finetune_dataset-20261221/val (same as B group)",
        "test": "directory symlink to helm_finetune_dataset-20261221/test (independent test, same as B group)",
        "v6_val": "kept untouched in data/helm-finetune-v6/val; not included in v7 train/val/test",
        "yaml": "split_dataset_C.yaml",
        "manifest": "manifest.csv",
    }
    (OUT / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def self_check() -> None:
    summary = json.loads((OUT / "build_summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(OUT / "manifest.csv", encoding="utf-8")))
    assert len(rows) == summary["train_images"] == 2648
    sem = collections.Counter()
    cls = collections.Counter()
    new_count = 0
    for r in rows:
        p_img, p_lbl = OUT / r["image"], OUT / r["label"]
        assert p_img.exists() and p_lbl.exists(), r["image"]
        assert not (p_img.is_symlink() and not p_img.exists())
        assert p_lbl.is_symlink() and p_lbl.exists()
        sem["helmet"] += int(r["semantic_helmet"])
        sem["bare_head"] += int(r["semantic_bare"])
        sem["soft_hat"] += int(r["semantic_hat"])
        cls["head"] += int(r["head"])
        cls["helmet"] += int(r["helmet"])
        if r["source_dataset"] == "helm_finetune_dataset-20261221":
            assert r["replay_index"] == "1"
            new_count += 1
    assert new_count == 954 and len({r["image"] for r in rows}) == 2648
    assert len(list((OUT / "images" / "train").iterdir())) == 2648
    assert len(list((OUT / "labels" / "train").iterdir())) == 2648
    assert len(list((OUT / "images" / "val").iterdir())) == 119
    assert len(list((OUT / "images" / "test").iterdir())) == 120
    total = sum(sem.values())
    ratios = {k: 100 * sem[k] / total for k in ("helmet", "bare_head", "soft_hat")}
    for k, (lo, hi) in RATIO_RANGES.items():
        assert lo <= ratios[k] <= hi, (k, ratios[k])
    assert dict(sem) == summary["actual_semantic_boxes"]
    assert dict(cls) == summary["model_class_boxes"]
    yaml_text = (OUT / "split_dataset_C.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text and "val: images/val" in yaml_text and "test: images/test" in yaml_text
    # V6 val must not enter v7.
    v6_val_sources = {str(p.resolve()) for p in (V6 / "images" / "val").glob("*")}
    for r in rows:
        if r["source_dataset"] == "helm-finetune-v6":
            assert str((V6 / r["source_image"]).resolve()) not in v6_val_sources
    print("self-check OK:", {"train": len(rows), "semantic": dict(sem), "ratios": {k: round(v, 2) for k, v in ratios.items()}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        self_check()
    else:
        build(args.force)
        self_check()


if __name__ == "__main__":
    main()
