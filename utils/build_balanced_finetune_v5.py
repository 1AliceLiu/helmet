"""Build the v5 balanced fine-tune dataset.

Target:
  core groups bare head : soft_hat : helmet = 930 : 930 : 930 boxes,
  plus the previous 56-image head-rich set (368 head / 171 helmet boxes).
  The model still outputs only head/helmet; soft_hat labels are merged into head.

Sources / rules:
  - head-rich: the previous v4 11-scene, 56-image set, kept as an add-on.
    It contains duplicate original/gray copies by construction.
  - mixed: 220 unique scenes from data/helm/labels/train containing both head
    and helmet. Per-image head/helmet ratio is kept in 0.85-1.18, and the
    selected aggregate is 552 head / 551 helmet boxes. One 3:2:2:3 color
    variant per scene, so no duplicate scenes.
  - soft_hat: v4's deduped 167 train photos, 3 variants/photo,
    3:2:2:3 gray:local:full:original.
  - helmet: 200 pure-helmet images. gray/local/original from v4 train with
    helmet box purity >= 90%; full from data/helm-data-aug/images/train,
    keeping real whole-image color variants only. Base IDs occurring in
    data/helm valid/test are rejected (that folder contains leaked copies).
  - val: symlinked to data/helm-softhat-v4/{images,labels}/val (untouched originals).

Usage:
  .venv/bin/python utils/build_balanced_finetune_v5.py --self-check
  .venv/bin/python utils/build_balanced_finetune_v5.py --force
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V4 = ROOT / "data" / "helm-softhat-v4"
OLD = ROOT / "data" / "helm"
AUG = ROOT / "data" / "helm-data-aug"
SOFT = ROOT / "data" / "soft_hat"
OUT = ROOT / "data" / "helm-finetune-v5"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_soft_hat_finetune_v4 import (  # noqa: E402
    aug_full_color,
    aug_gray,
    aug_local_dome,
    boxes_from_doc,
    bucket_plan,
    dedup_sense,
    label_boxes,
    native_min_box_h,
    read_img,
    save_jpg,
    split_kept,
    yolo_lines,
)

BUCKETS = ("gray", "local", "full", "original")
BUCKET_WEIGHTS = {"gray": 3, "local": 2, "full": 2, "original": 3}
PURITY = 0.90
HEAD_MIN = 3
HEAD_FRAC = 0.50
HEAD_RICH_HEAD_BOXES = 368
MIXED_RATIO = (0.85, 1.18)
FULL_SCAN_LIMIT = 80
NAME_RE = re.compile(
    r"^(?P<base>.+?)_(?P<cat>gray_degraded|original|gray|local|full)(?:_\d+)?$"
)


def read_counts(label_path: Path) -> Counter:
    counts: Counter = Counter()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            counts[int(line.split()[0])] += 1
    return counts


def yolo_boxes(label_path: Path, width: int, height: int) -> list[list[float]]:
    return label_boxes(label_path, width, height)


def v4_meta(stem: str) -> tuple[str, str, str]:
    """Return source, base id and color bucket for a v4 train filename."""
    if stem.startswith("softv4"):
        source = "soft"
    elif "site" in stem:
        source = "site"
    else:
        source = "helm"

    match = NAME_RE.match(stem)
    if match:
        base, bucket = match.group("base"), match.group("cat")
    else:
        base, bucket = stem, "original"
    if bucket == "gray_degraded":
        bucket = "gray"
    return source, base, bucket


def scene_id(source: str, base: str) -> str:
    if source == "soft":
        return base
    for prefix in ("helmv4_helm_", "helmv4_site_site_", "helmv4_site_"):
        if base.startswith(prefix):
            return base[len(prefix):]
    return base


def load_v4() -> list[dict]:
    rows = []
    for label_path in sorted((V4 / "labels" / "train").glob("*.txt")):
        stem = label_path.stem
        source, base, bucket = v4_meta(stem)
        image_path = next((V4 / "images" / "train").glob(f"{stem}.*"))
        counts = read_counts(label_path)
        if not counts:
            continue
        rows.append({
            "stem": stem,
            "source": source,
            "base": base,
            "scene": scene_id(source, base),
            "bucket": bucket,
            "image": image_path,
            "label": label_path,
            "head": counts[0],
            "helmet": counts[1],
        })
    return rows


def val_scenes() -> set[str]:
    return {
        p.stem for p in (OLD / "images" / "valid").glob("*.jpg")
    } | {
        p.stem for p in (OLD / "images" / "test").glob("*.jpg")
    }


def head_pool(rows: list[dict], excluded: set[str]) -> list[dict]:
    seen = {}
    for row in rows:
        if row["source"] == "soft" or row["scene"] in excluded:
            continue
        total = row["head"] + row["helmet"]
        if row["head"] >= HEAD_MIN and row["head"] / max(total, 1) >= HEAD_FRAC:
            seen.setdefault(row["scene"], row)
    return [seen[k] for k in sorted(seen)]


def solve_copy_counts(heads: dict[str, int], target: int) -> dict[str, int]:
    """Choose 4-6 copies per scene so the head-box sum is exact and balanced."""
    scenes = sorted(heads)
    suffix_max = [0] * (len(scenes) + 1)
    for i in range(len(scenes) - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + heads[scenes[i]] * 6
    best: tuple[tuple[int, int, int], tuple[int, ...]] | None = None
    counts: list[int] = []

    def visit(index: int, total: int) -> None:
        nonlocal best
        if total > target or total + suffix_max[index] < target:
            return
        if index == len(scenes):
            if total != target:
                return
            key = (sum(counts), max(counts), sum(c * c for c in counts))
            if best is None or key < best[0]:
                best = (key, tuple(counts))
            return
        for count in range(4, 7):
            counts.append(count)
            visit(index + 1, total + heads[scenes[index]] * count)
            counts.pop()

    visit(0, 0)
    if best is None:
        raise RuntimeError(f"cannot hit head target {target}; heads={heads}")
    return dict(zip(scenes, best[1]))


def mixed_candidates(excluded: set[str]) -> list[dict]:
    out = []
    lo, hi = MIXED_RATIO
    for label_path in sorted((OLD / "labels" / "train").glob("*.txt")):
        scene = label_path.stem
        if scene in excluded:
            continue
        counts = read_counts(label_path)
        head, helmet = counts[0], counts[1]
        if head <= 0 or helmet <= 0 or not lo <= head / helmet <= hi:
            continue
        image_path = OLD / "images" / "train" / f"{scene}.jpg"
        if not image_path.exists():
            continue
        out.append({
            "stem": scene,
            "source": "mixed",
            "base": scene,
            "scene": scene,
            "bucket": "original",
            "image": image_path,
            "label": label_path,
            "head": head,
            "helmet": helmet,
        })
    return out


def helmet_v4_pools(rows: list[dict], excluded: set[str]) -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = {b: [] for b in ("gray", "local", "original")}
    seen: dict[str, set[str]] = {b: set() for b in pools}
    for row in rows:
        if row["source"] == "soft" or row["scene"] in excluded:
            continue
        if row["bucket"] not in pools or row["head"] != 0:
            continue
        total = row["head"] + row["helmet"]
        if row["helmet"] <= 0 or row["helmet"] / total < PURITY:
            continue
        if row["scene"] in seen[row["bucket"]]:
            continue
        seen[row["bucket"]].add(row["scene"])
        pools[row["bucket"]].append(row)
    return pools


def full_candidates(excluded: set[str], seed: int) -> list[dict]:
    """Pick whole-image color variants from helm-data-aug, one per base scene."""
    train_bases = {
        p.stem for p in (OLD / "images" / "train").glob("*.jpg")
    }
    blocked = val_scenes() | excluded
    image_dir = AUG / "images" / "train"
    label_dir = AUG / "labels" / "train"

    by_base: dict[str, list[Path]] = defaultdict(list)
    for path in image_dir.glob("*_aug*.jpg"):
        match = re.match(r"^(helm_\d+)_aug\d+_\d+$", path.stem)
        if match:
            by_base[match.group(1)].append(path)

    bases = sorted(b for b in by_base if b in train_bases and b not in blocked)
    random.Random(seed).shuffle(bases)
    out: list[dict] = []
    for base in bases:
        original_path = image_dir / f"{base}.jpg"
        label_path = label_dir / f"{base}.txt"
        if not original_path.exists() or not label_path.exists():
            continue
        counts = read_counts(label_path)
        if counts[0] or not counts[1]:
            continue
        original = read_img(original_path)
        height, width = original.shape[:2]
        boxes = yolo_boxes(label_path, width, height)
        mask = np.zeros((height, width), np.uint8)
        for x1, y1, x2, y2 in boxes:
            mask[max(0, int(y1)):min(height, int(y2)),
                 max(0, int(x1)):min(width, int(x2))] = 1
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0

        chosen = None
        for aug_path in by_base[base]:
            aug_label = label_dir / f"{aug_path.stem}.txt"
            if not aug_label.exists():
                continue
            aug_counts = read_counts(aug_label)
            if aug_counts[0] or not aug_counts[1]:
                continue
            aug = read_img(aug_path)
            if aug.shape != original.shape:
                continue
            diff = np.max(cv2.absdiff(original, aug), axis=2)
            changed = (diff > 10)
            outside = (changed & ~mask).mean()
            spread = float(np.mean(np.max(aug, axis=2) - np.min(aug, axis=2)))
            # High-confidence whole-image color change; local dome changes stay small.
            if changed.mean() >= 0.50 and outside >= 0.50 and spread > 10:
                chosen = {
                    "stem": aug_path.stem,
                    "source": "aug",
                    "base": base,
                    "scene": base,
                    "bucket": "full",
                    "image": aug_path,
                    "label": aug_label,
                    "head": aug_counts[0],
                    "helmet": aug_counts[1],
                }
                break
        if chosen:
            out.append(chosen)
        if len(out) >= FULL_SCAN_LIMIT:
            break
    return out


def assign_categories(
    slots: list[tuple[str, int]],
    counts: dict[str, int],
    local_ok: dict[str, bool],
    rng: random.Random,
) -> dict[tuple[str, int], str]:
    categories = [b for b in BUCKETS for _ in range(counts[b])]
    rng.shuffle(categories)
    slots = slots[:]
    rng.shuffle(slots)
    assigned = dict(zip(slots, categories))
    # Keep exact bucket counts but move local away from bases without a large box.
    for slot, category in list(assigned.items()):
        if category != "local" or local_ok.get(slot[0], False):
            continue
        for other, other_cat in assigned.items():
            if other_cat != "local" and local_ok.get(other[0], False):
                assigned[slot], assigned[other] = other_cat, "local"
                break
        else:
            raise RuntimeError(f"no local-capable slot for {slot[0]}")
    return assigned


def subset_choices(items: list[dict], k: int, field: str = "helmet") -> dict[int, list[dict]]:
    """All achievable box sums when choosing exactly k items (one choice per sum)."""
    dp: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {(0, 0): None}
    for index, item in enumerate(items):
        boxes = item[field]
        for (count, total), _ in list(dp.items()):
            if count >= k:
                continue
            state = (count + 1, total + boxes)
            if state not in dp:
                dp[state] = ((count, total), index)

    out: dict[int, list[dict]] = {}
    for (count, total) in dp:
        if count != k:
            continue
        chosen = []
        state = (count, total)
        while state != (0, 0):
            parent, index = dp[state]
            chosen.append(items[index])
            state = parent
        out[total] = chosen
    return out


def choose_pure(
    pools: dict[str, list[dict]],
    counts: dict[str, int],
    target: int,
) -> tuple[dict[str, list[dict]], int]:
    choices = {b: subset_choices(pools[b], counts[b]) for b in BUCKETS}
    best = None
    for gray_sum, gray_sel in choices["gray"].items():
        for local_sum, local_sel in choices["local"].items():
            for full_sum, full_sel in choices["full"].items():
                need = target - gray_sum - local_sum - full_sum
                original_sel = choices["original"].get(need)
                if original_sel is not None:
                    return {
                        "gray": gray_sel,
                        "local": local_sel,
                        "full": full_sel,
                        "original": original_sel,
                    }, target
                if best is None or abs(need - min(choices["original"])) < best[0]:
                    nearest = min(choices["original"], key=lambda s: abs(s - need))
                    best = (abs(nearest - need), nearest, gray_sel, local_sel, full_sel)
    if best is None:
        raise RuntimeError("cannot build pure-helmet selection")
    diff, nearest, gray_sel, local_sel, full_sel = best
    if diff > 2:
        raise RuntimeError(f"pure helmet target {target} misses by {diff} boxes")
    return {
        "gray": gray_sel,
        "local": local_sel,
        "full": full_sel,
        "original": choices["original"][nearest],
    }, target - diff


def copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def write_label(dst: Path, lines: list[str]) -> None:
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def assign_soft_categories(
    items: list[dict],
    counts: dict[str, int],
    local_ok: dict[str, bool],
    rng: random.Random,
) -> dict[tuple[str, int], str]:
    """Give every soft scene 3 distinct color buckets, so no image is duplicated."""
    bases = [item["scene"] for item in items]
    if len(bases) != len(set(bases)) or sum(counts.values()) != len(bases) * 3:
        raise RuntimeError("soft assignment expects 3 unique slots per scene")
    eligible = [b for b in bases if local_ok[b]]
    if len(eligible) < counts["local"]:
        raise RuntimeError("not enough local-capable soft scenes")
    local_bases = set(rng.sample(eligible, counts["local"]))
    rest = [b for b in bases if b not in local_bases]

    # Bases not assigned local get gray/full/original. The others omit one of them.
    omitters = list(local_bases)
    rng.shuffle(omitters)
    omit: dict[str, str] = {}
    for bucket in ("gray", "full", "original"):
        take = len(bases) - counts[bucket]
        for base in omitters[:take]:
            omit[base] = bucket
        omitters = omitters[take:]
    for base in rest:
        omit[base] = "local"
    if len(omit) != len(bases) or set(omit.values()) != {"local", "gray", "full", "original"}:
        raise RuntimeError("bad soft omit plan")

    assigned = {}
    for base in bases:
        buckets = [b for b in BUCKETS if b != omit[base]]
        rng.shuffle(buckets)
        for index, bucket in enumerate(buckets):
            assigned[(base, index)] = bucket
    return assigned


def render_group(
    kind: str,
    items: list[dict],
    assigned: dict[tuple[str, int], str],
    out: Path,
    seed: int,
    imgsz: int,
    min_box_h: float,
    jitter: float,
) -> list[dict]:
    manifest = []
    seen: Counter = Counter()
    for item in items:
        scene = item["scene"]
        for copy_index in range(item["copies"]):
            bucket = assigned[(scene, copy_index)]
            image = read_img(item["image"])
            boxes = item.get("boxes") or yolo_boxes(
                item["label"], image.shape[1], image.shape[0]
            )
            min_h = native_min_box_h(min_box_h, image.shape[0], image.shape[1], imgsz)
            local_ok = any(
                (x2 - x1) >= 8 and (y2 - y1) >= 8 and (y2 - y1) >= min_h
                for x1, y1, x2, y2 in boxes
            )
            if bucket == "local" and not local_ok:
                raise RuntimeError(f"local bucket not renderable: {scene}")
            rng = random.Random(f"{seed}:{kind}:{scene}:{bucket}:{copy_index}")
            if bucket == "original":
                rendered = image
            elif bucket == "gray":
                rendered = aug_gray(image, boxes, rng)
            elif bucket == "local":
                rendered = aug_local_dome(
                    image, boxes, rng, min_box_h=min_h, jitter=jitter
                )
            else:
                rendered = aug_full_color(image, boxes, rng)

            key = (kind, scene, bucket)
            n = seen[key]
            seen[key] += 1
            stem = f"{kind}_{scene}_{bucket}" + ("" if n == 0 else f"_{n}")
            image_path = out / "images" / "train" / f"{stem}.jpg"
            label_path = out / "labels" / "train" / f"{stem}.txt"
            if bucket == "original":
                copy_image(item["image"], image_path)
            else:
                save_jpg(image_path, rendered)
            if kind == "soft":
                write_label(label_path, item["lines"])
            else:
                copy_image(item["label"], label_path)
            manifest.append({
                "image": f"{stem}.jpg",
                "source": kind,
                "scene": scene,
                "bucket": bucket,
                "head": item["head"],
                "helmet": item["helmet"],
            })
    return manifest


def self_check() -> None:
    assert sum(BUCKET_WEIGHTS.values()) == 10
    plan = Counter(bucket_plan(334, BUCKET_WEIGHTS, random.Random(0)))
    assert (plan["gray"], plan["local"], plan["full"], plan["original"]) == (100, 67, 67, 100), plan
    plan = Counter(bucket_plan(501, BUCKET_WEIGHTS, random.Random(0)))
    assert (plan["gray"], plan["local"], plan["full"], plan["original"]) == (150, 100, 100, 151), plan
    assert solve_copy_counts({"a": 3, "b": 5}, 40) == {"a": 5, "b": 5}
    items = [{"helmet": i} for i in range(1, 8)]
    choices = subset_choices(items, 3)
    assert 6 in choices and 18 in choices
    head_choices = subset_choices([{"head": i} for i in range(1, 8)], 3, field="head")
    assert 6 in head_choices and 18 in head_choices
    for n in (100, 200, 220):
        counts = {b: int(round(n * w / 10)) for b, w in BUCKET_WEIGHTS.items()}
        counts["gray"] += n - sum(counts.values())
        assert sum(counts.values()) == n
        assert (counts["gray"], counts["local"], counts["full"], counts["original"]) == (
            n * 3 // 10, n * 2 // 10, n * 2 // 10, n * 3 // 10
        )
    print("self-check ok")


def build(args) -> None:
    out = Path(args.out).resolve()
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to rebuild")
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    rows = load_v4()

    # soft_hat: exact same group split as v4, 3 augmented variants per train photo.
    soft_all = dedup_sense(sorted(SOFT.glob("*.json")))
    soft_train, _soft_val, val_groups = split_kept(soft_all)
    soft_docs = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(soft_train)
    }
    soft_boxes = Counter()
    soft_items = []
    for stem, doc in soft_docs.items():
        counts = Counter(s["label"] for s in doc["shapes"])
        soft_boxes.update(counts)
        image_path = SOFT / f"{stem}.jpg"
        label_path = SOFT / f"{stem}.txt"
        boxes = boxes_from_doc(doc)
        # Use a temp label only for per-bucket local eligibility; labels are written from JSON.
        image = read_img(image_path)
        width, height = image.shape[1], image.shape[0]
        lines = yolo_lines(doc)
        item = {
            "stem": stem,
            "scene": stem,
            "image": image_path,
            "label": label_path,
            "head": counts["hat"] + counts["head"],
            "helmet": counts["helmet"],
            "lines": lines,
            "boxes": boxes,
            "width": width,
            "height": height,
            "copies": args.soft_copies,
        }
        soft_items.append(item)

    target = soft_boxes["hat"] * args.soft_copies
    soft_bare_head = soft_boxes["head"] * args.soft_copies
    soft_helmet = soft_boxes["helmet"] * args.soft_copies
    if target <= 0:
        raise SystemExit("empty soft_hat target")

    # head-rich: the previous 56-image set, 11 scenes, 368 head / 171 helmet.
    head_excluded = val_scenes() | {item["scene"] for item in soft_items}
    head_rows = head_pool(rows, head_excluded)
    head_scene_boxes = {
        row["scene"]: (row["head"], row["helmet"]) for row in head_rows
    }
    head_copies = solve_copy_counts(
        {s: v[0] for s, v in head_scene_boxes.items()}, HEAD_RICH_HEAD_BOXES
    )
    head_items = []
    for scene, (head, helmet) in sorted(head_scene_boxes.items()):
        head_items.append({
            "stem": scene,
            "scene": scene,
            "image": OLD / "images" / "train" / f"{scene}.jpg",
            "label": OLD / "labels" / "train" / f"{scene}.txt",
            "head": head,
            "helmet": helmet,
            "copies": head_copies[scene],
        })
    head_helmet = sum(v[1] * head_copies[s] for s, v in head_scene_boxes.items())

    # mixed scenes: unique head+helmet images, near 1:1, one variant per scene.
    mixed_excluded = (
        val_scenes()
        | {item["scene"] for item in soft_items}
        | set(head_scene_boxes)
    )
    mixed_all = mixed_candidates(mixed_excluded)
    if len(mixed_all) < args.mixed_images:
        raise SystemExit(f"too few mixed scenes: {len(mixed_all)}")
    mixed_target_head = target - soft_bare_head
    mixed_choices = subset_choices(mixed_all, args.mixed_images, field="head")
    if mixed_target_head not in mixed_choices:
        raise SystemExit(f"cannot hit mixed head target {mixed_target_head}")
    mixed_items = [row | {"copies": 1} for row in mixed_choices[mixed_target_head]]
    mixed_helmet = sum(row["helmet"] for row in mixed_items)
    if abs(mixed_helmet - mixed_target_head) > 2:
        raise SystemExit(
            f"mixed head/helmet imbalance: {mixed_target_head} vs {mixed_helmet}"
        )

    # pure helmet: full from helm-data-aug, other buckets from v4, unique scenes.
    used_scenes = (
        {item["scene"] for item in soft_items}
        | {item["scene"] for item in head_items}
        | {item["scene"] for item in mixed_items}
        | val_scenes()
    )
    full_pool = full_candidates(used_scenes, args.seed)
    if len(full_pool) < 20:
        raise SystemExit(f"too few full-color helmet scenes: {len(full_pool)}")
    used_scenes |= {item["scene"] for item in full_pool}
    v4_pools = helmet_v4_pools(rows, used_scenes)
    pools = {**v4_pools, "full": full_pool}
    pure_target = target - soft_helmet - mixed_helmet
    pure_counts = {
        b: int(round(args.helmet_images * BUCKET_WEIGHTS[b] / sum(BUCKET_WEIGHTS.values())))
        for b in BUCKETS
    }
    # Keep the requested image count after rounding.
    pure_counts["gray"] += args.helmet_images - sum(pure_counts.values())
    for bucket, count in pure_counts.items():
        if len(pools[bucket]) < count:
            raise SystemExit(f"not enough {bucket} helmet scenes: {len(pools[bucket])} < {count}")
    pure_sel, pure_boxes = choose_pure(pools, pure_counts, pure_target)
    pure_items = [row | {"copies": 1} for b in BUCKETS for row in pure_sel[b]]

    # Bucket plans for generated groups.
    soft_slots = [(item["scene"], i) for item in soft_items for i in range(item["copies"])]
    soft_local_ok = {}
    for item in soft_items:
        min_h = native_min_box_h(args.min_box_h, item["height"], item["width"], args.imgsz)
        soft_local_ok[item["scene"]] = any(
            (x2 - x1) >= 8 and (y2 - y1) >= 8 and (y2 - y1) >= min_h
            for x1, y1, x2, y2 in item["boxes"]
        )
    soft_counts = dict(Counter(bucket_plan(len(soft_slots), BUCKET_WEIGHTS, rng)))
    soft_assigned = assign_soft_categories(soft_items, soft_counts, soft_local_ok, rng)

    head_slots = [(item["scene"], i) for item in head_items for i in range(item["copies"])]
    head_local_ok = {}
    for item in head_items:
        image = read_img(item["image"])
        min_h = native_min_box_h(args.min_box_h, image.shape[0], image.shape[1], args.imgsz)
        boxes = yolo_boxes(item["label"], image.shape[1], image.shape[0])
        head_local_ok[item["scene"]] = any(
            (x2 - x1) >= 8 and (y2 - y1) >= 8 and (y2 - y1) >= min_h
            for x1, y1, x2, y2 in boxes
        )
    head_counts = dict(Counter(bucket_plan(len(head_slots), BUCKET_WEIGHTS, rng)))
    head_assigned = assign_categories(head_slots, head_counts, head_local_ok, rng)

    mixed_slots = [(item["scene"], 0) for item in mixed_items]
    mixed_local_ok = {}
    for item in mixed_items:
        image = read_img(item["image"])
        min_h = native_min_box_h(args.min_box_h, image.shape[0], image.shape[1], args.imgsz)
        boxes = yolo_boxes(item["label"], image.shape[1], image.shape[0])
        mixed_local_ok[item["scene"]] = any(
            (x2 - x1) >= 8 and (y2 - y1) >= 8 and (y2 - y1) >= min_h
            for x1, y1, x2, y2 in boxes
        )
    mixed_counts = dict(Counter(bucket_plan(len(mixed_slots), BUCKET_WEIGHTS, rng)))
    mixed_assigned = assign_categories(mixed_slots, mixed_counts, mixed_local_ok, rng)

    manifest = []
    manifest += render_group(
        "soft", soft_items, soft_assigned, out,
        args.seed, args.imgsz, args.min_box_h, args.jitter,
    )
    manifest += render_group(
        "headrich", head_items, head_assigned, out,
        args.seed, args.imgsz, args.min_box_h, args.jitter,
    )
    manifest += render_group(
        "mixed", mixed_items, mixed_assigned, out,
        args.seed, args.imgsz, args.min_box_h, args.jitter,
    )
    # Pure helmet images are already final; copy them without re-encoding.
    for item in pure_items:
        stem = f"helm_{item['scene']}_{item['bucket']}"
        image_path = out / "images" / "train" / f"{stem}.jpg"
        label_path = out / "labels" / "train" / f"{stem}.txt"
        copy_image(item["image"], image_path)
        copy_image(item["label"], label_path)
        manifest.append({
            "image": f"{stem}.jpg",
            "source": "helmet",
            "scene": item["scene"],
            "bucket": item["bucket"],
            "head": item["head"],
            "helmet": item["helmet"],
        })

    # Reuse the untouched v4 validation set.
    for kind in ("images", "labels"):
        dst = out / kind / "val"
        if dst.exists():
            shutil.rmtree(dst)
        dst.symlink_to((V4 / kind / "val").resolve(), target_is_directory=True)

    (out / "helm.yaml").write_text(
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "nc: 2\n"
        "names: ['head', 'helmet']\n",
        encoding="utf-8",
    )

    # Final audit from the written labels.
    final = Counter()
    bucket_boxes = Counter()
    source_images = Counter()
    source_boxes = Counter()
    for row in manifest:
        label_path = out / "labels" / "train" / row["image"].replace(".jpg", ".txt")
        counts = read_counts(label_path)
        final[0] += counts[0]
        final[1] += counts[1]
        bucket_boxes[(row["bucket"], 0)] += counts[0]
        bucket_boxes[(row["bucket"], 1)] += counts[1]
        source_images[row["source"]] += 1
        source_boxes[row["source"]] += counts[0] + counts[1]

    semantic = {
        "head": sum(read_counts(out / "labels" / "train" / m["image"].replace(".jpg", ".txt"))[0]
                     for m in manifest if m["source"] in ("headrich", "mixed", "soft"))
                - soft_boxes["hat"] * args.soft_copies,
        "soft_hat": soft_boxes["hat"] * args.soft_copies,
        "helmet": final[1],
    }
    # head semantic above is (all class-0) - (soft_hat boxes); it equals bare head only.
    assert semantic["head"] == target + HEAD_RICH_HEAD_BOXES, semantic
    assert semantic["soft_hat"] == target, semantic
    assert semantic["helmet"] == target + head_helmet, semantic
    assert len(manifest) == len(list((out / "images" / "train").glob("*.jpg")))
    assert len(manifest) == len(list((out / "labels" / "train").glob("*.txt")))

    report = {
        "core_target_per_semantic_group": target,
        "semantic_boxes": semantic,
        "model_class_boxes": {"head": final[0], "helmet": final[1]},
        "train_images": len(manifest),
        "train_scenes": len({m["scene"] for m in manifest}),
        "source_images": dict(source_images),
        "source_boxes": dict(source_boxes),
        "bucket_images": dict(Counter(m["bucket"] for m in manifest)),
        "bucket_boxes": {
            b: {"head": bucket_boxes[(b, 0)], "helmet": bucket_boxes[(b, 1)]}
            for b in BUCKETS
        },
        "soft_hat": {
            "train_photos": len(soft_items),
            "copies_per_photo": args.soft_copies,
            "boxes_per_copy": {
                "hat": soft_boxes["hat"], "head": soft_boxes["head"],
                "helmet": soft_boxes["helmet"],
            },
            "val_groups": sorted(val_groups),
        },
        "head_rich": {
            "scenes": len(head_items),
            "images": len(head_slots),
            "copies": {s: head_copies[s] for s in sorted(head_copies)},
            "head_boxes": HEAD_RICH_HEAD_BOXES,
            "helmet_boxes": head_helmet,
            "buckets": dict(Counter(head_assigned.values())),
            "note": "previous 56-image set; original/gray copies include duplicates",
        },
        "mixed": {
            "scenes": len(mixed_items),
            "head_boxes": mixed_target_head,
            "helmet_boxes": mixed_helmet,
            "box_ratio": f"{mixed_target_head / max(mixed_helmet, 1):.3f}",
            "filter": f"both classes, head/helmet in {MIXED_RATIO}",
            "buckets": dict(Counter(mixed_assigned.values())),
        },
        "helmet_pure": {
            "filter": f"non-soft v4, helmet purity>={PURITY}, head boxes=0",
            "target_images": args.helmet_images,
            "target_boxes": pure_target,
            "actual_boxes": pure_boxes,
            "counts": pure_counts,
            "full_source": "data/helm-data-aug/images/train",
            "full_candidates": len(full_pool),
            "full_rule": "whole-image color change >=50% pixels, outside boxes >=50%, non-gray",
        },
        "val": "symlink to data/helm-softhat-v4/{images,labels}/val",
        "seed": args.seed,
        "imgsz": args.imgsz,
        "min_box_h_px_at_model": args.min_box_h,
        "jitter": args.jitter,
    }
    (out / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "source", "scene", "bucket", "head", "helmet"])
        writer.writeheader()
        writer.writerows(manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"dataset: {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--min-box-h", type=float, default=60.0)
    parser.add_argument("--jitter", type=float, default=0.2)
    parser.add_argument("--soft-copies", type=int, default=3)
    parser.add_argument("--mixed-images", type=int, default=220)
    parser.add_argument("--helmet-images", type=int, default=200)
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    build(args)


if __name__ == "__main__":
    main()
