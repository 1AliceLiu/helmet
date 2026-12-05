"""Build the v6 5:2:2 dataset.

Semantic boxes:
  helmet : bare head : hat = 1850 : 740 : 740   (total 3330)
The model still has 2 classes: head = bare head + hat, helmet.
So model-class boxes are head : helmet = 1480 : 1850.

Sources / rules:
  - helmet: existing pure-helmet images from data/helm-data-aug/images/train.
    They are classified into gray/local/full/original by comparing each aug
    image with its base; no helmet image is regenerated. Old valid/test bases
    are rejected.
  - bare head: pure-head images from data/helm/labels/train,
    3:2:2:3 color variants generated.
  - hat: data/soft_hat train split; 2 copies per base plus extra copies to
    reach 740 hat boxes; 3:2:2:3 across all hat images.
  - hat/bare base scenes appear in at most one color bucket. Helmet keeps the
    existing helm-data-aug variants, so a base may appear in several buckets.
  - val: symlink to data/helm-softhat-v4/{images,labels}/val.

Usage:
  .venv/bin/python utils/build_522_finetune_v6.py --self-check
  .venv/bin/python utils/build_522_finetune_v6.py --force
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_balanced_finetune_v5 as v5  # noqa: E402

OUT = ROOT / "data" / "helm-finetune-v6"
TOTAL_BOXES = 3330
TARGET = {"helmet": 1850, "bare": 740, "hat": 740}
BARE_IMAGES = 200
HELMET_BUCKET_COUNTS = {"gray": 150, "local": 100, "full": 100, "original": 150}
HELMET_NEED = {"gray": 450, "local": 300, "full": 300, "original": 450}
GRAY_CLEAR = 2.0
GRAY_DEAD = 4.0
LOCAL_OUTSIDE_CLEAR = 0.01
LOCAL_OUTSIDE_DEAD = 0.05
FULL_OUTSIDE_CLEAR = 0.40
FULL_GLOBAL_CLEAR = 0.50
HAT_EXTRA_BOXES = TARGET["hat"] - 620  # all 167 soft bases with 2 copies give 620


class Edge:
    __slots__ = ("to", "rev", "cap")

    def __init__(self, to: int, rev: int, cap: int):
        self.to = to
        self.rev = rev
        self.cap = cap


class Dinic:
    def __init__(self, n: int):
        self.g: list[list[Edge]] = [[] for _ in range(n)]

    def add(self, fr: int, to: int, cap: int) -> None:
        self.g[fr].append(Edge(to, len(self.g[to]), cap))
        self.g[to].append(Edge(fr, len(self.g[fr]) - 1, 0))

    def flow(self, source: int, sink: int) -> int:
        total = 0
        n = len(self.g)
        while True:
            level = [-1] * n
            level[source] = 0
            queue = [source]
            for node in queue:
                for edge in self.g[node]:
                    if edge.cap and level[edge.to] < 0:
                        level[edge.to] = level[node] + 1
                        queue.append(edge.to)
            if level[sink] < 0:
                return total
            it = [0] * n

            def dfs(node: int, limit: int) -> int:
                if node == sink:
                    return limit
                while it[node] < len(self.g[node]):
                    edge = self.g[node][it[node]]
                    if edge.cap and level[edge.to] == level[node] + 1:
                        pushed = dfs(edge.to, min(limit, edge.cap))
                        if pushed:
                            edge.cap -= pushed
                            self.g[edge.to][edge.rev].cap += pushed
                            return pushed
                    it[node] += 1
                return 0

            while True:
                pushed = dfs(source, 10**9)
                if not pushed:
                    break
                total += pushed


def assign_categories(
    copies: dict[str, int],
    counts: dict[str, int],
    local_ok: dict[str, bool],
    rng: random.Random,
) -> dict[str, list[str]]:
    """Assign whole bucket counts with at most one of each bucket per scene."""
    scenes = sorted(copies)
    source = 0
    base_start = 1
    cat_start = base_start + len(scenes)
    sink = cat_start + len(v5.BUCKETS)
    graph = Dinic(sink + 1)
    for index, scene in enumerate(scenes):
        base = base_start + index
        graph.add(source, base, copies[scene])
        for cat_index, bucket in enumerate(v5.BUCKETS):
            if bucket == "local" and not local_ok[scene]:
                continue
            graph.add(base, cat_start + cat_index, 1)
    for index, bucket in enumerate(v5.BUCKETS):
        graph.add(cat_start + index, sink, counts[bucket])

    total = sum(copies.values())
    if sum(counts.values()) != total or graph.flow(source, sink) != total:
        raise RuntimeError(f"bucket assignment infeasible: copies={total}, counts={counts}")

    assigned: dict[str, list[str]] = {}
    for index, scene in enumerate(scenes):
        base = base_start + index
        buckets = []
        for edge in graph.g[base]:
            if cat_start <= edge.to < cat_start + len(v5.BUCKETS) and edge.cap == 0:
                buckets.append(v5.BUCKETS[edge.to - cat_start])
        if len(buckets) != copies[scene]:
            raise RuntimeError(f"bad bucket assignment for {scene}: {buckets}")
        rng.shuffle(buckets)
        assigned[scene] = buckets
    return assigned


def select_exact(items: list[dict], n: int, target: int, field: str, seed: int) -> list[dict]:
    """Pick exactly n items whose field sums to target, using local swaps."""
    rng = random.Random(seed)
    items = list(items)
    if len(items) < n:
        raise RuntimeError(f"not enough items: {len(items)} < {n}")
    for _ in range(100):
        rng.shuffle(items)
        selected, rest = items[:n], items[n:]
        total = sum(item[field] for item in selected)
        for _ in range(20000):
            if total == target:
                return selected
            diff = target - total
            by_value: dict[int, list[int]] = defaultdict(list)
            for index, item in enumerate(rest):
                by_value[item[field]].append(index)

            swapped = False
            for index, item in enumerate(selected):
                candidates = by_value.get(item[field] + diff)
                if candidates:
                    other = candidates.pop()
                    selected[index], rest[other] = rest[other], selected[index]
                    total += diff
                    swapped = True
                    break
            if swapped:
                continue

            best = None
            for index, item in enumerate(selected):
                for other, candidate in enumerate(rest):
                    delta = candidate[field] - item[field]
                    if not delta:
                        continue
                    score = abs(target - (total + delta))
                    if score < abs(diff) and (best is None or score < best[0]):
                        best = (score, index, other, delta)
            if best is None:
                break
            _, index, other, delta = best
            selected[index], rest[other] = rest[other], selected[index]
            total += delta
    raise RuntimeError(f"cannot select {n} items summing to {target}")


def collect_helmet_pools(seed: int) -> tuple[dict[str, list[dict]], list[dict]]:
    """Classify existing helm-data-aug images and isolate dead-zone samples."""
    blocked = v5.val_scenes()
    train_bases = {p.stem for p in (v5.OLD / "images" / "train").glob("*.jpg")}
    by_base: dict[str, list[Path]] = defaultdict(list)
    for path in (v5.AUG / "images" / "train").glob("*_aug*.jpg"):
        match = re.match(r"^(helm_\d+)_aug\d+_\d+$", path.stem)
        if match:
            by_base[match.group(1)].append(path)

    bases = sorted(b for b in by_base if b in train_bases and b not in blocked)
    random.Random(seed).shuffle(bases)
    pools: dict[str, list[dict]] = {bucket: [] for bucket in v5.BUCKETS}
    ambiguous: list[dict] = []

    for base in bases:
        if all(len(pools[b]) >= HELMET_NEED[b] for b in HELMET_NEED):
            break
        original_path = v5.AUG / "images" / "train" / f"{base}.jpg"
        old_label = v5.OLD / "labels" / "train" / f"{base}.txt"
        if not original_path.exists() or not old_label.exists():
            continue
        counts = v5.read_counts(old_label)
        if counts[0] or not counts[1]:
            continue
        original = v5.read_img(original_path)
        spread = float(np.mean(np.max(original, axis=2) - np.min(original, axis=2)))
        gray_score = max(0.0, 1.0 - min(spread, GRAY_DEAD) / GRAY_DEAD)
        if spread > 5 and len(pools["original"]) < HELMET_NEED["original"]:
            pools["original"].append({
                "scene": base,
                "image": original_path,
                "label": old_label,
                "bucket": "original",
                "head": 0,
                "helmet": counts[1],
                "bucket_confidence": 1.0,
                "outside_change": 0.0,
                "grayscale_score": gray_score,
                "global_change": 0.0,
                "inside_change": 0.0,
            })
        if spread <= 5:
            continue

        height, width = original.shape[:2]
        boxes = v5.label_boxes(old_label, width, height)
        mask = np.zeros((height, width), np.uint8)
        for x1, y1, x2, y2 in boxes:
            mask[max(0, int(y1)):min(height, int(y2)),
                 max(0, int(x1)):min(width, int(x2))] = 1
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
        outside_pixels = max(1, int((~mask).sum()))
        found = set()

        for aug_path in by_base[base]:
            aug_label = v5.AUG / "labels" / "train" / f"{aug_path.stem}.txt"
            if not aug_label.exists():
                continue
            aug_counts = v5.read_counts(aug_label)
            if aug_counts[0] or not aug_counts[1]:
                continue
            aug = v5.read_img(aug_path)
            if aug.shape != original.shape:
                continue
            aug_spread = float(np.mean(np.max(aug, axis=2) - np.min(aug, axis=2)))
            aug_gray_score = max(0.0, 1.0 - min(aug_spread, GRAY_DEAD) / GRAY_DEAD)
            diff = np.max(cv2.absdiff(original, aug), axis=2)
            changed = diff > 10
            global_change = float(changed.mean())
            outside_change = float((changed & ~mask).sum() / outside_pixels)
            inside_change = float((changed & mask).sum() / max(1, int(mask.sum())))

            gray_conf = max(0.0, 1.0 - aug_spread / GRAY_DEAD)
            local_conf = min(1.0, inside_change / LOCAL_OUTSIDE_DEAD) * max(
                0.0, 1.0 - outside_change / LOCAL_OUTSIDE_DEAD
            )
            full_conf = min(1.0, global_change / FULL_GLOBAL_CLEAR) * min(
                1.0, outside_change / FULL_OUTSIDE_CLEAR
            )

            if aug_spread <= GRAY_CLEAR:
                bucket = "gray"
                confidence = gray_conf
            elif global_change >= FULL_GLOBAL_CLEAR and outside_change >= FULL_OUTSIDE_CLEAR:
                bucket = "full"
                confidence = full_conf
            elif outside_change <= LOCAL_OUTSIDE_CLEAR and inside_change >= LOCAL_OUTSIDE_DEAD:
                bucket = "local"
                confidence = local_conf
            else:
                scores = {"gray": gray_conf, "local": local_conf, "full": full_conf}
                suggested = max(scores, key=scores.get)
                ambiguous.append({
                    "scene": base,
                    "image": aug_path,
                    "label": aug_label,
                    "suggested_bucket": suggested,
                    "bucket_confidence": scores[suggested],
                    "outside_change": outside_change,
                    "grayscale_score": aug_gray_score,
                    "global_change": global_change,
                    "inside_change": inside_change,
                    "helmet": aug_counts[1],
                })
                continue

            if len(pools[bucket]) >= HELMET_NEED[bucket]:
                continue
            if bucket in found:
                continue
            found.add(bucket)
            pools[bucket].append({
                "scene": base,
                "image": aug_path,
                "label": aug_label,
                "bucket": bucket,
                "head": 0,
                "helmet": aug_counts[1],
                "bucket_confidence": confidence,
                "outside_change": outside_change,
                "grayscale_score": aug_gray_score,
                "global_change": global_change,
                "inside_change": inside_change,
            })
    for bucket, items in pools.items():
        if len(items) < HELMET_BUCKET_COUNTS[bucket]:
            raise RuntimeError(
                f"not enough {bucket} helmet images: {len(items)} < {HELMET_BUCKET_COUNTS[bucket]}"
            )
    return pools, ambiguous


def select_bucketed(
    pools: dict[str, list[dict]],
    counts: dict[str, int],
    target: int,
    seed: int,
) -> list[dict]:
    """Pick fixed bucket counts whose helmet boxes sum exactly to target."""
    rng = random.Random(seed)
    selected: dict[str, list[dict]] = {}
    rest: dict[str, list[dict]] = {}
    for bucket, count in counts.items():
        items = sorted(
            pools[bucket],
            key=lambda item: (-item["bucket_confidence"], item["scene"], item["image"].name),
        )
        selected[bucket] = items[:count]
        rest[bucket] = items[count:]
    total = sum(item["helmet"] for items in selected.values() for item in items)

    for _ in range(50):
        for _ in range(50000):
            if total == target:
                return [item for bucket in v5.BUCKETS for item in selected[bucket]]
            diff = target - total

            swapped = False
            for bucket in v5.BUCKETS:
                by_value: dict[int, list[int]] = defaultdict(list)
                for index, item in enumerate(rest[bucket]):
                    by_value[item["helmet"]].append(index)
                for index, item in enumerate(selected[bucket]):
                    candidates = by_value.get(item["helmet"] + diff)
                    if candidates:
                        other = candidates.pop(0)
                        selected[bucket][index], rest[bucket][other] = (
                            rest[bucket][other], selected[bucket][index]
                        )
                        total += diff
                        swapped = True
                        break
                if swapped:
                    break
            if swapped:
                continue

            best = None
            for bucket in v5.BUCKETS:
                for index, item in enumerate(selected[bucket]):
                    for other, candidate in enumerate(rest[bucket]):
                        delta = candidate["helmet"] - item["helmet"]
                        if not delta:
                            continue
                        error = abs(target - (total + delta))
                        if error >= abs(diff):
                            continue
                        score = (error, -candidate["bucket_confidence"], item["bucket_confidence"])
                        if best is None or score < best[0]:
                            best = (score, bucket, index, other, delta)
            if best is None:
                break
            _, bucket, index, other, delta = best
            selected[bucket][index], rest[bucket][other] = (
                rest[bucket][other], selected[bucket][index]
            )
            total += delta
        # Fresh restart if local swaps got stuck.
        for bucket, count in counts.items():
            items = sorted(
                selected[bucket] + rest[bucket],
                key=lambda item: (-item["bucket_confidence"], item["scene"], item["image"].name),
            )
            selected[bucket] = items[:count]
            rest[bucket] = items[count:]
        total = sum(item["helmet"] for items in selected.values() for item in items)
    raise RuntimeError(f"cannot hit helmet box target {target}")


def local_ok(image_path: Path, label_path: Path, imgsz: int) -> bool:
    image = v5.read_img(image_path)
    min_h = v5.native_min_box_h(60.0, image.shape[0], image.shape[1], imgsz)
    boxes = v5.label_boxes(label_path, image.shape[1], image.shape[0])
    return any(
        (x2 - x1) >= 8 and (y2 - y1) >= 8 and (y2 - y1) >= min_h
        for x1, y1, x2, y2 in boxes
    )


def render_group(
    kind: str,
    items: list[dict],
    categories: dict[str, list[str]],
    out: Path,
    seed: int,
    imgsz: int,
    min_box_h: float,
    jitter: float,
) -> list[dict]:
    manifest = []
    for item in items:
        scene = item["scene"]
        image = v5.read_img(item["image"])
        boxes = item.get("boxes") or v5.label_boxes(
            item["label"], image.shape[1], image.shape[0]
        )
        min_h = v5.native_min_box_h(min_box_h, image.shape[0], image.shape[1], imgsz)
        for index, bucket in enumerate(categories[scene]):
            rng = random.Random(f"{seed}:{kind}:{scene}:{bucket}:{index}")
            if bucket == "original":
                rendered = image
            elif bucket == "gray":
                rendered = v5.aug_gray(image, boxes, rng)
            elif bucket == "local":
                rendered = v5.aug_local_dome(
                    image, boxes, rng, min_box_h=min_h, jitter=jitter
                )
            else:
                rendered = v5.aug_full_color(image, boxes, rng)

            stem = f"{kind}_{scene}_{bucket}" + ("" if index == 0 else f"_{index}")
            image_path = out / "images" / "train" / f"{stem}.jpg"
            label_path = out / "labels" / "train" / f"{stem}.txt"
            if bucket == "original":
                v5.copy_image(item["image"], image_path)
            else:
                v5.save_jpg(image_path, rendered)
            if kind == "hat":
                v5.write_label(label_path, item["lines"])
            else:
                v5.copy_image(item["label"], label_path)
            manifest.append({
                "image": f"{stem}.jpg",
                "source": kind,
                "scene": scene,
                "bucket": bucket,
                "head": item["head"],
                "helmet": item["helmet"],
            })
    return manifest


def export_ambiguous(items: list[dict], out: Path) -> tuple[int, int]:
    """Copy dead-zone images for review and build annotated contact sheets."""
    amb = out / "ambiguous"
    images = amb / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    pairs = []
    for index, item in enumerate(sorted(items, key=lambda x: (x["scene"], x["image"].name))):
        name = f"amb_{index:05d}_{item['scene']}_{item['suggested_bucket']}.jpg"
        dst = images / name
        if not dst.exists():
            os.symlink(item["image"].resolve(), dst)
        row = {
            "image": f"images/{name}",
            "scene": item["scene"],
            "suggested_bucket": item["suggested_bucket"],
            "bucket_confidence": f"{item['bucket_confidence']:.4f}",
            "outside_change": f"{item['outside_change']:.6f}",
            "grayscale_score": f"{item['grayscale_score']:.4f}",
            "global_change": f"{item['global_change']:.6f}",
            "inside_change": f"{item['inside_change']:.6f}",
            "helmet": item["helmet"],
            "manual_bucket": "",
            "notes": "",
        }
        rows.append(row)
        pairs.append((row, item))

    with (amb / "review.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = list(rows[0]) if rows else [
            "image", "scene", "suggested_bucket", "bucket_confidence",
            "outside_change", "grayscale_score", "global_change", "inside_change",
            "helmet", "manual_bucket", "notes",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    per_sheet = 20
    sheets = 0
    for start in range(0, len(rows), per_sheet):
        tiles = []
        for row, item in pairs[start:start + per_sheet]:
            image_path = amb / row["image"]
            image = v5.read_img(image_path)
            boxes = v5.label_boxes(item["label"], image.shape[1], image.shape[0])
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            image = cv2.resize(image, (400, 260))
            text = (
                f"{row['scene']} {row['suggested_bucket']} "
                f"c={row['bucket_confidence']} out={row['outside_change']} "
                f"gray={row['grayscale_score']}"
            )
            cv2.putText(image, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(image, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            tiles.append(image)
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
        cv2.imwrite(str(amb / f"contact_{sheets + 1:03d}.jpg"), sheet)
        sheets += 1
    return len(rows), sheets


def build(args) -> None:
    out = Path(args.out).resolve()
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to rebuild")
        import shutil
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    val_scenes = v5.val_scenes()

    # 1. hat: 2 copies of every soft_hat train base, plus extra copies summing 120 hat boxes.
    soft_all = v5.dedup_sense(sorted(v5.SOFT.glob("*.json")))
    soft_train, _soft_val, val_groups = v5.split_kept(soft_all)
    docs = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(soft_train)
    }
    hat_items = []
    for stem, doc in docs.items():
        counts = Counter(s["label"] for s in doc["shapes"])
        image_path = v5.SOFT / f"{stem}.jpg"
        boxes = v5.boxes_from_doc(doc)
        image = v5.read_img(image_path)
        min_h = v5.native_min_box_h(args.min_box_h, image.shape[0], image.shape[1], args.imgsz)
        hat_items.append({
            "scene": stem,
            "image": image_path,
            "label": None,
            "boxes": boxes,
            "lines": v5.yolo_lines(doc),
            "hat": counts["hat"],
            "bare": counts["head"],
            "head": counts["hat"] + counts["head"],
            "helmet": counts["helmet"],
            "copies": 2,
            "local_ok": any(
                (x2 - x1) >= 8 and (y2 - y1) >= 8 and (y2 - y1) >= min_h
                for x1, y1, x2, y2 in boxes
            ),
        })

    dp: dict[int, tuple[int, int, int, list[dict]]] = {0: (0, 0, 0, [])}
    for item in hat_items:
        for total, (count, bare, helmet, chosen) in list(dp.items()):
            new_total = total + item["hat"]
            if new_total > HAT_EXTRA_BOXES:
                continue
            candidate = (
                count + 1, bare + item["bare"], helmet + item["helmet"],
                chosen + [item],
            )
            if new_total not in dp or candidate[:3] < dp[new_total][:3]:
                dp[new_total] = candidate
    if HAT_EXTRA_BOXES not in dp:
        raise SystemExit("cannot choose hat extra copies")
    _, extra_bare, extra_helmet, extra_items = dp[HAT_EXTRA_BOXES]
    extra_scenes = {item["scene"] for item in extra_items}
    for item in hat_items:
        if item["scene"] in extra_scenes:
            item["copies"] = 3

    hat_total = sum(item["hat"] * item["copies"] for item in hat_items)
    hat_bare_total = sum(item["bare"] * item["copies"] for item in hat_items)
    hat_helmet_total = sum(item["helmet"] * item["copies"] for item in hat_items)
    bare_target = TARGET["bare"] - hat_bare_total
    helmet_target = TARGET["helmet"] - hat_helmet_total
    if bare_target <= 0 or helmet_target <= 0:
        raise SystemExit(f"bad residual targets: bare={bare_target}, helmet={helmet_target}")

    # 2. bare head: pure-head images from old helm train.
    bare_pool = []
    for label_path in sorted((v5.OLD / "labels" / "train").glob("*.txt")):
        if label_path.stem in val_scenes:
            continue
        counts = v5.read_counts(label_path)
        if counts[0] <= 0 or counts[1]:
            continue
        image_path = v5.OLD / "images" / "train" / f"{label_path.stem}.jpg"
        if image_path.exists():
            bare_pool.append({
                "scene": label_path.stem, "image": image_path,
                "label": label_path, "head": counts[0], "helmet": 0,
            })
    bare_items = select_exact(bare_pool, BARE_IMAGES, bare_target, "head", args.seed)

    # 3. helmet: sample existing helm-data-aug images, classify color buckets.
    helmet_pools, ambiguous = collect_helmet_pools(args.seed + 1)
    helmet_items = select_bucketed(
        helmet_pools, HELMET_BUCKET_COUNTS, helmet_target, args.seed + 2
    )
    ambiguous_count, ambiguous_sheets = export_ambiguous(ambiguous, out)

    # 4. bucket assignment for generated hat/bare groups.
    groups = {}
    for kind, items, copies in (
        ("hat", hat_items, {item["scene"]: item["copies"] for item in hat_items}),
        ("bare", bare_items, {item["scene"]: 1 for item in bare_items}),
    ):
        total = sum(copies.values())
        counts = dict(Counter(v5.bucket_plan(total, v5.BUCKET_WEIGHTS, rng)))
        if kind == "hat":
            ok = {item["scene"]: item["local_ok"] for item in items}
        else:
            ok = {item["scene"]: local_ok(item["image"], item["label"], args.imgsz) for item in items}
        groups[kind] = (items, assign_categories(copies, counts, ok, rng), counts)

    manifest = []
    for kind in ("hat", "bare"):
        items, categories, _ = groups[kind]
        manifest += render_group(
            kind, items, categories, out,
            args.seed, args.imgsz, args.min_box_h, args.jitter,
        )
    for item in helmet_items:
        stem = f"helmet_{item['scene']}_{item['bucket']}"
        v5.copy_image(item["image"], out / "images" / "train" / f"{stem}.jpg")
        v5.copy_image(item["label"], out / "labels" / "train" / f"{stem}.txt")
        manifest.append({
            "image": f"{stem}.jpg",
            "source": "helmet",
            "scene": item["scene"],
            "bucket": item["bucket"],
            "head": 0,
            "helmet": item["helmet"],
            "bucket_confidence": f"{item['bucket_confidence']:.4f}",
            "outside_change": f"{item['outside_change']:.6f}",
            "grayscale_score": f"{item['grayscale_score']:.4f}",
            "global_change": f"{item['global_change']:.6f}",
            "inside_change": f"{item['inside_change']:.6f}",
            "review_status": "accepted_high_confidence",
        })

    for kind in ("images", "labels"):
        dst = out / kind / "val"
        if dst.exists():
            import shutil
            shutil.rmtree(dst)
        dst.symlink_to((v5.V4 / kind / "val").resolve(), target_is_directory=True)

    (out / "helm.yaml").write_text(
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "nc: 2\n"
        "names: ['head', 'helmet']\n",
        encoding="utf-8",
    )

    final = Counter()
    source_images = Counter()
    source_boxes = Counter()
    bucket_images = Counter()
    for row in manifest:
        counts = v5.read_counts(out / "labels" / "train" / row["image"].replace(".jpg", ".txt"))
        final[0] += counts[0]
        final[1] += counts[1]
        source_images[row["source"]] += 1
        source_boxes[row["source"]] += counts[0] + counts[1]
        bucket_images[row["bucket"]] += 1

    bare_semantic = sum(item["head"] * item.get("copies", 1) for item in bare_items)
    bare_semantic += hat_bare_total
    hat_semantic = hat_total
    helmet_semantic = sum(item["helmet"] for item in helmet_items) + hat_helmet_total
    assert bare_semantic == TARGET["bare"], bare_semantic
    assert hat_semantic == TARGET["hat"], hat_semantic
    assert helmet_semantic == TARGET["helmet"], helmet_semantic
    assert final[0] + final[1] == TOTAL_BOXES
    assert len(manifest) == len(list((out / "images" / "train").glob("*.jpg")))
    assert len(manifest) == len(list((out / "labels" / "train").glob("*.txt")))

    report = {
        "target_ratio": "helmet:bare_head:hat = 5:2:2",
        "target_boxes": TARGET,
        "semantic_boxes": {
            "helmet": helmet_semantic,
            "bare_head": bare_semantic,
            "hat": hat_semantic,
        },
        "model_class_boxes": {"head": final[0], "helmet": final[1]},
        "train_images": len(manifest),
        "train_scenes": len({m["scene"] for m in manifest}),
        "source_images": dict(source_images),
        "source_boxes": dict(source_boxes),
        "bucket_images": dict(bucket_images),
        "hat": {
            "base_photos": len(hat_items),
            "extra_copies": len(extra_items),
            "copies": sum(item["copies"] for item in hat_items),
            "boxes": {"hat": hat_total, "bare": hat_bare_total, "helmet": hat_helmet_total},
            "buckets": groups["hat"][2],
            "val_groups": sorted(val_groups),
        },
        "bare_head": {
            "images": len(bare_items),
            "head_boxes": sum(item["head"] for item in bare_items),
            "buckets": groups["bare"][2],
        },
        "helmet": {
            "images": len(helmet_items),
            "helmet_boxes": sum(item["helmet"] for item in helmet_items),
            "buckets": dict(Counter(item["bucket"] for item in helmet_items)),
            "candidates": {b: len(helmet_pools[b]) for b in v5.BUCKETS},
            "median_confidence": {
                b: round(statistics.median(
                    item["bucket_confidence"]
                    for item in helmet_items if item["bucket"] == b
                ), 4)
                for b in v5.BUCKETS
            },
            "ambiguous_candidates": ambiguous_count,
            "ambiguous_sheets": ambiguous_sheets,
            "review": str(out / "ambiguous" / "review.csv"),
            "source": "existing helm-data-aug images, no regeneration",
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
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "image", "source", "scene", "bucket", "head", "helmet",
                "bucket_confidence", "outside_change", "grayscale_score",
                "global_change", "inside_change", "review_status",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"dataset: {out}")


def self_check() -> None:
    assert TOTAL_BOXES == 3330
    assert TARGET == {"helmet": 1850, "bare": 740, "hat": 740}
    assert sum(TARGET.values()) == TOTAL_BOXES
    assert TARGET["helmet"] / TARGET["hat"] == 2.5
    copies = {"a": 2, "b": 3}
    counts = {"gray": 2, "local": 1, "full": 1, "original": 1}
    assigned = assign_categories(copies, counts, {"a": True, "b": True}, random.Random(0))
    assert len(assigned["a"]) == 2 and len(assigned["b"]) == 3
    print("self-check ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--min-box-h", type=float, default=60.0)
    parser.add_argument("--jitter", type=float, default=0.2)
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    build(args)


if __name__ == "__main__":
    main()
