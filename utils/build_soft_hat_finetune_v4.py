"""Build the v4 soft_hat fine-tune dataset (with real construction site frames + 3:3:1:3 helmet buckets).

- soft_hat: sense* series keep only the first 2 images, group-wise 80/20 split,
  2 variants per train base photo
- real construction scenes: all image/label pairs in temp/cam2669_live/traindata
  are included on the helmet side (up to 2 variants per base photo)
- helmet replay: base photos sampled at random from data/helm (no both-class filter,
  1-2 variants per base photo) until total head:helmet box ratio reaches 1:1.50
- helmet bucket ratio: gray : local_dome : full_color : original = 3 : 3 : 1 : 3
  (with 60px model-space size gate and 20% ellipse jitter on local_dome)

Usage:
  .venv/bin/python utils/build_soft_hat_finetune_v4.py --self-check
  .venv/bin/python utils/build_soft_hat_finetune_v4.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "soft_hat"
OLD = ROOT / "data" / "helm"
SITE = ROOT / "temp" / "cam2669_live" / "traindata"
OUT = ROOT / "data" / "helm-softhat-v4"

LABEL_MAP = {"head": 0, "hat": 0, "helmet": 1}
HELMET_BUCKET_WEIGHTS = {"gray": 3, "local": 3, "full": 1, "original": 3}
SOFT_BUCKET_WEIGHTS = {"gray": 5, "local": 3, "full": 1, "original": 1}
VAL_RATIO = 0.20
JPEG_QUALITY = 95


def group_of(stem: str) -> str:
    if stem.startswith("sense") and "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def dedup_sense(jsons: list[Path]) -> list[Path]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in jsons:
        groups[group_of(p.stem)].append(p)
    kept = []
    for g, ps in groups.items():
        ps = sorted(ps, key=lambda p: p.stem)
        kept.extend(ps[:2] if g.startswith("sense") else ps)
    return sorted(kept)


def split_kept(jsons: list[Path]) -> tuple[list[Path], list[Path], set[str]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in jsons:
        groups[group_of(p.stem)].append(p)
    keys = sorted(groups)
    for seed in range(1000):
        shuffled = keys[:]
        random.Random(seed).shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * VAL_RATIO))
        val_keys = set(shuffled[:n_val])
        counts = Counter()
        for k in val_keys:
            for p in groups[k]:
                d = json.loads(p.read_text(encoding="utf-8"))
                counts.update(s["label"] for s in d["shapes"])
        if counts["hat"] >= 10 and counts["head"] >= 5 and counts["helmet"] >= 2:
            train = [p for p in jsons if group_of(p.stem) not in val_keys]
            val = [p for p in jsons if group_of(p.stem) in val_keys]
            return train, val, val_keys
    raise RuntimeError("no suitable split")


def boxes_from_doc(doc: dict) -> list[list[float]]:
    boxes = []
    for s in doc["shapes"]:
        xs = [p[0] for p in s["points"]]
        ys = [p[1] for p in s["points"]]
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return boxes


def yolo_lines(doc: dict) -> list[str]:
    w, h = doc["imageWidth"], doc["imageHeight"]
    lines: list[str] = []
    for s in doc["shapes"]:
        cls = LABEL_MAP[s["label"]]
        xs = [p[0] for p in s["points"]]
        ys = [p[1] for p in s["points"]]
        x1, x2 = max(0.0, min(xs)), min(float(w), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(h), max(ys))
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
        )
    return lines


def label_boxes(lp: Path, w: int, h: int) -> list[list[float]]:
    out = []
    for line in lp.read_text().splitlines():
        if not line.strip():
            continue
        _, cx, cy, bw, bh = [float(x) for x in line.split()[:5]]
        out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def aug_gray(img: np.ndarray, _boxes: list[list[float]], _rng: random.Random) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def aug_local_dome(img: np.ndarray, boxes: list[list[float]], rng: random.Random,
                   min_box_h: float = 0.0, jitter: float = 0.0) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, W = img.shape[:2]
    out = img.copy()
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8 or bh < min_box_h:
            continue
        cx = int((x1 + x2) / 2)
        cy = int(y1 + 0.22 * bh)
        ax = max(3, int(0.52 * bw))
        ay = max(3, int(0.24 * bh))
        if jitter:
            cx += int(rng.uniform(-jitter, jitter) * bw)
            cy += int(rng.uniform(-jitter, jitter) * bh)
            ax = max(3, int(ax * rng.uniform(1.0 - jitter, 1.0 + jitter)))
            ay = max(3, int(ay * rng.uniform(1.0 - jitter, 1.0 + jitter)))
        mask = np.zeros((H, W), np.float32)
        cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
        sigma = max(2.0, 0.10 * min(bw, bh))
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
        mask = np.clip(mask, 0, 1)[..., None]

        shifted = hsv.copy()
        shifted[..., 0] = (shifted[..., 0] + rng.uniform(25, 165)) % 180
        shifted[..., 1] = np.clip(shifted[..., 1] * rng.uniform(0.3, 1.6), 0, 255)
        shifted[..., 2] = np.clip(shifted[..., 2] * rng.uniform(0.18, 1.35), 0, 255)
        shifted_bgr = cv2.cvtColor(shifted.astype(np.uint8), cv2.COLOR_HSV2BGR)
        out = (out * (1 - mask) + shifted_bgr * mask).astype(np.uint8)
    return out


def aug_full_color(img: np.ndarray, _boxes: list[list[float]], rng: random.Random) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(0, 180)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.5, 1.5), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.6, 1.4), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.5:
        out = out[..., ::-1].copy()
    return out


def save_jpg(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"jpeg encode failed: {path}")
    buf.tofile(str(path))


def read_img(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return img


def label_counts(lp: Path) -> Counter:
    return Counter(int(ln.split()[0]) for ln in lp.read_text().splitlines() if ln.strip())


def bucket_plan(n: int, weights: dict[str, int], rng: random.Random) -> list[str]:
    total = sum(weights.values())
    plan: list[str] = []
    for kind, w in weights.items():
        plan += [kind] * round(n * w / total)
    while len(plan) < n:
        plan.append("original")
    while len(plan) > n:
        plan.pop()
    rng.shuffle(plan)
    return plan


def render(kind: str, img: np.ndarray, boxes: list[list[float]], rng: random.Random,
           min_box_h: float, jitter: float) -> tuple[np.ndarray, str]:
    if kind == "original":
        return img, "original"
    if kind == "gray":
        return aug_gray(img, boxes, rng), "gray"
    if kind == "full":
        return aug_full_color(img, boxes, rng), "full"
    if any(b[3] - b[1] >= min_box_h for b in boxes):
        return aug_local_dome(img, boxes, rng, min_box_h=min_box_h, jitter=jitter), "local"
    return aug_gray(img, boxes, rng), "gray_degraded"


def native_min_box_h(min_box_h: float, h: int, w: int, imgsz: int) -> float:
    return min_box_h * max(h, w) / imgsz


def write_label(dst: Path, lines: list[str]) -> None:
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def copy_name(seen: Counter, prefix: str, stem: str, actual: str) -> str:
    key = (prefix, stem, actual)
    n = seen[key]
    seen[key] += 1
    return f"{prefix}_{stem}_{actual}" + ("" if n == 0 else f"_{n}")


def self_check() -> None:
    plan = bucket_plan(1000, HELMET_BUCKET_WEIGHTS, random.Random(0))
    c = Counter(plan)
    assert (c["gray"], c["local"], c["full"], c["original"]) == (300, 300, 100, 300), dict(c)
    site_imgs = sorted(SITE.glob("*.jpg"))
    assert 30 <= len(site_imgs) <= 50, f"expected 30-50 site images in {SITE}, got {len(site_imgs)}"
    for p in site_imgs:
        assert (SITE / f"{p.stem}.txt").exists(), f"missing label for {p}"
    print(f"self-check ok: helmet buckets=3:3:1:3, site_imgs={len(site_imgs)}")


def build(args) -> None:
    if args.self_check:
        self_check()
        return

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    # 1. soft_hat side
    soft_all = dedup_sense(sorted(SRC.glob("*.json")))
    soft_train, soft_val, val_keys = split_kept(soft_all)
    docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(soft_train)}
    per_soft = {s: Counter(LABEL_MAP[sh["label"]] for sh in d["shapes"]) for s, d in docs.items()}
    head_boxes = sum(c[0] for c in per_soft.values()) * args.soft_copies
    helmet_boxes = sum(c[1] for c in per_soft.values()) * args.soft_copies

    # 2. helmet side: include all real construction frames from temp/cam2669_live/traindata first
    picked: list[tuple[Path, Path, int, Counter, str]] = []
    site_imgs = sorted(SITE.glob("*.jpg"))
    for p in site_imgs:
        lp = SITE / f"{p.stem}.txt"
        if not lp.exists():
            continue
        c = label_counts(lp)
        copies = 2
        picked.append((p, lp, copies, c, "site"))
        head_boxes += c[0] * copies
        helmet_boxes += c[1] * copies

    # Fill the remaining helmet quota from data/helm base photos
    pool = [p for p in sorted((OLD / "images" / "train").glob("*.jpg"))
            if 1 in label_counts(OLD / "labels" / "train" / f"{p.stem}.txt")]
    rng.shuffle(pool)
    for p in pool:
        if helmet_boxes >= args.box_ratio * head_boxes:
            break
        lp = OLD / "labels" / "train" / f"{p.stem}.txt"
        c = label_counts(lp)
        copies = 1 + int(rng.random() < args.avg_copies - 1.0)
        picked.append((p, lp, copies, c, "helm"))
        head_boxes += c[0] * copies
        helmet_boxes += c[1] * copies

    helmet_only = sum(1 for _, _, _, c, _ in picked if c[0] == 0)
    n_helmet_copies = sum(n for _, _, n, _, _ in picked)

    # 3. render soft_hat copies
    seen: Counter = Counter()
    soft_plan = bucket_plan(len(docs) * args.soft_copies, SOFT_BUCKET_WEIGHTS, rng)
    soft_buckets: Counter = Counter()
    for stem, doc in docs.items():
        img_path = SRC / f"{stem}.jpg"
        img = read_img(img_path)
        boxes = boxes_from_doc(doc)
        min_h = native_min_box_h(args.min_box_h, img.shape[0], img.shape[1], args.imgsz)
        lines = yolo_lines(doc)
        for ci in range(args.soft_copies):
            kind = soft_plan.pop()
            out, actual = render(kind, img, boxes,
                                 random.Random(f"{args.seed}:{stem}:{kind}:{ci}"),
                                 min_h, args.jitter)
            name = copy_name(seen, "softv4", stem, actual)
            if actual == "original":
                shutil.copyfile(img_path, OUT / "images" / "train" / f"{name}.jpg")
            else:
                save_jpg(OUT / "images" / "train" / f"{name}.jpg", out)
            write_label(OUT / "labels" / "train" / f"{name}.txt", lines)
            soft_buckets[actual] += 1

    # 4. render helmet copies with 3:3:1:3 bucket weights
    helmet_plan = bucket_plan(n_helmet_copies, HELMET_BUCKET_WEIGHTS, rng)
    helmet_planned_counts = Counter(helmet_plan)
    helmet_buckets: Counter = Counter()
    for p, lp, copies, _, src_tag in picked:
        img = read_img(p)
        boxes = label_boxes(lp, img.shape[1], img.shape[0])
        min_h = native_min_box_h(args.min_box_h, img.shape[0], img.shape[1], args.imgsz)
        for ci in range(copies):
            kind = helmet_plan.pop()
            out, actual = render(kind, img, boxes,
                                 random.Random(f"{args.seed}:{p.stem}:{kind}:{ci}"),
                                 min_h, args.jitter)
            name = copy_name(seen, f"helmv4_{src_tag}", p.stem, actual)
            if actual == "original":
                shutil.copyfile(p, OUT / "images" / "train" / f"{name}.jpg")
            else:
                save_jpg(OUT / "images" / "train" / f"{name}.jpg", out)
            shutil.copyfile(lp, OUT / "labels" / "train" / f"{name}.txt")
            helmet_buckets[actual] += 1

    planned = len(docs) * args.soft_copies + n_helmet_copies
    made = len(list((OUT / "images" / "train").glob("*.jpg")))
    labelled = len(list((OUT / "labels" / "train").glob("*.txt")))
    assert made == planned == labelled, f"lost copies: planned={planned} images={made} labels={labelled}"

    # 5. val stays pure originals
    for p in sorted(soft_val):
        doc = json.loads(p.read_text(encoding="utf-8"))
        os.symlink((SRC / f"{p.stem}.jpg").resolve(), OUT / "images" / "val" / f"soft_{p.stem}.jpg")
        write_label(OUT / "labels" / "val" / f"soft_{p.stem}.txt", yolo_lines(doc))
    old_val = sorted((OLD / "images" / "valid").glob("*.jpg"))
    for p in old_val:
        os.symlink(p.resolve(), OUT / "images" / "val" / p.name)
        os.symlink((OLD / "labels" / "valid" / f"{p.stem}.txt").resolve(),
                   OUT / "labels" / "val" / f"{p.stem}.txt")

    (OUT / "helm.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "nc: 2\n"
        "names: ['head', 'helmet']\n",
        encoding="utf-8",
    )

    final_cls = Counter()
    for f in (OUT / "labels" / "train").glob("*.txt"):
        final_cls.update(label_counts(f))
    report = {
        "soft_hat_total_after_dedup": len(soft_all),
        "soft_hat_train_base_photos": len(docs),
        "soft_hat_val": len(soft_val),
        "soft_hat_variants_per_photo": args.soft_copies,
        "site_base_photos": len(site_imgs),
        "site_copies": len(site_imgs) * 2,
        "helmet_base_photos": len(picked),
        "helmet_copies": n_helmet_copies,
        "helmet_only_scenes": helmet_only,
        "mixed_scenes": len(picked) - helmet_only,
        "helmet_bucket_ratio_target": "3:3:1:3 (gray:local:full:original)",
        "helmet_planned_buckets": dict(helmet_planned_counts),
        "helmet_train_buckets": dict(helmet_buckets),
        "soft_hat_train_buckets": dict(soft_buckets),
        "train_images": planned,
        "train_boxes": {"head": final_cls[0], "helmet": final_cls[1]},
        "head_helmet_box_ratio": f"1:{final_cls[1] / max(final_cls[0], 1):.2f}",
        "target_box_ratio": args.box_ratio,
        "min_box_h_px_at_model": args.min_box_h,
        "dome_jitter": args.jitter,
        "old_val_images": len(old_val),
        "val_groups": sorted(val_keys),
    }
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"dataset: {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--min-box-h", type=float, default=60.0)
    ap.add_argument("--jitter", type=float, default=0.2)
    ap.add_argument("--soft-copies", type=int, default=2)
    ap.add_argument("--avg-copies", type=float, default=1.5)
    ap.add_argument("--box-ratio", type=float, default=1.5)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
