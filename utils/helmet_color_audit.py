"""Audit class-1 helmet dome colors; never modifies images, labels or weights.

Run with the server venv: python utils/helmet_color_audit.py --root PROJECT --out REPORT
HSV simulation estimates the color marginal, not historical training batches.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

COLORS = ['black', 'gray', 'white', 'brown', 'red', 'orange', 'yellow',
          'green', 'cyan', 'blue', 'purple', 'pink', 'mixed']
PALETTE = ['#222222', '#999999', '#eeeeee', '#8b542d', '#e43b35', '#f29930',
           '#e2cc26', '#45904a', '#49bfc6', '#3877c0', '#8253a0', '#d45e9e', '#b6afa8']


def pixel_colors(hsv, brown_v=170):
    h, s, v = np.moveaxis(hsv, -1, 0)
    out = np.full(h.shape, 4, np.uint8)
    out[(h >= 10) & (h < 23)] = 5
    out[(h >= 23) & (h < 35)] = 6
    out[(h >= 35) & (h < 85)] = 7
    out[(h >= 85) & (h < 100)] = 8
    out[(h >= 100) & (h < 130)] = 9
    out[(h >= 130) & (h < 155)] = 10
    out[(h >= 155) & (h < 173)] = 11
    out[(h >= 4) & (h < 28) & (s >= 50) & (v <= brown_v)] = 3
    out[s < 40] = 1
    out[(s < 40) & (v >= 190)] = 2
    out[v < 50] = 0
    return out


def dominant(hsv, brown_v=170):
    # Each row is one dome, each column one sampled pixel.
    labels = pixel_colors(hsv, brown_v)
    hist = np.stack([(labels == i).mean(axis=-1) for i in range(12)], axis=-1)
    order = np.argsort(hist, axis=-1)
    top = np.take_along_axis(hist, order[..., -1:], axis=-1)[..., 0]
    second = np.take_along_axis(hist, order[..., -2:-1], axis=-1)[..., 0]
    result = order[..., -1].copy()
    result[(top < .35) | ((top - second) < .10)] = 12
    return result, top


def dome(image, box):
    _, cx, cy, bw, bh = box
    height, width = image.shape[:2]
    x1 = max(0, math.floor((cx - bw / 2) * width))
    y1 = max(0, math.floor((cy - bh / 2) * height))
    x2 = min(width, math.ceil((cx + bw / 2) * width))
    y2 = min(height, math.ceil((cy + bh / 2) * height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'empty box: {box}')
    crop = image[y1:y2, x1:x2]
    # shortcut: dome geometry approximates a cap mask; use segmentation if skin/background contamination is material.
    grid = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_NEAREST)
    yy, xx = np.mgrid[0:32, 0:32] / 31
    mask = ((xx - .5) / .35) ** 2 + ((yy - .30) / .25) ** 2 <= 1
    hsv = cv2.cvtColor(grid, cv2.COLOR_BGR2HSV)[mask]
    return hsv, crop, (x1, y1, x2, y2)


def self_check():
    fixture = np.array([[[0, 0, 0], [0, 0, 120], [0, 0, 240],
                         [15, 180, 130], [0, 220, 230], [15, 220, 230],
                         [28, 200, 230], [60, 200, 200], [90, 200, 200],
                         [115, 200, 200], [140, 200, 200], [160, 200, 200]]], np.uint8)
    assert pixel_colors(fixture).tolist() == [list(range(12))]
    assert dominant(np.repeat(fixture.reshape(12, 1, 3), 20, axis=1))[0].tolist() == list(range(12))
    assert dominant(np.array([[[0, 0, 240], [115, 200, 200]]], np.uint8))[0][0] == 12
    hsv, _, xy = dome(np.full((100, 100, 3), 255, np.uint8), [1, .5, .5, .4, .4])
    assert len(hsv) > 100 and xy == (30, 30, 70, 70)
    print('self-check ok', flush=True)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out', type=Path)
    ap.add_argument('--draws', type=int, default=32)
    ap.add_argument('--self-check', action='store_true')
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return
    if args.out is None or args.draws < 1:
        ap.error('--out and positive --draws required')
    import yaml
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest_path = args.root / 'data/helm-finetune-v6/manifest.csv'
    manifest = {r['image']: r for r in csv.DictReader(manifest_path.open())}
    specs = [('original_train', 'helm', 'train', None),
             ('base_train', 'helm-data-aug', 'train', 'yolo26s_helm_20261029_0656'),
             ('finetune_train', 'helm-finetune-v6', 'train', 'yolo26s_helm_soft_hat_20261107_1606'),
             ('finetune_val', 'helm-finetune-v6', 'val', None)]
    summaries, records, examples = {}, [], defaultdict(list)
    groups = defaultdict(Counter)
    for split, dataset, part, run in specs:
        cfg = yaml.safe_load((args.root / 'runs/detect' / run / 'args.yaml').read_text()) if run else {}
        gain = np.array([cfg.get('hsv_h', 0), cfg.get('hsv_s', 0), cfg.get('hsv_v', 0)])
        total, online, half_a, half_b = Counter(), Counter(), Counter(), Counter()
        sensitivity = {v: Counter() for v in [150, 190]}
        n_images, all_boxes, small = 0, Counter(), 0
        labels = sorted((args.root / 'data' / dataset / 'labels' / part).glob('*.txt'))
        input_hash = hashlib.sha256()
        for index, label in enumerate(labels):
            raw = label.read_bytes()
            input_hash.update(label.name.encode() + raw)
            boxes = []
            for line_no, line in enumerate(raw.decode().splitlines(), 1):
                if not line.strip():
                    continue
                box = list(map(float, line.split()))
                if len(box) != 5 or box[0] not in [0, 1] or not np.isfinite(box).all() or min(box[1:]) < 0 or max(box[1:]) > 1 or min(box[3:]) <= 0:
                    raise ValueError(f'invalid label {label}:{line_no}')
                all_boxes[int(box[0])] += 1
                if box[0] == 1:
                    boxes.append((line_no, box))
            if not boxes:
                continue
            image_path = args.root / 'data' / dataset / 'images' / part / (label.stem + '.jpg')
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f'unreadable {image_path}')
            n_images += 1
            meta = manifest.get(image_path.name, {}) if split == 'finetune_train' else {}
            seed = int.from_bytes(hashlib.sha256((split + label.stem).encode()).digest()[:8], 'little')
            changes = np.random.default_rng(seed).uniform(-1, 1, (args.draws, 3)) * gain
            for line_no, box in boxes:
                hsv, crop, xy = dome(image, box)
                color, confidence = dominant(hsv[None])
                name = COLORS[int(color[0])]
                total[name] += 1
                small_box = min(crop.shape[:2]) < 8
                small += small_box
                row = dict(split=split, image=str(image_path), line=line_no, color=name,
                           dominance=round(float(confidence[0]), 4), source=meta.get('source', ''),
                           bucket=meta.get('bucket', ''), scene=meta.get('scene', label.stem),
                           width=crop.shape[1], height=crop.shape[0], tiny=small_box,
                           h_median=float(np.median(hsv[:, 0])), s_median=float(np.median(hsv[:, 1])),
                           v_median=float(np.median(hsv[:, 2])))
                for threshold in sensitivity:
                    sensitivity[threshold][COLORS[int(dominant(hsv[None], threshold)[0][0])]] += 1
                if run:
                    # Same LUTs as installed Ultralytics RandomHSV, before HSV->BGR rounding.
                    aug = np.broadcast_to(hsv, (args.draws, *hsv.shape)).astype(float).copy()
                    aug[..., 0] = (aug[..., 0] + changes[:, 0, None] * 180) % 180
                    aug[..., 1:] = np.clip(aug[..., 1:] * (1 + changes[:, None, 1:]), 0, 255)
                    augmented = dominant(aug.astype(np.uint8))[0]
                    online.update(COLORS[int(c)] for c in augmented)
                    half_a.update(COLORS[int(c)] for c in augmented[:args.draws//2])
                    half_b.update(COLORS[int(c)] for c in augmented[args.draws//2:])
                    row['online_brown_fraction'] = float((augmented == 3).mean())
                records.append(row)
                if split == 'finetune_train':
                    groups[(row['source'], row['bucket'])][name] += 1
                key = split, name
                if len(examples[key]) < 40:
                    examples[key].append((seed + line_no, crop.copy(), row))
                else:
                    worst = max(range(len(examples[key])), key=lambda i: examples[key][i][0])
                    if seed + line_no < examples[key][worst][0]:
                        examples[key][worst] = (seed + line_no, crop.copy(), row)
            if index % 2000 == 0:
                print(split, index, '/', len(labels), 'helmets', sum(total.values()), flush=True)
        summaries[split] = dict(dataset=dataset, split=part, label_files=len(labels),
                               images_with_helmet=n_images, class_boxes=dict(all_boxes),
                               helmet_boxes=sum(total.values()), tiny_boxes=small, colors=dict(total),
                               online_counts=dict(online), online_draws_per_box=args.draws if run else 0,
                               online_halves=[dict(half_a), dict(half_b)],
                               sensitivity={str(k): dict(v) for k,v in sensitivity.items()},
                               hsv_gains=gain.tolist(), label_sha256=input_hash.hexdigest())
        assert sum(total.values()) == all_boxes[1]
        assert not run or sum(online.values()) == all_boxes[1] * args.draws
        print(split, json.dumps(summaries[split]), flush=True)
    with (args.out / 'boxes.csv').open('w', newline='') as f:
        fields = list(dict.fromkeys(k for r in records for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with (args.out / 'source_bucket_colors.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'bucket', 'helmet_boxes', *COLORS])
        for (source, bucket), counts in sorted(groups.items()):
            writer.writerow([source, bucket, sum(counts.values()), *[counts[c] for c in COLORS]])
    (args.out / 'summary.json').write_text(json.dumps(summaries, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout='constrained')
    for ax, (split, summary) in zip(axes.flat, summaries.items()):
        n = summary['helmet_boxes']
        actual = [summary['colors'].get(c, 0) / n * 100 for c in COLORS]
        ax.bar(np.arange(13) - .18, actual, .36, color=PALETTE, edgecolor='#555', label='On disk')
        if summary['online_counts']:
            sim = [summary['online_counts'].get(c, 0) / (n * args.draws) * 100 for c in COLORS]
            ax.bar(np.arange(13) + .18, sim, .36, color=PALETTE, edgecolor='#555', hatch='//', label='HSV simulated')
        ax.set(title=f'{split} (n={n:,} helmets)', ylabel='Helmet boxes (%)')
        ax.set_xticks(range(13), COLORS, rotation=45, ha='right')
        ax.legend()
    fig.savefig(args.out / 'distribution.png', dpi=160)
    plt.close(fig)
    for (split, color), items in examples.items():
        if color not in ['brown', 'orange', 'black', 'mixed']:
            continue
        items.sort(key=lambda item: item[0])
        sheet = np.full((math.ceil(len(items) / 8) * 130, 8 * 150, 3), 245, np.uint8)
        for i, (_, crop, row) in enumerate(items):
            thumb = cv2.resize(crop, (140, 100), interpolation=cv2.INTER_NEAREST)
            x, y = i % 8 * 150, i // 8 * 130
            sheet[y:y+100, x:x+140] = thumb
            cv2.putText(sheet, f'{i+1} {row["width"]}x{row["height"]}', (x+2, y+119), cv2.FONT_HERSHEY_SIMPLEX, .4, (0,0,0), 1)
        cv2.imwrite(str(args.out / f'{split}_{color}.jpg'), sheet)
        (args.out / f'{split}_{color}.json').write_text(json.dumps([r for _, _, r in items], indent=2))
    print('DONE', args.out, flush=True)


if __name__ == '__main__':
    main()
