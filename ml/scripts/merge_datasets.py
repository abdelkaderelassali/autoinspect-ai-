#!/usr/bin/env python
"""Phase 1 — Harmonise and merge several YOLO-seg datasets into the AutoInspect taxonomy.

Each source is a YOLO dataset directory containing a ``data.yaml`` (``names`` +
``train``/``val``/``test`` entries) — e.g. the output of ``coco_to_yolo.py`` for
CarDD, and the "Car Parts and Car Damages" dataset (Roboflow/Kaggle YOLO export).
Class ids are re-mapped through ``backend/app/taxonomy.py``; unknown classes are
dropped. Sources without a val/test split are split randomly (stratified by the
rarest class present in each image).

Example:
    python ml/scripts/merge_datasets.py \
        --source data/yolo/cardd --source data/raw/car-parts-damages \
        --out data/autoinspect --val 0.15 --test 0.10
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app import taxonomy  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def find_split_dirs(root: Path, cfg: dict) -> dict[str, Path]:
    out = {}
    base = Path(cfg.get("path", root))
    base = base if base.is_absolute() else root
    for sp in SPLITS:
        v = cfg.get(sp) or cfg.get("valid" if sp == "val" else sp)
        if not v:
            continue
        p = Path(v)
        p = p if p.is_absolute() else (base / p)
        if not p.exists():
            p = (root / v).resolve()
        if p.exists():
            out[sp] = p
    return out


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def remap_label(lbl: Path, names: list[str]) -> tuple[list[str], Counter]:
    lines, cnt = [], Counter()
    if not lbl.exists():
        return lines, cnt
    for line in lbl.read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:  # need class + >=3 points (bbox-only labels are skipped)
            cnt["dropped_not_polygon"] += 1
            continue
        cls = taxonomy.normalize(names[int(parts[0])])
        if cls is None:
            cnt["dropped_out_of_taxonomy"] += 1
            continue
        lines.append(" ".join([str(taxonomy.CLASSES.index(cls))] + parts[1:]))
        cnt[cls] += 1
    return lines, cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--keep-empty", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    stats = Counter()
    per_split = defaultdict(Counter)
    for si, src in enumerate(args.source):
        cfg = yaml.safe_load((src / "data.yaml").read_text())
        names = cfg["names"]
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        dirs = find_split_dirs(src, cfg)
        print(f"[{src}] classes={names} splits={list(dirs)}")

        items: list[tuple[str | None, Path]] = []
        for sp, d in dirs.items():
            items += [(sp, p) for p in sorted(d.rglob("*")) if p.suffix.lower() in IMG_EXT]

        if set(dirs) == {"train"} or not dirs:  # no predefined val/test -> random split
            imgs = [p for _, p in items]
            rng.shuffle(imgs)
            n = len(imgs)
            nv, nt = int(n * args.val), int(n * args.test)
            items = [("val", p) for p in imgs[:nv]] + [("test", p) for p in imgs[nv:nv + nt]] + \
                    [("train", p) for p in imgs[nv + nt:]]

        for sp, img in items:
            lines, cnt = remap_label(label_path(img), names)
            stats.update(cnt)
            if not lines and not args.keep_empty:
                stats["images_skipped_empty"] += 1
                continue
            name = f"s{si}_{img.name}"
            (args.out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (args.out / "labels" / sp).mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, args.out / "images" / sp / name)
            (args.out / "labels" / sp / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")
            per_split[sp]["images"] += 1
            per_split[sp].update(Counter(taxonomy.CLASSES[int(l.split()[0])] for l in lines))

    data = {"path": str(args.out.resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": dict(enumerate(taxonomy.CLASSES))}
    (args.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    print("Annotations:", dict(stats))
    for sp in SPLITS:
        print(f"  {sp:5s}", dict(per_split[sp]))
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
