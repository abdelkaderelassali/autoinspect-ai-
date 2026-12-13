#!/usr/bin/env python
"""Phase 1 — Convert a COCO instance-segmentation dataset (e.g. CarDD) to YOLO-seg format.

Labels are re-mapped to the AutoInspect taxonomy (dent, scratch, crack,
paint_flaking, corrosion); classes outside it (glass shatter, lamp broken,
tire flat…) are dropped. Polygon and RLE masks are both supported.

Example (CarDD, COCO release):
    python ml/scripts/coco_to_yolo.py \
        --images data/raw/CarDD/CarDD_COCO/train2017 \
        --annotations data/raw/CarDD/CarDD_COCO/annotations/instances_train2017.json \
        --out data/yolo/cardd --split train
    # repeat for val2017 -> --split val, test2017 -> --split test
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app import taxonomy  # noqa: E402


def rle_decode(rle: dict, h: int, w: int) -> np.ndarray:
    counts = rle["counts"]
    if isinstance(counts, str):  # compressed RLE (COCO LEB128-like string)
        counts = _decode_compressed(counts)
    mask = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        mask[pos : pos + c] = val
        pos += c
        val ^= 1
    return mask.reshape((w, h)).T  # column-major


def _decode_compressed(s: str) -> list[int]:
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def mask_to_polygons(mask: np.ndarray, min_area: float = 4.0) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(np.float32) for c in contours if cv2.contourArea(c) >= min_area]


def merge_segments(polys: list[np.ndarray]) -> np.ndarray:
    """YOLO-seg needs one polygon per instance: join multi-part masks with zero-width bridges."""
    if len(polys) == 1:
        return polys[0]
    polys = sorted(polys, key=lambda p: -cv2.contourArea(p.astype(np.float32)))
    out = polys[0]
    for p in polys[1:]:
        d = np.linalg.norm(out[:, None, :] - p[None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        out = np.concatenate([out[: i + 1], np.roll(p, -j, axis=0), p[j : j + 1], out[i:]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--annotations", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--prefix", default="", help="filename prefix (avoids collisions when merging sources)")
    ap.add_argument("--keep-empty", action="store_true",
                    help="keep images without any mapped defect as negatives (background)")
    ap.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    args = ap.parse_args()

    coco = json.loads(args.annotations.read_text())
    cats = {c["id"]: taxonomy.normalize(c["name"]) for c in coco["categories"]}
    print("Category mapping:", {c["name"]: cats[c["id"]] for c in coco["categories"]})
    anns_by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    img_dir = args.out / "images" / args.split
    lbl_dir = args.out / "labels" / args.split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    for im in coco["images"]:
        h, w = im["height"], im["width"]
        lines = []
        for a in anns_by_img.get(im["id"], []):
            cls = cats.get(a["category_id"])
            if cls is None:
                stats["dropped_out_of_taxonomy"] += 1
                continue
            seg = a.get("segmentation")
            if isinstance(seg, list) and seg:
                polys = [np.array(s, dtype=np.float32).reshape(-1, 2) for s in seg if len(s) >= 6]
            elif isinstance(seg, dict):
                m = rle_decode(seg, *seg.get("size", [h, w]))
                polys = mask_to_polygons(m)
            else:
                polys = []
            if not polys:
                stats["dropped_no_mask"] += 1
                continue
            poly = merge_segments(polys)
            poly[:, 0] = np.clip(poly[:, 0] / w, 0, 1)
            poly[:, 1] = np.clip(poly[:, 1] / h, 0, 1)
            cid = taxonomy.CLASSES.index(cls)
            lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1)))
            stats[cls] += 1

        if not lines and not args.keep_empty:
            stats["images_skipped_empty"] += 1
            continue
        src = args.images / im["file_name"]
        if not src.is_file():
            stats["missing_image"] += 1
            continue
        name = args.prefix + Path(im["file_name"]).name
        dst = img_dir / name
        if not dst.exists():
            dst.symlink_to(src.resolve()) if args.symlink else shutil.copy2(src, dst)
        (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        stats["images_written"] += 1

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
