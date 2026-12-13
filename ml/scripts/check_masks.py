#!/usr/bin/env python
"""Phase 1 — Quality control of YOLO-seg masks.

Checks every label file of a dataset and reports:
  * missing / orphan label files, unreadable images
  * invalid class ids, odd coordinate counts, coordinates outside [0, 1]
  * degenerate polygons (< 3 points, near-zero area, self-intersection proxy)
  * duplicate instances (IoU > 0.95 within the same image)
  * class & instance-size distribution per split

Optionally writes N random visualisations per split for manual review and a
``--fix`` mode that removes invalid polygons in place.

    python ml/scripts/check_masks.py --data data/autoinspect/data.yaml --viz 20 --report reports/qc.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app import taxonomy  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_REL_AREA = 1e-6
COLORS = [(235, 140, 40), (60, 200, 250), (40, 40, 230), (200, 90, 220), (30, 105, 190)]


def poly_mask(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly * [w, h]).astype(np.int32)], 1)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--viz", type=int, default=0, help="number of visualisations per split")
    ap.add_argument("--viz-dir", type=Path, default=Path("reports/qc_viz"))
    ap.add_argument("--report", type=Path, default=Path("reports/qc.json"))
    ap.add_argument("--fix", action="store_true", help="rewrite label files without invalid polygons")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.data.read_text())
    root = Path(cfg.get("path", args.data.parent))
    nc = len(cfg["names"])
    report: dict = {"splits": {}, "issues": defaultdict(list)}

    for sp in ("train", "val", "test"):
        if not cfg.get(sp):
            continue
        img_dir = root / cfg[sp]
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        imgs = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
        cls_count, sizes = Counter(), defaultdict(list)
        issues = report["issues"]
        labelled = set()
        for img_p in imgs:
            lbl = lbl_dir / img_p.relative_to(img_dir).with_suffix(".txt")
            if not lbl.exists():
                issues["missing_label"].append(str(img_p))
                continue
            labelled.add(lbl)
            im = cv2.imread(str(img_p))
            if im is None:
                issues["unreadable_image"].append(str(img_p))
                continue
            h, w = im.shape[:2]
            keep, masks = [], []
            for ln, line in enumerate(lbl.read_text().splitlines()):
                vals = line.split()
                if not vals:
                    continue
                tag = f"{lbl}:{ln + 1}"
                c = int(vals[0])
                coords = np.array(vals[1:], dtype=np.float32)
                if not 0 <= c < nc:
                    issues["bad_class"].append(tag); continue
                if len(coords) % 2 or len(coords) < 6:
                    issues["degenerate_polygon"].append(tag); continue
                poly = coords.reshape(-1, 2)
                if (poly < -1e-3).any() or (poly > 1 + 1e-3).any():
                    issues["out_of_bounds"].append(tag)
                    poly = np.clip(poly, 0, 1)
                rel_area = abs(cv2.contourArea(poly)) if len(poly) >= 3 else 0.0
                if rel_area < MIN_REL_AREA:
                    issues["zero_area"].append(tag); continue
                m = poly_mask(poly, h, w)
                if m.sum() and abs(m.sum() / (h * w) - rel_area) / rel_area > 0.5 and len(poly) > 4:
                    issues["suspect_self_intersection"].append(tag)
                dup = False
                for pm in masks:
                    inter = np.logical_and(pm, m).sum()
                    union = np.logical_or(pm, m).sum()
                    if union and inter / union > 0.95:
                        dup = True
                        break
                if dup:
                    issues["duplicate_instance"].append(tag); continue
                masks.append(m)
                keep.append(f"{c} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1)))
                name = taxonomy.CLASSES[c] if c < len(taxonomy.CLASSES) else str(c)
                cls_count[name] += 1
                sizes[name].append(rel_area)
            if args.fix:
                lbl.write_text("\n".join(keep) + ("\n" if keep else ""))

        for orphan in set(lbl_dir.rglob("*.txt")) - labelled:
            issues["orphan_label"].append(str(orphan))

        report["splits"][sp] = {
            "images": len(imgs),
            "instances": dict(cls_count),
            "median_rel_area": {k: float(np.median(v)) for k, v in sizes.items()},
            "small_instances_lt_0.1pct": {k: int(sum(a < 1e-3 for a in v)) for k, v in sizes.items()},
        }

        if args.viz:
            out = args.viz_dir / sp
            out.mkdir(parents=True, exist_ok=True)
            for img_p in random.Random(0).sample(imgs, min(args.viz, len(imgs))):
                im = cv2.imread(str(img_p))
                lbl = lbl_dir / img_p.relative_to(img_dir).with_suffix(".txt")
                if im is None or not lbl.exists():
                    continue
                h, w = im.shape[:2]
                over = im.copy()
                for line in lbl.read_text().splitlines():
                    v = line.split()
                    if len(v) < 7:
                        continue
                    c = int(v[0])
                    pts = np.round(np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
                    cv2.fillPoly(over, [pts], COLORS[c % len(COLORS)])
                    cv2.putText(im, taxonomy.CLASSES[c] if c < 5 else str(c), tuple(pts[0]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imwrite(str(out / img_p.name), cv2.addWeighted(over, 0.45, im, 0.55, 0))

    report["issues_summary"] = {k: len(v) for k, v in report["issues"].items()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({"splits": report["splits"], "issues": report["issues_summary"]}, indent=2))
    print(f"Full report: {args.report}")


if __name__ == "__main__":
    main()
