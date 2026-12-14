#!/usr/bin/env python
"""Build and calibrate the PatchCore memory bank (unsupervised anomaly detection).

Train only on *defect-free* images (conforming body parts, or an MVTec AD
category's ``train/good``). A held-out set of good images calibrates the two
thresholds used by the decision engine:

* ``thr_uncertain`` = quantile ``--q-uncertain`` (default 0.99) of nominal scores
* ``thr_anomaly``   = ``thr_uncertain`` × ``--anomaly-factor`` (default 1.25)
  — or, with ``--eval-dir`` containing defective images, the threshold maximising F1.

Optional evaluation on MVTec AD (``<category>/test/<defect>/*.png``) reports image-level AUROC.

    # body-part images
    python ml/scripts/fit_patchcore.py --train data/good_parts/train --calib data/good_parts/val
    # MVTec AD reference experiment (e.g. 'metal_nut')
    python ml/scripts/fit_patchcore.py --mvtec data/mvtec_ad/metal_nut --out weights/patchcore_metal_nut.pt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.services import preprocessing as pp  # noqa: E402
from app.services.anomaly import PatchCoreFeatureExtractor, greedy_coreset  # noqa: E402

DENOISE = True  # must match AUTOINSPECT_DENOISE of the API
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)


def load(p: Path) -> np.ndarray:
    """Read an image exactly as the API sees it (size limit + denoising), so the
    calibrated thresholds match the scores computed at inference time."""
    img = cv2.imread(str(p))
    if img is None:
        raise ValueError(f"unreadable image: {p}")
    return pp.preprocess(img, DENOISE)


def embed(ext: PatchCoreFeatureExtractor, paths: list[Path], bs: int = 8) -> torch.Tensor:
    feats = []
    for i in range(0, len(paths), bs):
        batch = [ext.preprocess(load(p)) for p in paths[i : i + bs]]
        f, _ = ext(torch.cat(batch))
        feats.append(f.reshape(-1, f.shape[-1]).cpu())
        print(f"\r  embedded {min(i + bs, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return torch.cat(feats)


def image_scores(ext, bank, paths) -> np.ndarray:
    out = []
    for p in paths:
        f, _ = ext(ext.preprocess(load(p)))
        out.append(float(torch.cdist(f[0], bank.to(f.device)).min(1).values.max()))
    return np.array(out)


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    # Mann-Whitney U statistic
    s = np.concatenate([neg, pos])
    ranks = s.argsort().argsort() + 1
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, help="folder of defect-free images")
    ap.add_argument("--calib", type=Path, help="held-out defect-free images (default: 15%% of --train)")
    ap.add_argument("--eval-dir", type=Path, help="defective images, to tune thr_anomaly and report AUROC")
    ap.add_argument("--mvtec", type=Path, help="MVTec AD category root (uses train/good and test/*)")
    ap.add_argument("--backbone", default="wide_resnet50_2")
    ap.add_argument("--coreset", type=float, default=0.1, help="coreset sub-sampling ratio")
    ap.add_argument("--no-denoise", action="store_true",
                    help="skip bilateral denoising (only if the API runs with AUTOINSPECT_DENOISE=false)")
    ap.add_argument("--q-uncertain", type=float, default=0.99)
    ap.add_argument("--anomaly-factor", type=float, default=1.25)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "weights/patchcore_bank.pt")
    args = ap.parse_args()
    global DENOISE
    DENOISE = not args.no_denoise

    rng = random.Random(0)
    test_good, test_bad = [], []
    if args.mvtec:
        train = list_images(args.mvtec / "train" / "good")
        rng.shuffle(train)
        for d in sorted((args.mvtec / "test").iterdir()):
            (test_good if d.name == "good" else test_bad).extend(list_images(d))
        calib = train[: max(5, len(train) // 7)]
        train = train[len(calib):]
    else:
        if not args.train:
            ap.error("--train or --mvtec is required")
        train = list_images(args.train)
        rng.shuffle(train)
        if args.calib:
            calib = list_images(args.calib)
        else:
            calib = train[: max(5, int(len(train) * 0.15))]
            train = train[len(calib):]
        if args.eval_dir:
            test_bad = list_images(args.eval_dir)
        test_good = calib

    print(f"train={len(train)} calib={len(calib)} test_good={len(test_good)} test_bad={len(test_bad)}")
    ext = PatchCoreFeatureExtractor(args.backbone, args.device)
    feats = embed(ext, train)
    print(f"patch features: {tuple(feats.shape)} -> coreset {args.coreset:.0%}")
    # stored in fp16: calibrate with the same rounded bank that will be used at inference
    bank = greedy_coreset(feats, args.coreset).half().float()
    print(f"memory bank: {tuple(bank.shape)}")

    nominal = image_scores(ext, bank, calib)
    thr_u = float(np.quantile(nominal, args.q_uncertain))
    thr_a = thr_u * args.anomaly_factor
    metrics = {"nominal_mean": float(nominal.mean()), "nominal_std": float(nominal.std())}

    if test_bad:
        neg = image_scores(ext, bank, test_good) if test_good is not calib else nominal
        pos = image_scores(ext, bank, test_bad)
        metrics["image_auroc"] = auroc(neg, pos)
        # thr_anomaly = F1-optimal threshold (never below thr_uncertain)
        best_f1, best_t = -1.0, thr_a
        for t in np.unique(np.concatenate([neg, pos])):
            tp, fp, fn = (pos >= t).sum(), (neg >= t).sum(), (pos < t).sum()
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thr_a = max(best_t, thr_u)
        metrics["best_f1"] = float(best_f1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"memory_bank": bank.half(), "thr_uncertain": thr_u, "thr_anomaly": thr_a,
                "backbone": args.backbone, "metrics": metrics}, args.out)
    print(json.dumps({"thr_uncertain": thr_u, "thr_anomaly": thr_a, **metrics}, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
