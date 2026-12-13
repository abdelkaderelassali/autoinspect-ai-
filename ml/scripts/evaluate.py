#!/usr/bin/env python
"""Phase 5 — Scientific evaluation on the disjoint test split (cahier des charges §7).

For each model given with ``--weights`` (e.g. YOLO26n-seg vs YOLO26s-seg) it computes:

* Detection & classification : Precision, Recall, F1, mAP@50, mAP@50-95 (box and mask, per class)
* Segmentation precision     : IoU and Dice per matched defect mask (instance level) and per class
                               (semantic level, union of masks per image)
* Metrology                  : inference time per image (mean / p50 / p95) vs. targets
                               (< 200 ms GPU, < 800 ms CPU), optionally the full pipeline incl. XAI
* Decision engine            : image-level confusion matrix (defective vs. conforming parts)

Results: ``reports/eval_<model>.json`` + ``reports/evaluation.md`` (comparison table).

    python ml/scripts/evaluate.py --data data/autoinspect/data.yaml \
        --weights weights/autoinspect-yolo26n-seg.pt weights/autoinspect-yolo26s-seg.pt --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import taxonomy  # noqa: E402
from app.services.decision import NON_CONFORME, DecisionConfig, evaluate_conformance  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iou_dice(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(a, b).sum()
    sa, sb = a.sum(), b.sum()
    union = sa + sb - inter
    if union == 0:
        return 1.0, 1.0
    return inter / union, 2 * inter / (sa + sb)


def load_gt(lbl: Path, h: int, w: int) -> list[tuple[int, np.ndarray]]:
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        pts = np.round(np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        out.append((int(v[0]), m.astype(bool)))
    return out


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def evaluate_model(weights: str, data: Path, split: str, device: str, imgsz: int, conf: float,
                   iou_thr: float, max_images: int | None, pipeline_timing: bool) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    names = model.names
    res: dict = {"weights": weights, "split": split, "device": device}

    # ---- 1. COCO-style detection / segmentation metrics (Ultralytics validator)
    m = model.val(data=str(data), split=split, imgsz=imgsz, device=device, plots=True, verbose=False,
                  project=str(ROOT / "runs/eval"), name=Path(weights).stem, exist_ok=True)
    for kind, met in (("box", m.box), ("mask", m.seg)):
        p, r = float(met.mp), float(met.mr)
        res[kind] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "mAP50": float(met.map50), "mAP50_95": float(met.map)}
        res[kind]["per_class"] = {
            names[int(c)]: {"precision": float(met.p[i]), "recall": float(met.r[i]),
                            "mAP50": float(met.ap50[i]), "mAP50_95": float(met.ap[i])}
            for i, c in enumerate(met.ap_class_index)
        }

    # ---- 2. Mask IoU / Dice + 3. timing + 4. decision confusion matrix
    cfg = yaml.safe_load(data.read_text())
    root = Path(cfg.get("path", data.parent))
    img_dir = root / cfg[split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    imgs = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT)[: max_images or None]

    inst_iou, inst_dice = defaultdict(list), defaultdict(list)
    sem_iou, sem_dice = defaultdict(list), defaultdict(list)
    times: list[float] = []
    cm = {"TP": 0, "FP": 0, "TN": 0, "FN": 0, "manual_review": 0}
    dcfg = DecisionConfig()

    # warm-up
    if imgs:
        model.predict(str(imgs[0]), imgsz=imgsz, device=device, verbose=False)

    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        t0 = time.perf_counter()
        r = model.predict(im, imgsz=imgsz, conf=conf, device=device, verbose=False, retina_masks=True)[0]
        times.append((time.perf_counter() - t0) * 1000)

        preds: list[tuple[int, np.ndarray, float]] = []
        if r.masks is not None:
            pm = r.masks.data.cpu().numpy() > 0.5
            if pm.shape[1:] != (h, w):
                pm = np.stack([cv2.resize(x.astype(np.uint8), (w, h)) > 0 for x in pm])
            for k in range(len(pm)):
                preds.append((int(r.boxes.cls[k]), pm[k], float(r.boxes.conf[k])))
        gts = load_gt(lbl_dir / p.relative_to(img_dir).with_suffix(".txt"), h, w)

        # instance-level greedy matching (same class, highest IoU first)
        used = set()
        for gc, gm in gts:
            best, bj = 0.0, -1
            for j, (pc, pmk, _) in enumerate(preds):
                if j in used or pc != gc:
                    continue
                i, _ = iou_dice(gm, pmk)
                if i > best:
                    best, bj = i, j
            cname = names[gc]
            if bj >= 0 and best >= iou_thr:
                used.add(bj)
                i, d = iou_dice(gm, preds[bj][1])
                inst_iou[cname].append(i)
                inst_dice[cname].append(d)
            else:  # missed defect counts as IoU 0
                inst_iou[cname].append(0.0)
                inst_dice[cname].append(0.0)

        # semantic-level per class
        for c in {c for c, _ in gts} | {c for c, _, _ in preds}:
            g = np.zeros((h, w), bool)
            q = np.zeros((h, w), bool)
            for gc, gm in gts:
                if gc == c:
                    g |= gm
            for pc, pmk, _ in preds:
                if pc == c:
                    q |= pmk
            i, d = iou_dice(g, q)
            sem_iou[names[c]].append(i)
            sem_dice[names[c]].append(d)

        # decision engine at image level (positive = defective part)
        dets = [{"class_name": taxonomy.normalize(names[c]) or names[c], "confidence": cf,
                 "area_pixels": int(mk.sum())} for c, mk, cf in preds]
        verdict = evaluate_conformance(dets, None, h * w, dcfg).verdict
        defective = len(gts) > 0
        if verdict == "MANUAL_REVIEW":
            cm["manual_review"] += 1
        elif verdict == NON_CONFORME:
            cm["TP" if defective else "FP"] += 1
        else:
            cm["FN" if defective else "TN"] += 1

    def summary(dct):
        allv = [v for vs in dct.values() for v in vs]
        return {"mean": float(np.mean(allv)) if allv else None,
                "per_class": {k: float(np.mean(v)) for k, v in dct.items()}}

    res["segmentation"] = {
        "instance_iou": summary(inst_iou), "instance_dice": summary(inst_dice),
        "semantic_iou": summary(sem_iou), "semantic_dice": summary(sem_dice),
        "match_iou_threshold": iou_thr,
    }
    target = 200 if str(device) not in ("cpu", "mps") else 800
    res["timing_ms"] = {"images": len(times), "mean": float(np.mean(times)) if times else None,
                        "p50": pct(times, 50), "p95": pct(times, 95), "target": target,
                        "meets_target": bool(times) and pct(times, 95) < target}
    tp, fp, fn = cm["TP"], cm["FP"], cm["FN"]
    cm["precision"] = tp / (tp + fp) if tp + fp else None
    cm["recall"] = tp / (tp + fn) if tp + fn else None
    res["decision_engine"] = cm

    if pipeline_timing and imgs:
        import os

        os.environ["AUTOINSPECT_YOLO_WEIGHTS"] = str(Path(weights).resolve())
        os.environ["AUTOINSPECT_DEVICE"] = f"cuda:{device}" if str(device).isdigit() else str(device)
        from app.core.config import Settings
        from app.services.pipeline import Pipeline

        pl = Pipeline(Settings())
        pl.warmup()
        tt = []
        for p in imgs[:50]:
            im = cv2.imread(str(p))
            if im is not None:
                tt.append(pl.inspect(im).timings_ms["total"])
        res["pipeline_timing_ms"] = {"mean": float(np.mean(tt)), "p95": pct(tt, 95)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-thr", type=float, default=0.5, help="IoU to consider an instance matched")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--pipeline-timing", action="store_true", help="also time the full pipeline (XAI, PatchCore)")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    for w in args.weights:
        r = evaluate_model(w, args.data, args.split, args.device, args.imgsz, args.conf, args.iou_thr,
                           args.max_images, args.pipeline_timing)
        (args.out / f"eval_{Path(w).stem}.json").write_text(json.dumps(r, indent=2))
        results.append(r)

    f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["# AutoInspect AI — Évaluation", "", f"Split : `{args.split}` · device : `{args.device}`", "",
             "| Modèle | P (mask) | R (mask) | F1 (mask) | mAP50 (box) | mAP50-95 (box) | mAP50 (mask) | "
             "mAP50-95 (mask) | IoU inst. | Dice inst. | p95 ms | Cible |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s, t = r["segmentation"], r["timing_ms"]
        lines.append(
            f"| {Path(r['weights']).stem} | {f(r['mask']['precision'])} | {f(r['mask']['recall'])} | "
            f"{f(r['mask']['f1'])} | {f(r['box']['mAP50'])} | {f(r['box']['mAP50_95'])} | "
            f"{f(r['mask']['mAP50'])} | {f(r['mask']['mAP50_95'])} | {f(s['instance_iou']['mean'])} | "
            f"{f(s['instance_dice']['mean'])} | {f(t['p95'])} | {'✅' if t['meets_target'] else '❌'} "
            f"(< {t['target']} ms) |")
    for r in results:
        lines += ["", f"## {Path(r['weights']).stem} — par classe", "",
                  "| Classe | mAP50 (mask) | mAP50-95 (mask) | IoU inst. | Dice inst. |", "|---|---|---|---|---|"]
        for c, v in r["mask"]["per_class"].items():
            lines.append(f"| {c} | {f(v['mAP50'])} | {f(v['mAP50_95'])} | "
                         f"{f(r['segmentation']['instance_iou']['per_class'].get(c))} | "
                         f"{f(r['segmentation']['instance_dice']['per_class'].get(c))} |")
        lines += ["", f"Moteur de décision (niveau image) : `{json.dumps(r['decision_engine'])}`"]
    (args.out / "evaluation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
