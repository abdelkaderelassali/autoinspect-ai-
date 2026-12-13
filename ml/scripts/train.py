#!/usr/bin/env python
"""Phase 2 — Fine-tune Ultralytics YOLO-seg on the AutoInspect dataset (transfer learning from COCO).

    # baseline (CPU/edge)              # better accuracy/latency trade-off
    python ml/scripts/train.py --model yolo26n-seg.pt   python ml/scripts/train.py --model yolo26s-seg.pt

The best checkpoint is copied to ``weights/autoinspect-<model>.pt``; point
``AUTOINSPECT_YOLO_WEIGHTS`` at it (or copy it to ``weights/autoinspect-seg.pt``).
Hyper-parameter search: ``--tune --iterations 30`` (Ultralytics genetic tuner).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/autoinspect/data.yaml")
    ap.add_argument("--model", default="yolo26n-seg.pt", help="yolo26n-seg.pt | yolo26s-seg.pt | path")
    ap.add_argument("--cfg", default=str(ROOT / "ml/configs/train.yaml"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device", default=None, help="0 | 0,1 | cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default=str(ROOT / "runs/segment"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tune", action="store_true", help="run hyper-parameter evolution instead of training")
    ap.add_argument("--iterations", type=int, default=30)
    args = ap.parse_args()

    from ultralytics import YOLO

    hyp = yaml.safe_load(Path(args.cfg).read_text())
    for k in ("epochs", "batch", "imgsz"):
        if getattr(args, k) is not None:
            hyp[k] = getattr(args, k)
    stem = Path(args.model).stem
    name = args.name or f"autoinspect-{stem}"
    model = YOLO(args.model)

    if args.tune:
        tune_hyp = {k: v for k, v in hyp.items() if k not in ("plots",)}
        tune_hyp["epochs"] = min(int(hyp.get("epochs", 30)), 30)
        model.tune(data=args.data, iterations=args.iterations, device=args.device, workers=args.workers,
                   project=args.project, name=f"{name}-tune", plots=False, save=False, val=True, **tune_hyp)
        return

    model.train(data=args.data, device=args.device, workers=args.workers, project=args.project,
                name=name, exist_ok=args.resume, resume=args.resume, pretrained=True, **hyp)

    best = Path(model.trainer.best)
    if best.is_file():
        dst = ROOT / "weights" / f"autoinspect-{stem}.pt"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(best, dst)
        print(f"Best weights -> {dst}")
        print("Set AUTOINSPECT_YOLO_WEIGHTS to this path (or copy it to weights/autoinspect-seg.pt).")


if __name__ == "__main__":
    main()
