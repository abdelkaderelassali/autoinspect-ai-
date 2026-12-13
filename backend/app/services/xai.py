"""Explainable AI: Grad-CAM / LayerCAM / EigenCAM for YOLO-seg (cahier des charges §4.2).

The CAM is computed on the feature maps feeding the segmentation head (multi-scale
P3/P4/P5 by default) and fused into a single heat-map that is mapped back to the
original image geometry (letterbox padding removed).

* Grad-CAM : channel weights = spatial mean of the gradients.
* LayerCAM : element-wise ReLU(gradients) × activations (better for small defects).
* EigenCAM : first principal component of the activations (gradient-free fallback).
"""
from __future__ import annotations

import copy
import logging
import threading

import cv2
import numpy as np

from app.services.preprocessing import letterbox, to_tensor

log = logging.getLogger(__name__)

METHODS = ("gradcam", "layercam", "eigencam")


class CamExplainer:
    def __init__(self, yolo, imgsz: int = 640, layer: int = -1, device: str = "cpu"):
        import torch

        self.torch = torch
        self.imgsz = imgsz
        self.device = device
        self.net = copy.deepcopy(yolo.model).to(device).float().eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.nc = len(yolo.names)
        layers = self.net.model
        if layer >= 0:
            self.layer_ids = [layer]
        else:
            head = layers[-1]
            f = getattr(head, "f", None)
            self.layer_ids = list(f) if isinstance(f, (list, tuple)) else [len(layers) - 2]
        self.layers = [layers[i] for i in self.layer_ids]
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- scores
    def _score(self, out, class_id: int | None, topk: int):
        torch = self.torch
        pred = out
        while isinstance(pred, (list, tuple)):
            pred = pred[0]
        if isinstance(pred, dict):  # some end-to-end heads return dicts
            pred = next(v for v in pred.values() if torch.is_tensor(v) and v.ndim == 3)
        if pred.ndim != 3:
            raise RuntimeError(f"Unexpected YOLO output shape {tuple(pred.shape)}")
        b, d1, d2 = pred.shape
        if d1 >= 4 + self.nc and d1 < d2:  # (B, 4+nc[+nm], N) raw anchors
            cls = pred[:, 4 : 4 + self.nc, :]
            s = cls[:, class_id, :] if class_id is not None else cls.max(1).values
        else:  # (B, N, 6[+nm]) post-processed: x1 y1 x2 y2 conf cls ...
            s = pred[..., 4]
            if class_id is not None:
                s = s * (pred[..., 5].round() == class_id).float()
        k = min(topk, s.shape[-1])
        return s.topk(k, dim=-1).values.sum()

    # -------------------------------------------------------------------- cam
    def explain(self, img_bgr: np.ndarray, method: str = "layercam", class_id: int | None = None,
                topk: int = 10) -> tuple[np.ndarray, str]:
        """Return (heatmap float32 HxW in [0,1] at original size, method actually used)."""
        torch = self.torch
        method = method if method in METHODS else "layercam"
        sq, r, (left, top) = letterbox(img_bgr, self.imgsz)
        x = to_tensor(sq).to(self.device)

        with self._lock:
            acts: list = [None] * len(self.layers)
            grads: list = [None] * len(self.layers)

            def make_hook(j):
                def fwd(_m, _inp, output):
                    t = output[0] if isinstance(output, (list, tuple)) else output
                    acts[j] = t
                    if t.requires_grad:
                        t.register_hook(lambda g: grads.__setitem__(j, g))
                return fwd

            handles = [l.register_forward_hook(make_hook(j)) for j, l in enumerate(self.layers)]
            used = method
            try:
                with torch.enable_grad():
                    x.requires_grad_(True)
                    out = self.net(x)
                    if method != "eigencam":
                        score = self._score(out, class_id, topk)
                        self.net.zero_grad(set_to_none=True)
                        score.backward()
                if method != "eigencam" and any(g is None for g in grads):
                    log.warning("No gradient reached the CAM layers, falling back to EigenCAM")
                    used = "eigencam"
            except Exception as exc:  # noqa: BLE001 - XAI must never break the pipeline
                log.warning("Gradient CAM failed (%s), falling back to EigenCAM", exc)
                used = "eigencam"
                with torch.no_grad():
                    self.net(x.detach())
            finally:
                for h in handles:
                    h.remove()

            cams = []
            for a, g in zip(acts, grads):
                if a is None:
                    continue
                a = a.detach()[0].float()
                if used == "gradcam":
                    w = g.detach()[0].mean(dim=(1, 2), keepdim=True)
                    cam = torch.relu((w * a).sum(0))
                elif used == "layercam":
                    cam = torch.relu((torch.relu(g.detach()[0]) * a).sum(0))
                else:
                    cam = self._eigen(a)
                cam = cam.cpu().numpy().astype(np.float32)
                cam = cv2.resize(cam, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
                rng = cam.max() - cam.min()
                cams.append((cam - cam.min()) / rng if rng > 1e-12 else np.zeros_like(cam))

        heat = np.mean(cams, axis=0) if cams else np.zeros((self.imgsz, self.imgsz), np.float32)
        h, w = img_bgr.shape[:2]
        nh, nw = round(h * r), round(w * r)
        heat = heat[top : top + nh, left : left + nw]
        heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=max(1.0, min(h, w) / 160))
        rng = heat.max() - heat.min()
        heat = (heat - heat.min()) / rng if rng > 1e-12 else np.zeros_like(heat)
        return heat.astype(np.float32), used

    def _eigen(self, a):
        torch = self.torch
        c, h, w = a.shape
        m = a.reshape(c, -1).T  # (HW, C)
        m = m - m.mean(0, keepdim=True)
        try:
            _, _, v = torch.linalg.svd(m, full_matrices=False)
            proj = (m @ v[0]).reshape(h, w)
        except RuntimeError:
            proj = a.mean(0)
        if proj.sum() < 0:
            proj = -proj
        return torch.relu(proj)


def overlay_heatmap(img_bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 1 - alpha, colored, alpha, 0)
