"""Unsupervised anomaly detection — PatchCore (cahier des charges §1.3-3).

Implementation of *Towards Total Recall in Industrial Anomaly Detection*
(Roth et al., CVPR 2022):

1. Mid-level features (layer2 + layer3) of an ImageNet backbone, locally
   aggregated with a 3×3 average pool, are extracted from *defect-free* images.
2. A memory bank of patch embeddings is reduced with greedy (k-center) coreset
   sub-sampling.
3. At test time, each patch is scored by its distance to the nearest neighbour
   in the memory bank; the image score is the maximum patch score.

The memory bank is built offline with ``ml/scripts/fit_patchcore.py``, which also
calibrates two thresholds on held-out nominal images:
``thr_uncertain`` (e.g. p99 of nominal scores) and ``thr_anomaly``.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

NORMAL, UNCERTAIN, ANOMALY, UNAVAILABLE = "NORMAL", "UNCERTAIN", "ANOMALY", "UNAVAILABLE"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class PatchCoreFeatureExtractor:
    def __init__(self, backbone: str = "wide_resnet50_2", device: str = "cpu", pretrained: bool = True):
        import torch
        import torchvision

        self.torch = torch
        self.device = device
        # IMAGENET1K_V1 = the ImageNet weights used in the PatchCore paper
        weights = "IMAGENET1K_V1" if pretrained else None
        net = getattr(torchvision.models, backbone)(weights=weights)
        self.net = net.to(device).eval()
        self.backbone = backbone
        self._feats: dict = {}
        self.net.layer2.register_forward_hook(lambda m, i, o: self._feats.__setitem__("l2", o))
        self.net.layer3.register_forward_hook(lambda m, i, o: self._feats.__setitem__("l3", o))

    def preprocess(self, img_bgr: np.ndarray, size: int = 256):
        # No center-crop: keeps the anomaly map aligned with the full inspected part.
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = (img - _MEAN) / _STD
        return self.torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)

    def __call__(self, batch):
        """batch: (B,3,H,W) -> patch embeddings (B, h*w, C), grid (h, w)."""
        torch = self.torch
        F = torch.nn.functional
        with torch.no_grad():
            self.net(batch.to(self.device))
            l2, l3 = self._feats["l2"], self._feats["l3"]
            l2 = F.avg_pool2d(l2, 3, 1, 1)
            l3 = F.avg_pool2d(l3, 3, 1, 1)
            l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
            f = torch.cat([l2, l3], 1)  # (B, C, h, w)
            b, c, h, w = f.shape
            # adaptive average pooling along channels -> fixed embedding size (paper: 1024)
            f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
            f = F.adaptive_avg_pool1d(f, min(1024, c)).reshape(b, h * w, -1)
        return f, (h, w)


def greedy_coreset(feats, ratio: float = 0.1, proj_dim: int = 128, seed: int = 0):
    """k-center greedy coreset selection on a random projection (PatchCore §3.2)."""
    import torch

    n = feats.shape[0]
    k = max(1, int(n * ratio))
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(feats.shape[1], proj_dim, generator=g) / proj_dim ** 0.5
    z = feats @ proj
    idx = [int(torch.randint(n, (1,), generator=g))]
    dmin = torch.cdist(z, z[idx]).squeeze(1)
    for _ in range(k - 1):
        i = int(torch.argmax(dmin))
        idx.append(i)
        dmin = torch.minimum(dmin, torch.cdist(z, z[i : i + 1]).squeeze(1))
    return feats[idx]


class PatchCore:
    def __init__(self, bank_path: str, backbone: str = "wide_resnet50_2", device: str = "cpu"):
        self.bank_path = bank_path
        self.backbone = backbone
        self.device = device
        self._loaded = False
        self.available = False
        self._lock = threading.Lock()

    def _load(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if not Path(self.bank_path).is_file():
                log.warning("PatchCore memory bank %s not found — anomaly module disabled.", self.bank_path)
                return
            import torch

            state = torch.load(self.bank_path, map_location="cpu", weights_only=False)
            self.bank = state["memory_bank"].float().to(self.device)
            self.thr_uncertain = float(state["thr_uncertain"])
            self.thr_anomaly = float(state["thr_anomaly"])
            self.extractor = PatchCoreFeatureExtractor(state.get("backbone", self.backbone), self.device)
            self.available = True

    def info(self) -> dict:
        self._load()
        if not self.available:
            return {"available": False, "bank": self.bank_path}
        return {"available": True, "bank": self.bank_path, "backbone": self.extractor.backbone,
                "memory_size": int(self.bank.shape[0]), "thr_uncertain": self.thr_uncertain,
                "thr_anomaly": self.thr_anomaly}

    def score(self, img_bgr: np.ndarray) -> dict:
        self._load()
        if not self.available:
            return {"status": UNAVAILABLE, "score": None, "map": None}
        torch = self.extractor.torch
        x = self.extractor.preprocess(img_bgr)
        f, (h, w) = self.extractor(x)
        with torch.no_grad():
            d = torch.cdist(f[0], self.bank)  # (h*w, M)
            patch = d.min(1).values.reshape(h, w).cpu().numpy()
        s = float(patch.max())
        status = ANOMALY if s >= self.thr_anomaly else UNCERTAIN if s >= self.thr_uncertain else NORMAL
        H, W = img_bgr.shape[:2]
        amap = cv2.resize(patch, (W, H), interpolation=cv2.INTER_LINEAR)
        amap = cv2.GaussianBlur(amap, (0, 0), sigmaX=4)
        return {"status": status, "score": round(s, 4), "map": amap,
                "thr_uncertain": self.thr_uncertain, "thr_anomaly": self.thr_anomaly}
