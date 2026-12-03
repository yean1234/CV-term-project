"""Single-number baselines the gate is compared against."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def ssim_global(orig: np.ndarray, edit: np.ndarray) -> float:
    return float(structural_similarity(_gray(orig), _gray(edit), data_range=255))


def ssim_masked(orig: np.ndarray, omask: np.ndarray, edit: np.ndarray) -> float:
    """SSIM map averaged only inside the original silhouette (stronger baseline)."""
    _, smap = structural_similarity(_gray(orig), _gray(edit), data_range=255, full=True)
    return float(smap[omask].mean())


def ssim_map(orig, edit):
    _, smap = structural_similarity(_gray(orig), _gray(edit), data_range=255, full=True)
    return smap
