"""Overlay rendering for the gate's verdict (used for slides / demo video)."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = {
    "decoration": (60, 200, 255),   # cyan: allowed new decoration
    "overflow": (255, 40, 200),     # magenta: decoration outside the allowed zone
    "edges_lost": (255, 60, 40),    # red: original structure that disappeared
}


def _outline(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    return (cv2.dilate(m, np.ones((3, 3), np.uint8)) - m) > 0


def overlay(edit: np.ndarray, res, scale: int = 2) -> np.ndarray:
    out = edit.astype(np.float32).copy()
    for key in ("decoration", "overflow"):
        m = res.masks[key]
        out[m] = 0.45 * out[m] + 0.55 * np.array(COLORS[key])
    lost = cv2.dilate(res.masks["edges_lost"].astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    out[lost] = COLORS["edges_lost"]
    out[_outline(res.masks["aligned_mask"])] = (255, 255, 255)
    out[_outline(res.masks["allowed"])] = (255, 230, 0)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def label(img: np.ndarray, lines: list[str], color=(255, 255, 255)) -> np.ndarray:
    pad = 18 * len(lines) + 6
    canvas = np.zeros((img.shape[0] + pad, img.shape[1], 3), np.uint8)
    canvas[: img.shape[0]] = img
    for i, t in enumerate(lines):
        cv2.putText(canvas, t, (4, img.shape[0] + 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return canvas


def panel(orig: np.ndarray, edit: np.ndarray, res, title: str = "", scale: int = 2) -> np.ndarray:
    """original | edited | gate overlay, with the verdict underneath."""
    up = lambda im: cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    verdict = "PASS" if res.passed else f"FAIL: {res.primary_reason}"
    lines = [
        f"{title}  {verdict}",
        f"shift {res.shift_artpx:.2f}px  scale {res.scale:.3f}  overflow {res.overflow_ratio:.1%}",
        f"edge recall {res.edge_recall:.2f}  body changed {res.body_changed:.0%}  deco {res.deco_ratio:.0%}",
    ]
    row = np.hstack([up(orig), up(edit), overlay(edit, res, scale)])
    color = (120, 255, 120) if res.passed else (255, 120, 120)
    return label(row, lines, color)
