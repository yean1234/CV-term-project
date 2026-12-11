"""Rule-based stand-in for a generator, so the page works with no model, key or GPU.

It is *not* a model.  It reads a few keywords from the request (snow, lights,
ornaments, how much) and draws the same procedural decorations the synthetic
benchmark uses, on the asset's own art-pixel grid.  It can also inject one of the
benchmark's defects on purpose, which is the quickest way to see where SSIM and the
cause-separated gate part ways.
"""
from __future__ import annotations

import cv2
import numpy as np

from structgate.gate import background_color, estimate_pixel_size
from structgate.synth import _dilate, _lights, _ornaments, _overflow, _regen_noise, _snow

DEFECTS = {
    "none": "결함 없음",
    "shift": "본체를 2 아트px 옮기기",
    "scale": "본체를 12% 키우기",
    "overflow": "장식을 영역 밖으로 넘치게",
    "structure_loss": "본체 디테일 뭉개기",
}

_KEYWORDS = {
    "snow": ("눈", "설", "겨울", "snow", "winter", "frost", "서리"),
    "lights": ("전구", "조명", "불빛", "라이트", "light", "bulb", "garland", "가랜드", "줄"),
    "ornaments": ("장식", "오너먼트", "방울", "ornament", "bauble", "decorat", "크리스마스", "christmas", "xmas", "성탄"),
}
_LEVELS = {
    "light": ("조금", "살짝", "약간", "가볍", "slight", "subtle", "a little", "a few", "light dusting"),
    "heavy": ("많이", "잔뜩", "가득", "듬뿍", "화려", "풍성", "heavy", "lots", "a lot", "fully", "covered"),
}


def read_request(prompt: str) -> tuple[list[str], str]:
    """Which decorations and how much.  Falls back to the full winter set."""
    t = prompt.lower()
    kinds = [k for k, words in _KEYWORDS.items() if any(w in t for w in words)]
    level = next((lv for lv, words in _LEVELS.items() if any(w in t for w in words)), "medium")
    return kinds or ["snow", "lights", "ornaments"], level


def _grid_offset(img: np.ndarray, mask: np.ndarray, k: int) -> tuple[int, int]:
    """Phase of the art-pixel grid: the offset at which k x k blocks are most uniform."""
    if k == 1:
        return 0, 0
    best, arg = -1.0, (0, 0)
    for oy in range(k):
        for ox in range(k):
            a, m = img[oy:, ox:], mask[oy:, ox:]
            hh, ww = (a.shape[0] // k) * k, (a.shape[1] // k) * k
            if hh == 0 or ww == 0:
                continue
            blocks = a[:hh, :ww].reshape(hh // k, k, ww // k, k, -1)
            mb = m[:hh, :ww].reshape(hh // k, k, ww // k, k).any(axis=(1, 3))
            if mb.sum() == 0:
                continue
            same = (blocks == blocks[:, :1, :, :1]).all(axis=(1, 3, 4))[mb].mean()
            if same > best:
                best, arg = same, (oy, ox)
    return arg


def simulate(orig: np.ndarray, omask: np.ndarray, prompt: str, defect: str = "none",
             seed: int = 0) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    kinds, level = read_request(prompt)
    k = estimate_pixel_size(orig, omask)
    h, w = orig.shape[:2]
    bg = background_color(orig)
    oy, ox = _grid_offset(orig, omask, k)

    # 1. the body, possibly moved, resized or smoothed
    body, mask = orig.copy(), omask.copy()
    ys, xs = np.nonzero(omask)
    if defect in ("shift", "scale"):
        if defect == "shift":
            M = np.float32([[1, 0, 2 * k], [0, 1, 0]])
        else:
            s, ax, ay = 1.12, xs.mean(), float(ys.max())  # grows from the ground contact point
            M = np.float32([[s, 0, ax - s * ax], [0, s, ay - s * ay]])
        body = cv2.warpAffine(orig, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderValue=tuple(int(v) for v in bg))
        mask = cv2.warpAffine(omask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
        if defect == "shift":
            ox = (ox + 2 * k) % k
    elif defect == "structure_loss":
        r = max(3, 2 * (3 * k // 2) + 1)
        soft = cv2.GaussianBlur(cv2.medianBlur(orig, r if r % 2 else r + 1), (0, 0), 1.2 * k)
        body = np.where(omask[..., None], soft, orig)

    # 2. decorations, drawn on the art grid of the (possibly moved) body
    hn, wn = (h - oy) // k, (w - ox) // k
    mn = mask[oy:oy + hn * k, ox:ox + wn * k].reshape(hn, k, wn, k).mean(axis=(1, 3)) > 0.5
    deco = np.zeros((hn, wn, 4), np.uint8)
    if mn.any():
        cov, thick, n_str, dens = {"light": (0.35, 1, 1, 0.01), "medium": (0.65, 2, 1, 0.03),
                                   "heavy": (0.95, 2, 3, 0.06)}[level]
        if "snow" in kinds:
            _snow(mn, rng, cov, thick, deco)
        if "lights" in kinds:
            _lights(mn, rng, n_str, deco)
        if "ornaments" in kinds:
            _ornaments(mn, rng, dens, deco)
        if defect == "overflow":
            far = ~_dilate(mn, 3)
            for _ in range(8):  # the helper can fail on tiny canvases; try a few layouts
                try:
                    over = _overflow(mn, rng, np.zeros_like(deco))
                except (ValueError, RecursionError):
                    continue
                sel = over[..., 3] > 0
                if (sel & far).sum() >= 0.03 * mn.sum():
                    deco[sel] = over[sel]
                    break

    out = body.astype(np.float32)
    up = np.repeat(np.repeat(deco, k, axis=0), k, axis=1)
    a = up[..., 3:4].astype(np.float32) / 255.0
    region = out[oy:oy + hn * k, ox:ox + wn * k]
    out[oy:oy + hn * k, ox:ox + wn * k] = up[..., :3] * a + region * (1 - a)

    # 3. a generator repaints everything a little, so the diff is never exactly zero
    edit = _regen_noise(np.clip(out, 0, 255).astype(np.uint8), rng)
    names = {"snow": "눈", "lights": "전구줄", "ornaments": "오너먼트"}
    amount = {"light": "적게", "medium": "보통", "heavy": "많이"}[level]
    info = {"read_as": f"{', '.join(names[x] for x in kinds)} · {amount}", "defect": defect, "px": int(k)}
    return edit, info
