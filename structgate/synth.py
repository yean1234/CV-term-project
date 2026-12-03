"""Synthetic "theme edit" pairs with known ground truth (validation A).

Each case is (original, edited) at output resolution plus ground truth:
which defect was injected (if any), the true body displacement / scale, and the
true decoration mask.  Decorations imitate the winter/Christmas edits used in the
capstone (settled snow, bulb strings, ornaments).  A "regeneration noise" step
imitates the fact that a generator re-renders the whole image (slight blur,
colour drift, noise, background tint), so a plain pixel diff is never zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .sprites import KINDS, make_sprite

BG = 128
DEFECTS = ("shift", "scale", "overflow", "replace_shape", "replace_texture", "structure_loss")
BULBS = np.array([[235, 60, 50], [250, 210, 60], [70, 200, 90], [80, 140, 245], [245, 130, 220]], np.uint8)


@dataclass
class Case:
    case_id: str
    kind: str
    defect: str  # "none" for acceptable edits
    deco_level: str
    px: int  # output pixels per art pixel
    original: np.ndarray  # RGB uint8
    original_mask: np.ndarray  # bool
    edited: np.ndarray  # RGB uint8
    deco_mask: np.ndarray  # bool, ground-truth decoration pixels
    true_dx: float = 0.0
    true_dy: float = 0.0
    true_scale: float = 1.0
    meta: dict = field(default_factory=dict)

    @property
    def label_ok(self) -> bool:
        return self.defect == "none"

    @property
    def deco_ratio(self) -> float:
        return float(self.deco_mask.sum()) / max(float(self.original_mask.sum()), 1.0)


# ---------------------------------------------------------------- helpers

def _up(a: np.ndarray, k: int) -> np.ndarray:
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def _place(sprite: np.ndarray, canvas: int, rng) -> tuple[np.ndarray, int, int]:
    h, w = sprite.shape[:2]
    layer = np.zeros((canvas, canvas, 4), np.uint8)
    y0 = canvas - h - int(rng.integers(6, 12))
    x0 = (canvas - w) // 2 + int(rng.integers(-4, 5))
    layer[y0:y0 + h, x0:x0 + w] = sprite
    return layer, y0, x0


def _warp_layer(layer: np.ndarray, M: np.ndarray) -> np.ndarray:
    h, w = layer.shape[:2]
    return cv2.warpAffine(layer, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _native_mask(layer_out: np.ndarray, k: int) -> np.ndarray:
    """Sample an output-resolution RGBA layer at art-pixel centres."""
    return layer_out[k // 2::k, k // 2::k, 3] > 0


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.copy()
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), ker) > 0


# ---------------------------------------------------------- decorations

def _snow(mn, rng, coverage, thick, out):
    h, w = mn.shape
    top = mn & ~np.vstack([np.zeros((1, w), bool), mn[:-1]])
    ys, xs = np.nonzero(top)
    order = np.argsort(xs)
    keep = np.zeros(len(xs), bool)
    run_on = rng.random() < coverage
    for i in order:  # contiguous runs, so snow looks like caps, not salt
        if rng.random() < 0.25:
            run_on = rng.random() < coverage
        keep[i] = run_on
    for y, x in zip(ys[keep], xs[keep]):
        for t in range(thick):
            yy = y - t + (1 if thick >= 2 else 0)
            if 0 <= yy < h:
                shade = [246, 248, 252] if t > 0 or thick == 1 else [205, 220, 240]
                out[yy, x] = [*shade, 255]


def _lights(mn, rng, n, out):
    ys, xs = np.nonzero(mn)
    if len(ys) == 0:
        return
    y_min, y_max, x_min, x_max = ys.min(), ys.max(), xs.min(), xs.max()
    allowed = _dilate(mn, 1)
    for _ in range(n):
        y0 = rng.uniform(y_min + 0.2 * (y_max - y_min), y_min + 0.8 * (y_max - y_min))
        sag = rng.uniform(1, 4)
        xc, hw = (x_min + x_max) / 2, max((x_max - x_min) / 2, 1)
        step = int(rng.integers(3, 5))
        for x in range(x_min, x_max + 1):
            y = int(round(y0 + sag * (1 - ((x - xc) / hw) ** 2)))
            if 0 <= y < mn.shape[0] and allowed[y, x]:
                out[y, x] = [45, 40, 40, 255]
                if (x - x_min) % step == 0 and y + 1 < mn.shape[0]:
                    out[y + 1, x] = [*BULBS[rng.integers(len(BULBS))], 255]


def _ornaments(mn, rng, density, out):
    inner = cv2.erode(mn.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.nonzero(inner)
    if len(ys) == 0:
        return
    n = int(density * len(ys))
    for i in rng.choice(len(ys), size=min(n, len(ys)), replace=False):
        out[ys[i], xs[i]] = [*BULBS[rng.integers(len(BULBS))], 255]


def _decorate(mn, rng, level):
    out = np.zeros((*mn.shape, 4), np.uint8)
    if level == "none":
        return out
    cov, thick, n_str, dens = {
        "light": (0.35, 1, 1, 0.01),
        "medium": (0.65, 2, 1, 0.03),
        "heavy": (0.95, 2, 3, 0.06),
    }[level]
    _snow(mn, rng, cov, thick, out)
    if rng.random() < 0.85:
        _lights(mn, rng, n_str, out)
    if rng.random() < 0.7:
        _ornaments(mn, rng, dens, out)
    return out


def _overflow(mn, rng, out):
    """Decoration placed clearly outside the allowed zone (>= 3 art px away)."""
    h, w = mn.shape
    ys, xs = np.nonzero(mn)
    far = ~_dilate(mn, 3)
    area = mn.sum()
    mode = rng.choice(["ground_snow", "floating", "garland"])
    if mode == "ground_snow":
        y1 = ys.max()
        for side in (-1, 1):
            if rng.random() < 0.4 and side == 1:
                continue
            x_edge = xs.min() if side < 0 else xs.max()
            length = int(rng.integers(5, 10))
            for x in range(x_edge + side * 1, x_edge + side * (length + 1), side):
                for y in range(y1 - int(rng.integers(1, 3)), y1 + 2):
                    if 0 <= y < h and 0 <= x < w and not mn[y, x]:
                        out[y, x] = [244, 247, 252, 255]
    elif mode == "floating":
        cand = np.argwhere(far & ~_dilate(mn, 9))
        cand = cand[(cand[:, 0] < ys.max()) & (cand[:, 0] > 1)]
        n = max(6, int(0.05 * area))
        for y, x in cand[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]:
            col = BULBS[rng.integers(len(BULBS))] if rng.random() < 0.5 else np.array([245, 248, 252])
            out[y:y + 2, x:x + 2] = [*col, 255]
    else:  # garland that hangs far beyond the silhouette
        y0 = int(rng.uniform(ys.min() + 2, ys.max() - 2))
        ext = int(rng.integers(5, 10))
        x_a, x_b = max(xs.min() - ext, 0), min(xs.max() + ext, w - 1)
        xc, hw = (x_a + x_b) / 2, (x_b - x_a) / 2
        for x in range(x_a, x_b + 1):
            y = int(round(y0 + 6 * (((x - xc) / hw) ** 2)))
            if 0 <= y < h - 1:
                out[y, x] = [45, 40, 40, 255]
                if x % 3 == 0:
                    out[y + 1, x] = [*BULBS[rng.integers(len(BULBS))], 255]
    # guarantee the injected defect is visible: enough pixels truly outside the zone
    if (out[..., 3].astype(bool) & far).sum() < 0.03 * area:
        return _overflow(mn, rng, out)
    return out


def _regen_noise(img: np.ndarray, rng) -> np.ndarray:
    f = img.astype(np.float32)
    f = f * rng.uniform(0.96, 1.04, size=3) + rng.uniform(-4, 4)
    sigma = rng.uniform(0.0, 0.9)
    if sigma > 0.15:
        f = cv2.GaussianBlur(f, (0, 0), sigma)
    f = f + rng.normal(0, rng.uniform(1.0, 3.0), size=f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def _composite(layers, canvas_px, bg=BG):
    img = np.full((canvas_px, canvas_px, 3), bg, np.float32)
    for lay in layers:
        a = lay[..., 3:4].astype(np.float32) / 255.0
        img = lay[..., :3] * a + img * (1 - a)
    return img.astype(np.uint8)


# ---------------------------------------------------------------- main

def make_case(case_id: str, rng: np.random.Generator, defect: str, deco_level: str,
              kind: str | None = None, k: int = 4, canvas: int = 64) -> Case:
    kind = kind or str(rng.choice(KINDS))
    sprite = make_sprite(kind, rng)
    layer_n, y0, x0 = _place(sprite, canvas, rng)
    body = _up(layer_n, k)  # original body layer, output resolution
    cp = canvas * k
    orig = _composite([body], cp)
    omask = body[..., 3] > 0

    ys, xs = np.nonzero(omask)
    cy, cx = float(ys.max()), xs.mean()  # ground contact point (bottom centre)
    M = np.float32([[1, 0, 0], [0, 1, 0]])
    s = 1.0
    meta = {}

    if defect == "none":
        if rng.random() < 0.3:  # generators rarely land on the exact pixel; <=1 output px is fine
            M[:, 2] = rng.integers(-1, 2, size=2)
    elif defect == "shift":
        mag = rng.uniform(1.0, 3.0) * k
        ang = rng.choice([0, 90, 180, 270, 45, 135, 225, 315]) * np.pi / 180 + rng.uniform(-0.2, 0.2)
        M[:, 2] = [round(mag * np.cos(ang)), round(mag * np.sin(ang))]
    elif defect == "scale":
        s = float(rng.choice([rng.uniform(0.84, 0.93), rng.uniform(1.07, 1.2)]))
        ax, ay = xs.mean(), ys.max()  # objects stand on the ground: scale about bottom centre
        M = np.float32([[s, 0, ax - s * ax], [0, s, ay - s * ay]])

    new_body = _warp_layer(body, M)
    true_c = M @ np.array([cx, cy, 1.0])

    if defect == "replace_shape":
        other = str(rng.choice([kk for kk in KINDS if kk != kind]))
        spr = make_sprite(other, rng)
        h0, w0 = sprite.shape[:2]
        fy = h0 / spr.shape[0]
        spr = cv2.resize(spr, (max(4, int(spr.shape[1] * fy)), h0), interpolation=cv2.INTER_NEAREST)
        lay = np.zeros_like(layer_n)
        h1, w1 = spr.shape[:2]
        xx0 = int(np.clip(x0 + w0 // 2 - w1 // 2, 0, canvas - w1))
        lay[y0:y0 + h1, xx0:xx0 + w1] = spr[:, : canvas - xx0]
        new_body = _up(lay, k)
        meta["replaced_with"] = other
    elif defect == "replace_texture":
        other = str(rng.choice([kk for kk in KINDS if kk != kind]))
        spr = make_sprite(other, rng)
        h0, w0 = sprite.shape[:2]
        spr = cv2.resize(spr, (w0, h0), interpolation=cv2.INTER_NEAREST)
        fill = spr.copy()
        fill[..., :3][spr[..., 3] == 0] = spr[..., :3][spr[..., 3] > 0].mean(0).astype(np.uint8)
        swapped = sprite.copy()
        swapped[..., :3] = np.where(sprite[..., 3:4] > 0, fill[..., :3], 0)
        lay = np.zeros_like(layer_n)
        lay[y0:y0 + h0, x0:x0 + w0] = swapped
        new_body = _up(lay, k)
        meta["texture_from"] = other
    elif defect == "structure_loss":
        h0, w0 = sprite.shape[:2]
        rgb = cv2.medianBlur(sprite[..., :3], 5)
        rgb = cv2.GaussianBlur(rgb, (0, 0), 1.2)
        smooth = sprite.copy()
        smooth[..., :3] = np.where(sprite[..., 3:4] > 0, rgb, 0)
        lay = np.zeros_like(layer_n)
        lay[y0:y0 + h0, x0:x0 + w0] = smooth
        new_body = _up(lay, k)

    # decorations follow the generated body, on the body's own art-pixel grid
    off = np.round(M[:, 2] % k).astype(int) if defect in ("none", "shift") else np.array([0, 0])
    mn = np.zeros((canvas, canvas), bool)
    sampled = new_body[int(off[1]) + k // 2::k, int(off[0]) + k // 2::k, 3] > 0
    mn[: sampled.shape[0], : sampled.shape[1]] = sampled[:canvas, :canvas]
    deco_n = _decorate(mn, rng, deco_level)
    if defect == "overflow":
        over = _overflow(mn, rng, np.zeros_like(deco_n))
        sel = over[..., 3] > 0
        deco_n[sel] = over[sel]
    deco = _up(deco_n, k)
    deco = np.roll(deco, shift=(int(off[1]), int(off[0])), axis=(0, 1))

    tint = int(rng.integers(-4, 5))
    edited = _regen_noise(_composite([new_body, deco], cp, bg=BG + tint), rng)
    return Case(
        case_id=case_id, kind=kind, defect=defect, deco_level=deco_level, px=k,
        original=orig, original_mask=omask, edited=edited, deco_mask=deco[..., 3] > 0,
        true_dx=float(true_c[0] - cx), true_dy=float(true_c[1] - cy), true_scale=s, meta=meta,
    )


def make_dataset(n: int, seed: int, k: int = 4) -> list[Case]:
    """Half acceptable edits (varied decoration), half defects (balanced types)."""
    rng = np.random.default_rng(seed)
    cases = []
    levels = ["none", "light", "medium", "heavy"]
    for i in range(n):
        if i % 2 == 0:
            defect = "none"
            level = levels[(i // 2) % 4]
        else:
            defect = DEFECTS[(i // 2) % len(DEFECTS)]
            level = str(rng.choice(levels, p=[0.3, 0.3, 0.25, 0.15]))
        cases.append(make_case(f"s{seed}_{i:04d}", rng, defect, level, k=k))
    return cases
