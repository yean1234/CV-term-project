"""Procedural pixel-art sprites.

All sprites are generated here from code, so the synthetic benchmark contains no
third-party or company assets and can be published.  A sprite is an RGBA array at
"native" resolution (one array cell = one art pixel).
"""
from __future__ import annotations

import numpy as np

KINDS = ("tree", "house", "stall", "fountain", "rock", "lamp", "chest", "barrel")


def _hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    import colorsys

    r, g, b = colorsys.hsv_to_rgb(h % 1.0, np.clip(s, 0, 1), np.clip(v, 0, 1))
    return np.array([r, g, b]) * 255.0


def _ramp(rng: np.random.Generator, hue: float, sat: float, val: float) -> np.ndarray:
    """Four-tone colour ramp (dark → light), typical for pixel art."""
    hue = hue + rng.uniform(-0.02, 0.02)
    tones = []
    for i, dv in enumerate((-0.32, -0.14, 0.0, 0.16)):
        tones.append(_hsv_to_rgb(hue + 0.015 * (i - 2), sat - 0.05 * i, val + dv))
    return np.stack(tones).astype(np.uint8)


def _ellipse(h, w, cy, cx, ry, rx):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((yy - cy) / max(ry, 0.5)) ** 2 + ((xx - cx) / max(rx, 0.5)) ** 2 <= 1.0


def _rect(h, w, y0, x0, y1, x1):
    m = np.zeros((h, w), bool)
    m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return m


class _Canvas:
    def __init__(self, h, w, rng):
        self.h, self.w, self.rng = h, w, rng
        self.mat = np.full((h, w), -1, int)  # material id per pixel
        self.ramps: list[np.ndarray] = []
        self.textures: list[str] = []

    def material(self, ramp, texture="dither"):
        self.ramps.append(ramp)
        self.textures.append(texture)
        return len(self.ramps) - 1

    def paint(self, mask, mid):
        self.mat[mask] = mid

    def render(self) -> np.ndarray:
        h, w, rng = self.h, self.w, self.rng
        out = np.zeros((h, w, 4), np.uint8)
        body = self.mat >= 0
        yy, xx = np.mgrid[0:h, 0:w]
        for mid, ramp in enumerate(self.ramps):
            m = self.mat == mid
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            # light from the upper left: lighter near the top-left of each region
            ny = (yy - ys.min()) / max(ys.max() - ys.min(), 1)
            nx = (xx - xs.min()) / max(xs.max() - xs.min(), 1)
            light = 1.0 - (0.6 * ny + 0.4 * nx)
            tex = self.textures[mid]
            if tex == "dither":
                light = light + rng.uniform(-0.28, 0.28, size=(h, w))
            elif tex == "stripes":
                light = light + 0.35 * ((xx // 2) % 2)
            elif tex == "bricks":
                light = light - 0.4 * (((yy % 3) == 0) | (((xx + 2 * ((yy // 3) % 2)) % 5) == 0))
            elif tex == "planks":
                light = light - 0.45 * ((xx % 3) == 0)
            elif tex == "ripples":
                light = light + 0.3 * np.sin(xx * 1.3 + yy * 0.4)
            level = np.clip((light * 3.2 + 0.4).astype(int), 1, 3)
            out[m, :3] = ramp[level[m]]
            out[m, 3] = 255
        # dark outline where a body pixel touches empty space (4-neighbourhood)
        pad = np.pad(body, 1)
        edge = body & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
        out[edge, :3] = (out[edge, :3].astype(float) * 0.45).astype(np.uint8)
        return out


def make_sprite(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Return an RGBA native-resolution sprite of the requested kind."""
    if kind == "tree":
        h, w = int(rng.integers(30, 42)), int(rng.integers(22, 32))
        c = _Canvas(h, w, rng)
        leaf = c.material(_ramp(rng, rng.uniform(0.22, 0.36), 0.7, 0.62))
        bark = c.material(_ramp(rng, 0.07, 0.6, 0.45), "planks")
        trunk_w = max(3, w // 6)
        c.paint(_rect(h, w, h - 8, w // 2 - trunk_w // 2, h, w // 2 + trunk_w // 2 + 1), bark)
        tiers = int(rng.integers(2, 4))
        for t in range(tiers):
            cy = (h - 8) * (1 - (t + 0.7) / (tiers + 0.4))
            r = (w / 2 - 1) * (1 - 0.18 * t)
            c.paint(_ellipse(h, w, cy, w / 2 - 0.5, r * 0.8, r), leaf)
        return c.render()
    if kind == "house":
        h, w = int(rng.integers(30, 40)), int(rng.integers(28, 38))
        c = _Canvas(h, w, rng)
        wall = c.material(_ramp(rng, rng.uniform(0.05, 0.12), 0.35, 0.78), "bricks")
        roof = c.material(_ramp(rng, rng.choice([0.0, 0.6, 0.02]), 0.65, 0.55), "planks")
        wood = c.material(_ramp(rng, 0.08, 0.55, 0.4), "planks")
        glass = c.material(_ramp(rng, 0.55, 0.5, 0.75), "flat")
        roof_h = h // 2 - 2
        c.paint(_rect(h, w, roof_h, 2, h, w - 2), wall)
        yy, xx = np.mgrid[0:h, 0:w]
        tri = (yy <= roof_h + 1) & (np.abs(xx - (w - 1) / 2) <= (yy + 1) * (w / 2) / (roof_h + 1))
        c.paint(tri, roof)
        dw = max(4, w // 6)
        c.paint(_rect(h, w, h - 9, w // 2 - dw // 2, h, w // 2 + dw // 2), wood)
        c.paint(_rect(h, w, roof_h + 4, 5, roof_h + 8, 10), glass)
        c.paint(_rect(h, w, roof_h + 4, w - 10, roof_h + 8, w - 5), glass)
        return c.render()
    if kind == "stall":
        h, w = int(rng.integers(26, 34)), int(rng.integers(28, 38))
        c = _Canvas(h, w, rng)
        cloth = c.material(_ramp(rng, rng.uniform(0, 1), 0.7, 0.75), "stripes")
        wood = c.material(_ramp(rng, 0.08, 0.55, 0.5), "planks")
        goods = c.material(_ramp(rng, rng.uniform(0, 1), 0.6, 0.7))
        c.paint(_rect(h, w, 3, 2, h, 5), wood)
        c.paint(_rect(h, w, 3, w - 5, h, w - 2), wood)
        c.paint(_rect(h, w, h - 10, 2, h - 3, w - 2), wood)
        c.paint(_rect(h, w, h - 13, 6, h - 10, w - 6), goods)
        yy, xx = np.mgrid[0:h, 0:w]
        awning = (yy < 10) & (yy >= 0) & (np.abs(xx - (w - 1) / 2) <= w / 2 - 1 - (9 - yy) * 0.25)
        c.paint(awning, cloth)
        return c.render()
    if kind == "fountain":
        h, w = int(rng.integers(26, 34)), int(rng.integers(30, 40))
        c = _Canvas(h, w, rng)
        stone = c.material(_ramp(rng, 0.6, 0.08, 0.66), "bricks")
        water = c.material(_ramp(rng, 0.56, 0.6, 0.8), "ripples")
        c.paint(_ellipse(h, w, h - 7, w / 2 - 0.5, 6, w / 2 - 1), stone)
        c.paint(_ellipse(h, w, h - 8, w / 2 - 0.5, 3, w / 2 - 4), water)
        c.paint(_rect(h, w, 6, w // 2 - 2, h - 9, w // 2 + 2), stone)
        c.paint(_ellipse(h, w, 7, w / 2 - 0.5, 3, 7), stone)
        c.paint(_ellipse(h, w, 4, w / 2 - 0.5, 3, 2), water)
        return c.render()
    if kind == "rock":
        h, w = int(rng.integers(16, 26)), int(rng.integers(20, 32))
        c = _Canvas(h, w, rng)
        stone = c.material(_ramp(rng, rng.uniform(0.05, 0.65), 0.15, 0.6))
        moss = c.material(_ramp(rng, 0.28, 0.6, 0.55))
        yy, xx = np.mgrid[0:h, 0:w]
        ang = np.arctan2(yy - h * 0.6, xx - w / 2)
        rad = 1.0 + 0.12 * np.sin(3 * ang + rng.uniform(0, 6)) + 0.08 * np.sin(5 * ang)
        blob = ((yy - h * 0.6) / (h * 0.45)) ** 2 + ((xx - w / 2) / (w * 0.48)) ** 2 <= rad**2
        blob &= yy < h
        c.paint(blob, stone)
        c.paint(blob & (yy < h * 0.4) & (xx < w * 0.6), moss)
        return c.render()
    if kind == "lamp":
        h, w = int(rng.integers(32, 42)), int(rng.integers(10, 14))
        c = _Canvas(h, w, rng)
        iron = c.material(_ramp(rng, 0.62, 0.2, 0.4), "flat")
        glow = c.material(_ramp(rng, 0.13, 0.7, 0.95), "flat")
        c.paint(_rect(h, w, 8, w // 2 - 1, h, w // 2 + 1), iron)
        c.paint(_rect(h, w, h - 3, w // 2 - 3, h, w // 2 + 3), iron)
        c.paint(_rect(h, w, 1, 2, 9, w - 2), iron)
        c.paint(_rect(h, w, 3, 3, 8, w - 3), glow)
        return c.render()
    if kind == "chest":
        h, w = int(rng.integers(14, 20)), int(rng.integers(18, 26))
        c = _Canvas(h, w, rng)
        wood = c.material(_ramp(rng, 0.07, 0.6, 0.55), "planks")
        metal = c.material(_ramp(rng, 0.12, 0.5, 0.8), "flat")
        c.paint(_ellipse(h, w, 5, w / 2 - 0.5, 5, w / 2 - 0.5) & _rect(h, w, 0, 0, 6, w), wood)
        c.paint(_rect(h, w, 5, 0, h, w), wood)
        c.paint(_rect(h, w, 5, 0, 7, w), metal)
        c.paint(_rect(h, w, 6, w // 2 - 2, 10, w // 2 + 2), metal)
        return c.render()
    if kind == "barrel":
        h, w = int(rng.integers(18, 26)), int(rng.integers(14, 20))
        c = _Canvas(h, w, rng)
        wood = c.material(_ramp(rng, 0.08, 0.55, 0.55), "planks")
        metal = c.material(_ramp(rng, 0.6, 0.1, 0.45), "flat")
        yy, xx = np.mgrid[0:h, 0:w]
        bulge = np.abs(xx - (w - 1) / 2) <= (w / 2 - 1.5) + 1.5 * np.sin(np.pi * yy / max(h - 1, 1))
        c.paint(bulge, wood)
        for y in (3, h - 4):
            c.paint(bulge & (yy == y), metal)
        return c.render()
    raise ValueError(kind)
