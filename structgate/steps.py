"""Step-by-step pictures of what gate.analyze does (demo panel and slides).

The verdict always comes from gate.analyze(trace=True).  This module only draws
each stage, in the order of the write-up:

  0 prep        border colour -> Lab distance -> foreground (opening); art-pixel size
  1 orb         ORB keypoints, ratio-test matches, RANSAC inliers
  2 align       candidate transforms, median Lab residual, ground contact point
  3 diff        Lab difference to the aligned original -> fixed threshold
  4 morph       opening -> closing -> decoration; dilated silhouette = allowed zone
  5 canny       edges of the aligned original and of the edit, recall
  6 laplacian   art-grid Laplacian magnitude of both

A few lines of gate.py are repeated here because analyze does not keep them
(ORB matches, the mask between opening and closing, the art-grid Laplacian maps).
tests/test_steps.py checks that the repeated parts give analyze's own numbers.
"""
from __future__ import annotations

import cv2
import numpy as np

from .gate import (GateParams, _disk, _orb_similarity, _residual, _template_similarity, analyze,
                   background_color, dilate, lab_dist)

IDENTITY = np.float32([[1, 0, 0], [0, 1, 0]])
DISPLAY = 512          # long side of the pictures, in screen pixels

# overlay hues, as in viz.py and the demo
DECO = (60, 200, 255)
OVERFLOW = (255, 40, 200)
LOST = (255, 60, 40)
KEPT = (40, 220, 120)
ALLOWED = (255, 230, 0)
WHITE = (255, 255, 255)
FROM = (255, 150, 30)
INK = (27, 33, 48)


# ------------------------------------------------------------------ measure

def orb_matches(orig, omask, edit, emask, px) -> dict:
    """gate._orb_similarity, keeping the keypoints and matches it throws away."""
    up = max(1, int(np.ceil(256 / max(orig.shape[:2]))))
    g1 = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(edit, cv2.COLOR_RGB2GRAY)
    if up > 1:
        g1 = cv2.resize(g1, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        g2 = cv2.resize(g2, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    m1 = cv2.resize(dilate(omask, px).astype(np.uint8) * 255, g1.shape[::-1], interpolation=cv2.INTER_NEAREST)
    m2 = cv2.resize(dilate(emask, 2 * px).astype(np.uint8) * 255, g2.shape[::-1], interpolation=cv2.INTER_NEAREST)
    orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=6, edgeThreshold=15,
                         patchSize=15, fastThreshold=8)
    k1, d1 = orb.detectAndCompute(g1, m1)
    k2, d2 = orb.detectAndCompute(g2, m2)
    out = {"up": up, "g1": g1, "g2": g2, "search": (m1 > 0) | (m2 > 0),
           "k1": list(k1 or ()), "k2": list(k2 or ()), "good": [], "inliers": np.zeros(0, bool)}
    if d1 is None or d2 is None or len(k1) < 6 or len(k2) < 6:
        return out
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, *rest in matches if rest and m.distance < 0.8 * rest[0].distance]
    out["good"] = good
    if len(good) < 6:
        return out
    p1 = np.float32([k1[m.queryIdx].pt for m in good]) / up
    p2 = np.float32([k2[m.trainIdx].pt for m in good]) / up
    _, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC,
                                         ransacReprojThreshold=max(1.5, 0.75 * px),
                                         maxIters=4000, confidence=0.995)
    if inl is not None:
        out["inliers"] = inl.ravel().astype(bool)
    return out


def laplacian_maps(ow, edit, mw, px) -> dict | None:
    """The art-grid Laplacian of gate.analyze (L298-309), as maps."""
    h, w = edit.shape[:2]
    if mw.sum() < 6 * px * px:
        return None
    size = (w // px, h // px)
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), size,
                                  interpolation=cv2.INTER_AREA).astype(np.float32)
    region = cv2.resize(cv2.erode(mw.astype(np.uint8), _disk(px // 2)), size,
                        interpolation=cv2.INTER_NEAREST) > 0
    if region.sum() < 6:
        return None
    lo = np.abs(cv2.Laplacian(small(ow), cv2.CV_32F))
    le = np.abs(cv2.Laplacian(small(edit), cv2.CV_32F))
    return {"orig": lo, "edit": le, "region": region,
            "L_o": float(lo[region].mean()), "L_e": float(le[region].mean())}


def trace(orig, omask, edit, p: GateParams | None = None) -> dict:
    """Run the gate once and collect what each stage saw."""
    p = p or GateParams()
    r = analyze(orig, omask, edit, p=p, trace=True)
    m, px = r.masks, r.px
    efg = m["edit_fg"]

    bg_e = background_color(edit)
    dist_bg = lab_dist(edit, np.full_like(edit, bg_e.astype(np.uint8)))

    # the candidates gate.align weighs; analyze kept the winner's name
    cands = {"identity": IDENTITY}
    A, _ = _orb_similarity(orig, omask, edit, efg, px)
    if A is not None:
        cands["orb_ransac"] = A.astype(np.float32)
    T = _template_similarity(orig, omask, edit, px)
    if T is not None:
        cands["template"] = T
    residual = {k: _residual(orig, omask, edit, v) for k, v in cands.items()}
    ys, xs = np.nonzero(omask)
    c = np.array([xs.mean(), float(ys.max()), 1.0])
    A = cands[r.method]

    k = max(1, px // 2)
    raw = m["diff"] > p.change_tol
    opened = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0

    return {
        "result": r, "params": p, "px": px, "orig": orig, "omask": omask, "edit": edit,
        "prep": {"bg_orig": background_color(orig), "bg_edit": bg_e, "dist_bg": dist_bg,
                 "fg_raw": dist_bg > p.bg_tol, "fg": efg},
        "orb": orb_matches(orig, omask, edit, efg, px),
        "align": {"residual": residual, "chosen": r.method, "A": A,
                  "contact": c[:2], "contact_new": A @ c},
        "diff": {"diff": m["diff"], "raw": raw},
        "morph": {"opened": opened, "closed": m["changed"], "k_open": k, "k_close": px},
        "canny": {"sigma": 0.3 * px + 0.3, "n_valid": int(m["edges_valid"].sum()),
                  "excluded": dilate(m["decoration"], px)},
        "laplacian": laplacian_maps(m["warped_orig"], edit, m["aligned_mask"], px),
    }


# -------------------------------------------------------------------- draw

def _grid_phase(img: np.ndarray, mask: np.ndarray, k: int) -> tuple[int, int]:
    """Where the k x k art cells start: the offset at which the blocks are most uniform."""
    if k < 2:
        return 0, 0
    best, arg = -1.0, (0, 0)
    for oy in range(k):
        for ox in range(k):
            a, mm = img[oy:, ox:], mask[oy:, ox:]
            hh, ww = (a.shape[0] // k) * k, (a.shape[1] // k) * k
            if hh == 0 or ww == 0:
                continue
            blocks = a[:hh, :ww].reshape(hh // k, k, ww // k, k, -1)
            mb = mm[:hh, :ww].reshape(hh // k, k, ww // k, k).any(axis=(1, 3))
            if not mb.any():
                continue
            same = (blocks == blocks[:, :1, :, :1]).all(axis=(1, 3, 4))[mb].mean()
            if same > best:
                best, arg = same, (oy, ox)
    return arg


def _factor(h: int, w: int) -> float:
    f = DISPLAY / max(h, w)
    return float(max(1, int(f))) if f >= 1 else f


def _big(img: np.ndarray, f: float) -> np.ndarray:
    if f == 1:
        return img
    interp = cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=f, fy=f, interpolation=interp)


def _big_mask(m: np.ndarray, f: float) -> np.ndarray:
    if f == 1:
        return m.astype(bool)
    interp = cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA   # thin lines survive a reduction
    return cv2.resize(m.astype(np.uint8) * 255, None, fx=f, fy=f, interpolation=interp) > 0


def _outline(m: np.ndarray, width: int = 2) -> np.ndarray:
    m = m.astype(np.uint8)
    return (cv2.dilate(m, np.ones((2 * width + 1, 2 * width + 1), np.uint8)) - m) > 0


def _dim(img: np.ndarray, keep: float = 0.45) -> np.ndarray:
    return (img.astype(np.float32) * keep + 255 * (1 - keep) * 0.25).astype(np.uint8)


def _paint(img: np.ndarray, m: np.ndarray, color, alpha: float = 1.0) -> None:
    if alpha >= 1:
        img[m] = color
    else:
        img[m] = (img[m].astype(np.float32) * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def _binary(m: np.ndarray) -> np.ndarray:
    out = np.empty((*m.shape, 3), np.uint8)
    out[:] = INK
    out[m] = WHITE
    return out


def _heat(v: np.ndarray, vmax: float) -> np.ndarray:
    """Magnitude -> inferno (dark = unchanged, bright = large)."""
    t = np.clip(v / max(vmax, 1e-6), 0, 1)
    bgr = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _dot(img, xy, f, color, r=6):
    x, y = int(round(xy[0] * f)), int(round(xy[1] * f))
    cv2.circle(img, (x, y), r + 2, INK, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)


def _spread(idx: list, n: int) -> list:
    """At most n items, evenly spaced, so a busy match picture stays readable."""
    if len(idx) <= n:
        return idx
    return [idx[int(i)] for i in np.linspace(0, len(idx) - 1, n)]


def _draw_orb(o: dict, max_inliers: int = 60, max_outliers: int = 30) -> np.ndarray:
    """Original | edit around the object: keypoints, RANSAC inliers green, rejected matches red."""
    ys, xs = np.nonzero(o["search"])
    g1, g2 = o["g1"], o["g2"]
    if len(ys):
        pad = 12
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, g1.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, g1.shape[1])
    else:
        y0, y1, x0, x1 = 0, g1.shape[0], 0, g1.shape[1]
    c1 = cv2.cvtColor(g1[y0:y1, x0:x1], cv2.COLOR_GRAY2RGB)
    c2 = cv2.cvtColor(g2[y0:y1, x0:x1], cv2.COLOR_GRAY2RGB)
    gap = max(8, (x1 - x0) // 16)
    canvas = np.empty((y1 - y0, 2 * (x1 - x0) + gap, 3), np.uint8)
    canvas[:] = INK
    canvas[:, :x1 - x0] = _dim(c1, 0.75)
    canvas[:, x1 - x0 + gap:] = _dim(c2, 0.75)
    ox = x1 - x0 + gap
    s = 2 * DISPLAY / canvas.shape[1]     # lines are drawn after scaling, so they stay thin
    canvas = cv2.resize(canvas, None, fx=s, fy=s,
                        interpolation=cv2.INTER_NEAREST if s > 1 else cv2.INTER_AREA)
    P = lambda pt, dx=0: (int(round((pt[0] - x0 + dx) * s)), int(round((pt[1] - y0) * s)))

    dots = canvas.copy()
    for kp in o["k1"]:
        cv2.circle(dots, P(kp.pt), 3, (170, 190, 255), 1, cv2.LINE_AA)
    for kp in o["k2"]:
        cv2.circle(dots, P(kp.pt, ox), 3, (170, 190, 255), 1, cv2.LINE_AA)
    canvas = cv2.addWeighted(dots, 0.6, canvas, 0.4, 0)

    inl = o["inliers"]
    is_in = [i < len(inl) and bool(inl[i]) for i in range(len(o["good"]))]
    outl = _spread([m for m, ok in zip(o["good"], is_in) if not ok], max_outliers)
    inls = _spread([m for m, ok in zip(o["good"], is_in) if ok], max_inliers)
    for mt in outl:
        cv2.line(canvas, P(o["k1"][mt.queryIdx].pt), P(o["k2"][mt.trainIdx].pt, ox), LOST, 1, cv2.LINE_AA)
    for mt in inls:
        a, b = P(o["k1"][mt.queryIdx].pt), P(o["k2"][mt.trainIdx].pt, ox)
        cv2.line(canvas, a, b, KEPT, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, KEPT, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 3, KEPT, -1, cv2.LINE_AA)
    return canvas


def _focus(tr: dict) -> tuple[int, int, int, int]:
    """Crop box around everything the gate looked at, so the object fills the picture."""
    m, px = tr["result"].masks, tr["px"]
    h, w = tr["edit"].shape[:2]
    ys, xs = np.nonzero(tr["omask"] | m["aligned_mask"] | m["allowed"] | m["edit_fg"])
    if not len(ys):
        return 0, h, 0, w
    pad = 2 * px
    y0, y1 = max(ys.min() - pad, 0) // px * px, min(ys.max() + pad + 1, h)
    x0, x1 = max(xs.min() - pad, 0) // px * px, min(xs.max() + pad + 1, w)
    return int(y0), int(y1), int(x0), int(x1)


def draw(tr: dict) -> dict:
    """RGB pictures for every stage, about DISPLAY pixels on the long side, cropped to the object."""
    r, p, px = tr["result"], tr["params"], tr["px"]
    m = r.masks
    y0, y1, x0, x1 = _focus(tr)
    C = lambda a: a[y0:y1, x0:x1]
    orig, edit, omask = C(tr["orig"]), C(tr["edit"]), C(tr["omask"])
    h, w = edit.shape[:2]
    f = _factor(h, w)
    M = lambda mm: _big_mask(C(mm), f)
    at = lambda xy: (xy[0] - x0, xy[1] - y0)
    line = 2
    out = {}

    # 0 prep: the silhouette on the art grid, distance to the border colour, foreground
    im = _big(orig, f).copy()
    if px >= 2 and px * f >= 6:
        oy, ox = _grid_phase(tr["orig"], tr["omask"], px)
        rows = np.round((np.arange((oy - y0) % px, h + 1, px)) * f).astype(int)
        cols = np.round((np.arange((ox - x0) % px, w + 1, px)) * f).astype(int)
        grid = np.zeros(im.shape[:2], bool)
        grid[rows[rows < im.shape[0]]] = True
        grid[:, cols[cols < im.shape[1]]] = True
        grid &= M(dilate(tr["omask"], 2 * px))      # only around the body
        im[grid] = (im[grid] * 0.55).astype(np.uint8)
    _paint(im, _outline(M(tr["omask"]), line), WHITE)
    out["prep_orig"] = im
    out["prep_dist"] = _big(_heat(C(tr["prep"]["dist_bg"]), 4 * p.bg_tol), f)
    im = _binary(M(tr["prep"]["fg"]))
    _paint(im, M(tr["prep"]["fg_raw"] & ~tr["prep"]["fg"]), LOST)
    out["prep_fg"] = im

    out["orb"] = _draw_orb(tr["orb"])

    # 2 align: silhouette before / after, ground contact point
    a = tr["align"]
    im = _dim(_big(edit, f))
    _paint(im, _outline(M(tr["omask"]), line), WHITE)
    _dot(im, at(a["contact"]), f, FROM)
    out["align_before"] = im
    im = _dim(_big(edit, f))
    _paint(im, _outline(M(m["aligned_mask"]), line), WHITE)
    c0, c1 = at(a["contact"]), at(a["contact_new"])
    _dot(im, c0, f, FROM, 4)
    _dot(im, c1, f, KEPT, 4)
    if np.hypot(c1[0] - c0[0], c1[1] - c0[1]) / px > 0.25:
        cv2.arrowedLine(im, tuple(int(round(v * f)) for v in c0), tuple(int(round(v * f)) for v in c1),
                        ALLOWED, 2, cv2.LINE_AA, tipLength=0.3)
    out["align_after"] = im

    # 3 difference image and threshold
    out["diff_heat"] = _big(_heat(C(tr["diff"]["diff"]), 3 * p.change_tol), f)
    out["diff_raw"] = _binary(M(tr["diff"]["raw"]))

    # 4 morphology: what opening removed, what closing filled, the decoration and its zone
    raw, opened, closed = tr["diff"]["raw"], tr["morph"]["opened"], tr["morph"]["closed"]
    im = _binary(M(opened))
    _paint(im, M(raw & ~opened), LOST)
    out["morph_open"] = im
    im = _binary(M(opened & closed))
    _paint(im, M(closed & ~opened), KEPT)
    out["morph_close"] = im
    im = _dim(_big(edit, f))
    _paint(im, M(m["decoration"]), DECO, 0.75)
    _paint(im, M(m["overflow"]), OVERFLOW)
    _paint(im, _outline(M(m["aligned_mask"]), line), WHITE)
    _paint(im, _outline(M(m["allowed"]), line), ALLOWED)
    out["morph_zone"] = im

    # 5 canny: both edge maps and the recall
    out["canny_orig"] = _binary(M(m["edges_orig"]))
    out["canny_edit"] = _binary(M(m["edges_edit"]))
    im = _dim(_big(edit, f), 0.35)
    _paint(im, M(tr["canny"]["excluded"]), DECO, 0.35)
    _paint(im, M(m["edges_valid"] & ~m["edges_lost"]), KEPT)
    _paint(im, M(cv2.dilate(m["edges_lost"].astype(np.uint8), np.ones((2, 2), np.uint8)) > 0), LOST)
    out["canny_score"] = im

    # 6 laplacian on the art grid (one cell = one pixel), same colour scale for both
    lap = tr["laplacian"]
    if lap is not None:
        g = lambda a: a[y0 // px:-(-y1 // px), x0 // px:-(-x1 // px)]
        vmax = float(np.percentile(np.concatenate([lap["orig"][lap["region"]], lap["edit"][lap["region"]]]), 98))
        fl = _factor(*g(lap["orig"]).shape)
        for key in ("orig", "edit"):
            im = _big(_heat(g(lap[key]), vmax), fl)
            _paint(im, _outline(_big_mask(g(lap["region"]), fl), max(1, int(fl // 4))), WHITE)
            out[f"lap_{key}"] = im
    return out
