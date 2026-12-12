"""Cause-separated structure-preservation gate for themed pixel-art edits.

Given the original asset and a generator's themed edit, report *what* broke:

  shift / scale   ORB + RANSAC similarity, identity and multi-scale template matching
                  compete; the lowest median Lab residual in the body wins (alignment)
  decoration      |edited - aligned original| -> threshold -> morphology
                  (background subtraction + segmentation)
  overflow        decoration outside the original silhouette dilated by a margin
  structure       Canny-edge recall on the uncovered body + art-grid Laplacian detail
  silhouette      body pixels that turned into background; replaced: body area changed
  palette (aux)   HSV hue-saturation histogram comparison (image retrieval)

Every threshold is expressed in *art pixels* (one cell of the pixel-art grid),
estimated from the original, so the same gate works at 1x, 2x or 4x rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class GateParams:
    bg_tol: float = 14.0          # Lab distance that separates foreground from background
    change_tol: float = 22.0      # Lab distance counted as "changed" after alignment
    margin_px: float = 2.0        # allowed decoration zone around the silhouette (art px)
    max_shift: float = 0.5        # art px
    max_scale_err: float = 0.04   # relative
    max_overflow: float = 0.03    # overflow area / body area
    min_edge_recall: float = 0.55
    min_sil_recall: float = 0.90
    max_body_changed: float = 0.60
    min_valid_edges: int = 40
    min_detail_ratio: float = 0.45  # art-grid Laplacian energy kept on the (eroded) body


@dataclass
class GateResult:
    px: int
    method: str
    dx: float
    dy: float
    scale: float
    rotation_deg: float
    shift_artpx: float
    scale_err: float
    overflow_ratio: float
    deco_ratio: float
    edge_recall: float
    sil_recall: float
    body_changed: float
    detail_ratio: float
    palette_corr: float
    orb_inliers: int
    reasons: list = field(default_factory=list)
    severity: dict = field(default_factory=dict)
    masks: dict = field(default_factory=dict, repr=False)

    @property
    def passed(self) -> bool:
        return not self.reasons

    @property
    def score(self) -> float:
        """Single 'badness' number (>1 means some cause failed) for ROC analysis."""
        return max(self.severity.values()) if self.severity else 0.0

    @property
    def primary_reason(self) -> str:
        if not self.reasons:
            return "pass"
        # if even the best alignment cannot explain most of the body, the object was
        # repainted or swapped and the shift/scale numbers are not meaningful
        if "replaced" in self.reasons:
            return "replaced"
        return max(self.reasons, key=lambda r: self.severity[r])

    def row(self) -> dict:
        keys = ["px", "method", "dx", "dy", "scale", "rotation_deg", "shift_artpx", "scale_err",
                "overflow_ratio", "deco_ratio", "edge_recall", "sil_recall", "body_changed",
                "detail_ratio", "palette_corr", "orb_inliers"]
        d = {k: getattr(self, k) for k in keys}
        d.update(passed=self.passed, primary_reason=self.primary_reason,
                 reasons="+".join(self.reasons), gate_score=self.score)
        return d


# ---------------------------------------------------------------- basics

def lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)


def lab_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab(a) - lab(b), axis=2)


def estimate_pixel_size(img: np.ndarray, mask: np.ndarray | None = None, max_k: int = 8) -> int:
    """Largest k such that the sprite is (almost) made of k x k constant blocks.

    Only blocks that touch the sprite are counted; the flat background would
    otherwise make any k look valid.
    """
    if mask is None:
        mask = np.ones(img.shape[:2], bool)
    best = 1
    for k in range(2, max_k + 1):
        ok = False
        for oy in range(k):
            for ox in range(k):
                a, m = img[oy:, ox:], mask[oy:, ox:]
                hh, ww = (a.shape[0] // k) * k, (a.shape[1] // k) * k
                blocks = a[:hh, :ww].reshape(hh // k, k, ww // k, k, -1)
                mb = m[:hh, :ww].reshape(hh // k, k, ww // k, k).any(axis=(1, 3))
                if mb.sum() < 8:
                    continue
                same = (blocks == blocks[:, :1, :, :1]).all(axis=(1, 3, 4))[mb].mean()
                if same > 0.97:
                    ok = True
                    break
            if ok:
                break
        if ok:
            best = k
    return best


def background_color(img: np.ndarray) -> np.ndarray:
    border = np.concatenate([img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3),
                             img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)])
    return np.median(border, axis=0)


def foreground(img: np.ndarray, tol: float, px: int) -> np.ndarray:
    bg = np.full_like(img, background_color(img).astype(np.uint8))
    fg = lab_dist(img, bg) > tol
    k = max(1, px // 2)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0
    return fg


def _disk(r: int) -> np.ndarray:
    r = max(int(round(r)), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(m: np.ndarray, r: float) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), _disk(r)) > 0


# ------------------------------------------------------------ alignment

def _orb_similarity(orig, omask, edit, emask, px):
    """ORB + RANSAC similarity (translation, uniform scale, rotation)."""
    up = max(1, int(np.ceil(256 / max(orig.shape[:2]))))  # ORB needs ~31px patches
    g1 = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(edit, cv2.COLOR_RGB2GRAY)
    if up > 1:
        g1 = cv2.resize(g1, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        g2 = cv2.resize(g2, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    # OpenCV feature masks must be 0/255 (a 0/1 mask silently yields no keypoints)
    m1 = cv2.resize(dilate(omask, px).astype(np.uint8) * 255, g1.shape[::-1], interpolation=cv2.INTER_NEAREST)
    m2 = cv2.resize(dilate(emask, 2 * px).astype(np.uint8) * 255, g2.shape[::-1], interpolation=cv2.INTER_NEAREST)
    orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=6, edgeThreshold=15,
                         patchSize=15, fastThreshold=8)
    k1, d1 = orb.detectAndCompute(g1, m1)
    k2, d2 = orb.detectAndCompute(g2, m2)
    if d1 is None or d2 is None or len(k1) < 6 or len(k2) < 6:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, *rest in matches if rest and m.distance < 0.8 * rest[0].distance]
    if len(good) < 6:
        return None, len(good)
    p1 = np.float32([k1[m.queryIdx].pt for m in good]) / up
    p2 = np.float32([k2[m.trainIdx].pt for m in good]) / up
    A, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC,
                                         ransacReprojThreshold=max(1.5, 0.75 * px),
                                         maxIters=4000, confidence=0.995)
    n_in = int(inl.sum()) if inl is not None else 0
    if A is None or n_in < 8:
        return None, n_in
    return A, n_in


def _template_similarity(orig, omask, edit, px):
    """Multi-scale template matching of the original body (fallback)."""
    ys, xs = np.nonzero(omask)
    pad = 2 * px
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, orig.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, orig.shape[1])
    tmpl = cv2.cvtColor(orig[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    g = cv2.cvtColor(edit, cv2.COLOR_RGB2GRAY)
    best = (-2.0, None)
    for s in np.arange(0.80, 1.251, 0.01):
        t = cv2.resize(tmpl, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        if t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1]:
            continue
        res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            # map original (x, y) -> edit: x' = s * (x - x0) + loc_x
            A = np.float32([[s, 0, loc[0] - s * x0], [0, s, loc[1] - s * y0]])
            best = (mx, A)
    return best[1]


def _residual(orig, omask, edit, A):
    h, w = edit.shape[:2]
    ow = cv2.warpAffine(orig, A, (w, h), flags=cv2.INTER_NEAREST, borderValue=(128, 128, 128))
    mw = cv2.warpAffine(omask.astype(np.uint8), A, (w, h), flags=cv2.INTER_NEAREST) > 0
    if mw.sum() < 10:
        return np.inf
    return float(np.median(lab_dist(ow, edit)[mw]))  # median: robust to decorations


def align(orig, omask, edit, emask, px):
    """Pick the candidate transform with the lowest robust residual inside the body."""
    cands = {"identity": np.float32([[1, 0, 0], [0, 1, 0]])}
    A, n_in = _orb_similarity(orig, omask, edit, emask, px)
    if A is not None:
        cands["orb_ransac"] = A.astype(np.float32)
    T = _template_similarity(orig, omask, edit, px)
    if T is not None:
        cands["template"] = T
    scored = {k: _residual(orig, omask, edit, v) for k, v in cands.items()}
    # prefer the simpler explanation unless another one is clearly better
    best = min(scored, key=scored.get)
    if best != "identity" and scored["identity"] <= scored[best] + 1.0:
        best = "identity"
    return cands[best], best, n_in


# ---------------------------------------------------------------- gate

def hs_hist(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], mask.astype(np.uint8), [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def analyze(orig: np.ndarray, omask: np.ndarray, edit: np.ndarray,
            px: int | None = None, p: GateParams | None = None, trace: bool = False) -> GateResult:
    p = p or GateParams()
    px = px or estimate_pixel_size(orig, omask)
    h, w = edit.shape[:2]
    efg = foreground(edit, p.bg_tol, px)

    A, method, n_in = align(orig, omask, edit, efg, px)
    # shift is measured at the ground contact point (bottom centre): props stand on the
    # map, so a scale change about the feet is "scale", not "shift"
    ys, xs = np.nonzero(omask)
    c = np.array([xs.mean(), float(ys.max()), 1.0])
    c2 = A @ c
    dx, dy = float(c2[0] - c[0]), float(c2[1] - c[1])
    scale = float(np.sqrt(A[0, 0] ** 2 + A[1, 0] ** 2))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))

    ow = cv2.warpAffine(orig, A, (w, h), flags=cv2.INTER_NEAREST, borderValue=tuple(int(v) for v in background_color(orig)))
    mw = cv2.warpAffine(omask.astype(np.uint8), A, (w, h), flags=cv2.INTER_NEAREST) > 0
    body_area = max(mw.sum(), 1)

    # decoration = changed foreground (background subtraction against the aligned original)
    diff = lab_dist(ow, edit)
    k = max(1, px // 2)
    changed = cv2.morphologyEx((diff > p.change_tol).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((px, px), np.uint8)) > 0
    deco = changed & efg

    allowed = dilate(mw, p.margin_px * px)
    overflow = deco & ~allowed
    overflow_ratio = overflow.sum() / body_area

    # structure: original edges that are not hidden by decoration must still exist
    blur = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), 0.3 * px + 0.3)
    e_o = cv2.Canny(blur(ow), 30, 80) > 0
    e_e = cv2.Canny(blur(edit), 30, 80) > 0
    valid = e_o & dilate(mw, 1) & ~dilate(deco, px)
    n_valid = int(valid.sum())
    hit = valid & dilate(e_e, max(1, px // 2))
    edge_recall = hit.sum() / n_valid if n_valid >= p.min_valid_edges else float("nan")

    # silhouette: body pixels that were distinguishable from the background in the
    # original but now look like background (robust to grey objects on grey bg)
    bg_e = np.full_like(edit, background_color(edit).astype(np.uint8))
    bg_o = np.full_like(ow, background_color(orig).astype(np.uint8))
    visible_o = mw & (lab_dist(ow, bg_o) > p.bg_tol)
    lost = visible_o & (lab_dist(edit, bg_e) < 0.5 * p.bg_tol)
    sil_recall = 1.0 - lost.sum() / max(visible_o.sum(), 1)

    # detail: art-pixel-level texture (dithering, bricks, planks) that must survive.
    # Measured on the art grid so the generator's sub-pixel blur does not count, and on
    # the whole body: a smoothed body is "changed", so excluding changed pixels would
    # hide exactly this defect. Known limitation: decorations add detail of their own,
    # so a heavily decorated body can hide a detail loss (see results/by_condition).
    region = mw
    detail_ratio = float("nan")
    if region.sum() >= 6 * px * px:
        small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (w // px, h // px),
                                      interpolation=cv2.INTER_AREA).astype(np.float32)
        r_s = cv2.resize(cv2.erode(region.astype(np.uint8), _disk(px // 2)), (w // px, h // px),
                         interpolation=cv2.INTER_NEAREST) > 0
        if r_s.sum() >= 6:
            lo = np.abs(cv2.Laplacian(small(ow), cv2.CV_32F))[r_s].mean()
            le = np.abs(cv2.Laplacian(small(edit), cv2.CV_32F))[r_s].mean()
            if lo > 4.0:  # flat-coloured bodies have no detail to lose
                detail_ratio = float(le / lo)
    body_changed = (changed & mw).sum() / body_area
    pal = float(cv2.compareHist(hs_hist(orig, omask), hs_hist(edit, efg), cv2.HISTCMP_CORREL))

    shift_art = float(np.hypot(dx, dy) / px)
    scale_err = abs(scale - 1.0)
    sev = {
        "shift": shift_art / p.max_shift,
        "scale": scale_err / p.max_scale_err,
        "overflow": overflow_ratio / p.max_overflow,
        "silhouette": (1 - sil_recall) / (1 - p.min_sil_recall),
        "replaced": body_changed / p.max_body_changed,
    }
    # structure = outline/edges kept AND art-pixel detail kept (the worse of the two)
    struct = []
    if not np.isnan(edge_recall):
        struct.append((1 - edge_recall) / (1 - p.min_edge_recall))
    if not np.isnan(detail_ratio):
        struct.append(max(0.0, 1 - detail_ratio) / (1 - p.min_detail_ratio))
    if struct:
        sev["structure"] = max(struct)
    reasons = [r for r, v in sev.items() if v > 1.0]

    return GateResult(
        px=px, method=method, dx=dx, dy=dy, scale=scale, rotation_deg=rot,
        shift_artpx=shift_art, scale_err=scale_err, overflow_ratio=float(overflow_ratio),
        deco_ratio=float(deco.sum() / body_area), edge_recall=float(edge_recall),
        sil_recall=float(sil_recall), body_changed=float(body_changed), detail_ratio=detail_ratio,
        palette_corr=pal,
        orb_inliers=n_in, reasons=reasons, severity={k_: float(v) for k_, v in sev.items()},
        masks={"aligned_mask": mw, "decoration": deco, "overflow": overflow, "allowed": allowed,
               "edges_lost": valid & ~hit, "edit_fg": efg,
               # trace=True keeps the intermediates for the step-by-step view (structgate/steps.py)
               **({"warped_orig": ow, "diff": diff, "changed": changed, "edges_orig": e_o,
                   "edges_edit": e_e, "edges_valid": valid} if trace else {})},
    )
