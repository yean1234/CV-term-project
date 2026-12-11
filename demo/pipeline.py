"""Image plumbing for the demo: decode uploads, frame them for a generator, score the result.

The generator never sees the asset at its own resolution.  Editing models work at
about one megapixel, so the asset is centred on a square canvas, enlarged by an
*integer* factor with nearest-neighbour (art pixels stay square) and padded to the
model size.  The inverse crops the padding and box-averages back, so one output
pixel of the model maps onto the original art grid without resampling drift.
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from structgate.baselines import ssim_global, ssim_map
from structgate.gate import GateParams, analyze, background_color, lab_dist

ROOT = Path(__file__).resolve().parents[1]
MODEL_SIDE = 1024      # canvas sent to the generator
MAX_SIDE = 1024        # larger uploads are reduced before analysis
FLAT_BG = 128          # transparent pixels are composited onto this grey, as in the benchmark

# SSIM has no natural pass mark, so the demo uses the ones tuned on the synthetic dev
# set (the same thresholds the README reports results for).
_FALLBACK_THRESHOLDS = {"ssim": 0.899, "ssim_masked": 0.510}


def ssim_thresholds() -> dict:
    try:
        s = json.loads((ROOT / "results" / "synthetic" / "summary.json").read_text(encoding="utf-8"))
        return {"ssim": float(s["ssim"]["threshold"]), "ssim_masked": float(s["ssim_masked"]["threshold"])}
    except (OSError, KeyError, ValueError):
        return dict(_FALLBACK_THRESHOLDS)


class ImageError(ValueError):
    """The upload cannot be used; the message is shown to the user."""


# ------------------------------------------------------------------ decode

def decode_image(data: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """bytes -> (RGB uint8, alpha mask or None).  Transparent pixels become flat grey."""
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ImageError("이미지를 읽을 수 없습니다. PNG, JPG, WebP 파일을 올려 주세요.")
    if im.dtype != np.uint8:
        im = cv2.convertScaleAbs(im, alpha=255.0 / float(np.iinfo(im.dtype).max))
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    alpha = None
    if im.shape[2] == 4:
        alpha = im[..., 3] > 0
        rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
        if alpha.all() or not alpha.any():
            alpha = None
        else:
            rgb = np.where(alpha[..., None], rgb, np.full_like(rgb, FLAT_BG))
    else:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb), alpha


def body_mask(rgb: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """Alpha if the asset has it, otherwise everything that differs from the border colour."""
    if alpha is not None:
        return alpha
    bg = np.full_like(rgb, background_color(rgb).astype(np.uint8))
    return lab_dist(rgb, bg) > 3.0


def limit_size(rgb: np.ndarray, alpha: np.ndarray | None):
    """Reduce very large uploads.  Returns (rgb, alpha, was_reduced)."""
    h, w = rgb.shape[:2]
    side = max(h, w)
    if side <= MAX_SIDE:
        return rgb, alpha, False
    s = MAX_SIDE / side
    size = (max(1, round(w * s)), max(1, round(h * s)))
    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    if alpha is not None:
        alpha = cv2.resize(alpha.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return rgb, alpha, True


# ----------------------------------------------------------------- framing

@dataclass
class Framing:
    h: int
    w: int
    y0: int        # asset offset inside the square, original pixels
    x0: int
    side: int      # square side, original pixels
    factor: int    # integer enlargement (0 = the asset was larger than the model canvas)
    pad: int       # border added after enlargement, model pixels


def to_model_canvas(rgb: np.ndarray) -> tuple[np.ndarray, Framing]:
    h, w = rgb.shape[:2]
    bg = background_color(rgb).astype(np.uint8)
    side = max(h, w)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq = np.empty((side, side, 3), np.uint8)
    sq[:] = bg
    sq[y0:y0 + h, x0:x0 + w] = rgb
    if side > MODEL_SIDE:
        out = cv2.resize(sq, (MODEL_SIDE, MODEL_SIDE), interpolation=cv2.INTER_AREA)
        return out, Framing(h, w, y0, x0, side, 0, 0)
    f = MODEL_SIDE // side
    up = np.repeat(np.repeat(sq, f, axis=0), f, axis=1)
    pad = (MODEL_SIDE - side * f) // 2
    out = np.empty((MODEL_SIDE, MODEL_SIDE, 3), np.uint8)
    out[:] = bg
    out[pad:pad + side * f, pad:pad + side * f] = up
    return out, Framing(h, w, y0, x0, side, f, pad)


def from_model_canvas(out: np.ndarray, fr: Framing) -> tuple[np.ndarray, bool]:
    """Model output -> original canvas.  Also reports whether the model changed the aspect."""
    oh, ow = out.shape[:2]
    reshaped = abs(oh - ow) > 0.02 * max(oh, ow)
    if (oh, ow) != (MODEL_SIDE, MODEL_SIDE):
        interp = cv2.INTER_AREA if max(oh, ow) > MODEL_SIDE else cv2.INTER_CUBIC
        out = cv2.resize(out, (MODEL_SIDE, MODEL_SIDE), interpolation=interp)
    if fr.factor == 0:
        sq = cv2.resize(out, (fr.side, fr.side), interpolation=cv2.INTER_CUBIC)
    else:
        n = fr.side * fr.factor
        crop = out[fr.pad:fr.pad + n, fr.pad:fr.pad + n]
        sq = cv2.resize(crop, (fr.side, fr.side), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(sq[fr.y0:fr.y0 + fr.h, fr.x0:fr.x0 + fr.w]), reshaped


def fit_to(edit: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """An edit the user brought themselves: same rule as scripts/run_pairs.py."""
    h, w = shape
    if edit.shape[:2] == (h, w):
        return edit
    interp = cv2.INTER_AREA if edit.shape[0] >= h else cv2.INTER_CUBIC
    return cv2.resize(edit, (w, h), interpolation=interp)


# ------------------------------------------------------------------ encode

def png_data_url(img: np.ndarray) -> str:
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    else:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def _layer(mask: np.ndarray, color, alpha: int = 255) -> str:
    out = np.zeros((*mask.shape, 4), np.uint8)
    out[mask] = (*color, alpha)
    return png_data_url(out)


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return (cv2.dilate(m, k) - m) > 0


# sequential, one hue, light -> dark: where SSIM says the image changed
_HEAT = np.array([[244, 246, 250], [120, 144, 240], [39, 67, 214], [14, 20, 64]], np.float32)


def _heatmap(smap: np.ndarray) -> np.ndarray:
    t = np.clip(1.0 - smap, 0.0, 1.0) * (len(_HEAT) - 1)
    i = np.minimum(t.astype(int), len(_HEAT) - 2)
    f = (t - i)[..., None]
    return (_HEAT[i] * (1 - f) + _HEAT[i + 1] * f).astype(np.uint8)


# ------------------------------------------------------------------- score

CAUSE_LABEL = {
    "pass": "통과",
    "shift": "본체 이동",
    "scale": "배율 변화",
    "overflow": "영역 넘침",
    "silhouette": "실루엣 손실",
    "structure": "윤곽·디테일 손실",
    "replaced": "다른 물체로 교체",
}

# what a pipeline would do with each verdict (the reason a single score is not enough)
CAUSE_ACTION = {
    "shift": "다시 생성할 필요 없이 위치만 되돌리면 됩니다.",
    "scale": "크기를 원래 배율로 되돌리거나 다시 생성합니다.",
    "overflow": "허용 영역 밖으로 나간 장식만 잘라 내면 됩니다.",
    "silhouette": "본체 일부가 배경으로 사라졌습니다. 다시 생성합니다.",
    "structure": "본체의 윤곽이나 질감이 뭉개졌습니다. 다시 생성합니다.",
    "replaced": "본체가 다른 그림으로 바뀌었습니다. 다시 생성합니다.",
}


def _num(v: float) -> float | None:
    return None if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else float(v)


def _causes(r, p: GateParams) -> list[dict]:
    def row(key, measured, limit, note=""):
        sev = r.severity.get(key)
        return {"key": key, "label": CAUSE_LABEL[key], "measured": measured, "limit": limit,
                "severity": _num(sev), "failed": key in r.reasons, "note": note}

    struct_bits = []
    if not math.isnan(r.edge_recall):
        struct_bits.append(f"윤곽 {r.edge_recall:.0%} 유지")
    if not math.isnan(r.detail_ratio):
        struct_bits.append(f"디테일 {min(r.detail_ratio, 1.0):.0%} 유지")
    return [
        row("shift", f"{r.shift_artpx:.2f} 아트px", f"{p.max_shift:g} 아트px까지",
            f"x {r.dx:+.1f}px, y {r.dy:+.1f}px (접지점 기준)"),
        row("scale", f"{r.scale:.3f}배", f"±{p.max_scale_err:.0%}까지"),
        row("overflow", f"본체 면적의 {r.overflow_ratio:.1%}", f"{p.max_overflow:.0%}까지",
            f"실루엣에서 {p.margin_px:g} 아트px 안쪽까지는 장식 허용"),
        row("silhouette", f"{1 - r.sil_recall:.1%} 사라짐", f"{1 - p.min_sil_recall:.0%}까지"),
        row("structure", ", ".join(struct_bits) or "잴 윤곽이 부족함",
            f"윤곽 {p.min_edge_recall:.0%}, 디테일 {p.min_detail_ratio:.0%} 이상",
            "장식이 가리지 않은 원본 윤곽만 셉니다"),
        row("replaced", f"본체의 {r.body_changed:.0%}가 바뀜", f"{p.max_body_changed:.0%}까지",
            "정렬한 뒤에도 달라진 본체 면적"),
    ]


def score(orig: np.ndarray, omask: np.ndarray, edit: np.ndarray) -> dict:
    """Everything the page shows for one (original, edit) pair."""
    if omask.sum() < 16:
        raise ImageError("원본에서 물체를 찾지 못했습니다. 배경이 투명하거나 단색인 에셋을 올려 주세요.")
    p = GateParams()
    r = analyze(orig, omask, edit, p=p)
    th = ssim_thresholds()
    smap = ssim_map(orig, edit)
    s_global = ssim_global(orig, edit)
    s_masked = float(smap[omask].mean())
    px = r.px
    line = max(1, round(max(orig.shape[:2]) / 256))

    ssim_pass = s_global >= th["ssim"]
    gate = {
        "passed": r.passed,
        "primary": r.primary_reason,
        "primary_label": CAUSE_LABEL[r.primary_reason],
        "reasons": [{"key": k, "label": CAUSE_LABEL[k]} for k in r.reasons],
        "action": CAUSE_ACTION.get(r.primary_reason, ""),
        "score": _num(r.score),
        "causes": _causes(r, p),
        "px": px,
        "method": r.method,
        "orb_inliers": r.orb_inliers,
        "deco_ratio": _num(r.deco_ratio),
        "palette_corr": _num(r.palette_corr),
        "layers": {
            "decoration": _layer(r.masks["decoration"], (60, 200, 255), 150),
            "overflow": _layer(r.masks["overflow"], (255, 40, 200), 235),
            "edges_lost": _layer(cv2.dilate(r.masks["edges_lost"].astype(np.uint8),
                                            np.ones((line + 1, line + 1), np.uint8)) > 0, (255, 60, 40)),
            "silhouette": _layer(_outline(r.masks["aligned_mask"], line), (255, 255, 255)),
            "allowed": _layer(_outline(r.masks["allowed"], line), (255, 230, 0)),
        },
    }
    ssim = {
        "value": s_global,
        "threshold": th["ssim"],
        "passed": bool(ssim_pass),
        "masked": s_masked,
        "masked_threshold": th["ssim_masked"],
        "masked_passed": bool(s_masked >= th["ssim_masked"]),
        "map": png_data_url(_heatmap(smap)),
    }
    return {"ssim": ssim, "gate": gate, "compare": _compare(ssim, gate, r),
            "size": {"w": int(orig.shape[1]), "h": int(orig.shape[0])}}


def _compare(ssim: dict, gate: dict, r) -> dict:
    """One sentence on whether the two graders agree, and why not when they do not."""
    s_ok, g_ok = ssim["passed"], gate["passed"]
    if s_ok and g_ok:
        return {"kind": "agree-pass", "title": "두 채점기 모두 통과",
                "body": "편집본이 원본과 충분히 비슷하고, 깨진 원인도 없습니다."}
    if not s_ok and not g_ok:
        return {"kind": "agree-fail", "title": "두 채점기 모두 탈락",
                "body": f"SSIM은 탈락이라는 것만 알려 줍니다. 지표가 짚은 원인은 {gate['primary_label']}입니다. "
                        + gate["action"]}
    if s_ok:
        return {"kind": "ssim-missed", "title": "SSIM은 통과시켰지만 지표는 탈락시켰습니다",
                "body": f"전체 유사도는 높지만 지표가 짚은 원인은 {gate['primary_label']}입니다. " + gate["action"]}
    return {"kind": "ssim-overkill", "title": "SSIM은 탈락시켰지만 지표는 통과시켰습니다",
            "body": f"SSIM 점수를 깎은 것은 새로 얹힌 장식입니다(본체 면적의 {r.deco_ratio:.0%}). "
                    "본체의 위치, 크기, 윤곽은 허용치 안에 있습니다."}
