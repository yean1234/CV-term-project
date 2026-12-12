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
from structgate.gate import GateParams, background_color, lab_dist
from structgate.steps import draw as draw_steps
from structgate.steps import trace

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
        raise ImageError("이미지를 읽을 수 없습니다. PNG, JPG, WebP만 됩니다.")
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
    "shift": "위치만 보정하면 됩니다.",
    "scale": "크기를 보정하거나 다시 생성해야 합니다.",
    "overflow": "넘친 부분만 잘라내면 됩니다.",
    "silhouette": "본체 일부가 사라져서 다시 생성해야 합니다.",
    "structure": "윤곽이나 질감이 뭉개져서 다시 생성해야 합니다.",
    "replaced": "본체가 바뀌어서 다시 생성해야 합니다.",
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
        struct_bits.append(f"윤곽 {r.edge_recall:.0%}")
    if not math.isnan(r.detail_ratio):
        struct_bits.append(f"디테일 {min(r.detail_ratio, 1.0):.0%}")
    return [
        row("shift", f"{r.shift_artpx:.2f} 아트px", f"{p.max_shift:g} 아트px",
            f"x {r.dx:+.1f}px, y {r.dy:+.1f}px, 바닥 중앙 기준"),
        row("scale", f"{r.scale:.3f}배", f"±{p.max_scale_err:.0%}"),
        row("overflow", f"본체의 {r.overflow_ratio:.1%}", f"{p.max_overflow:.0%}",
            f"실루엣 바깥 {p.margin_px:g} 아트px까지는 장식 허용"),
        row("silhouette", f"{1 - r.sil_recall:.1%} 손실", f"{1 - p.min_sil_recall:.0%}"),
        row("structure", ", ".join(struct_bits) + " 유지" if struct_bits else "윤곽 부족",
            f"윤곽 {p.min_edge_recall:.0%}, 디테일 {p.min_detail_ratio:.0%} 이상",
            "장식에 가려지지 않은 원본 윤곽 기준"),
        row("replaced", f"본체의 {r.body_changed:.0%} 변경", f"{p.max_body_changed:.0%}",
            "정렬 후에도 달라진 본체 면적"),
    ]


def score(orig: np.ndarray, omask: np.ndarray, edit: np.ndarray) -> dict:
    """Everything the page shows for one (original, edit) pair."""
    if omask.sum() < 16:
        raise ImageError("원본에서 물체를 찾지 못했습니다. 투명 배경이나 단색 배경 이미지를 쓰세요.")
    p = GateParams()
    tr = trace(orig, omask, edit, p=p)      # runs gate.analyze once and keeps what each step saw
    r = tr["result"]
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
    return {"ssim": ssim, "gate": gate, "compare": _compare(ssim, gate, r), "steps": _steps(tr),
            "size": {"w": int(orig.shape[1]), "h": int(orig.shape[0])}}


# ------------------------------------------------------------------- steps
# The step-by-step panel: what structgate/gate.py does, in the order of the write-up.
# Line numbers point at structgate/gate.py.

METHOD_LABEL = {"identity": "변환 없음", "orb_ransac": "ORB + RANSAC", "template": "템플릿 매칭"}


def _pct(v: float, digits: int = 0) -> str:
    return "측정 안 함" if v is None or math.isnan(v) else f"{v:.{digits}%}"


def _steps(tr: dict) -> list[dict]:
    r, p, px = tr["result"], tr["params"], tr["px"]
    pics = draw_steps(tr)
    h, w = tr["edit"].shape[:2]

    def figs(*items):
        return [{"src": png_data_url(pics[k]), "cap": cap, "wide": k == "orb"} for k, cap in items if k in pics]

    bg = tr["prep"]["bg_edit"].astype(int)
    o, a, lap = tr["orb"], tr["align"], tr["laplacian"]
    n_good, n_in = len(o["good"]), int(o["inliers"].sum())
    if n_good < 6:
        orb_verdict = "ratio test를 통과한 짝이 6쌍 미만이라 ORB 후보는 없습니다."
    elif n_in < 8:
        orb_verdict = "inlier가 8개 미만이라 ORB 후보는 기각됐습니다."
    else:
        orb_verdict = "ORB + RANSAC 후보가 만들어졌습니다."
    resid = " · ".join(f"{METHOD_LABEL[k]} {v:.1f}" if math.isfinite(v) else f"{METHOD_LABEL[k]} 계산 불가"
                       for k, v in a["residual"].items())
    best_raw = min(a["residual"], key=a["residual"].get)
    chosen = METHOD_LABEL[a["chosen"]]
    if a["chosen"] == "identity" and best_raw != "identity":
        chosen += f" ({METHOD_LABEL[best_raw]}와 차이 1.0 이내라 단순한 쪽)"
    raw_n = int(tr["diff"]["raw"].sum())

    steps = [
        {"key": "prep", "num": "0", "short": "준비", "title": "배경색, 전경, 아트 픽셀",
         "tech": "Lab 색공간 · opening", "code": "L93–142, L246–249", "feeds": [],
         "text": "테두리 3px의 중앙값을 배경색으로 잡고, 픽셀마다 배경색과의 Lab 거리 ΔE를 잽니다. "
                 f"ΔE가 {p.bg_tol:g}보다 크면 물체(전경)이고, opening으로 반 칸보다 작은 점을 지웁니다. "
                 "아트 픽셀 크기는 그림이 k×k 같은 색 블록으로 97% 이상 이뤄지는 가장 큰 k이고, "
                 "뒤의 모든 허용치는 이 칸 단위로 정해 둡니다.",
         "figs": figs(("prep_orig", "원본과 실루엣 M (흰 선). 격자 한 칸이 아트 픽셀"),
                      ("prep_dist", "편집본의 배경색 거리 ΔE. 밝을수록 배경과 다름"),
                      ("prep_fg", f"편집본 전경: ΔE > {p.bg_tol:g} 후 opening. 빨강은 지운 점")),
         "facts": [["배경색", f"rgb({bg[0]}, {bg[1]}, {bg[2]})"],
                   ["아트 픽셀", f"{px}px (한 칸 = {px}×{px})"],
                   ["원본 실루엣 M", "알파 채널, 없으면 배경색과 다른 곳"],
                   ["본체 면적", f"{int(tr['omask'].sum()):,}px"]]},

        {"key": "orb", "num": "1", "short": "ORB 매칭", "title": "특징점을 찾아 짝짓기",
         "tech": "ORB (FAST + BRIEF) · Hamming · ratio test · RANSAC", "code": "L156–185", "feeds": [],
         "text": (f"작은 그림은 ORB 패치가 들어가지 않아서 긴 변이 256px가 되게 nearest로 {o['up']}배 키웁니다. "
                  if o["up"] > 1 else "이 그림은 ORB 패치가 들어갈 만큼 커서 그대로 씁니다. ") +
                 "실루엣 근처에서만 FAST 코너를 찾고 BRIEF 이진 지문을 만든 뒤, Hamming 거리로 짝을 짓습니다. "
                 "가장 가까운 후보가 두 번째보다 확실히 가까울 때만 남기고(ratio 0.8), "
                 "RANSAC이 그중 같은 유사변환에 동의하는 짝만 고릅니다.",
         "figs": figs(("orb", "왼쪽 원본, 오른쪽 편집본. 초록은 RANSAC이 채택한 짝, 빨강은 버린 짝, "
                              "파란 원은 FAST 코너 (선은 일부만 표시)")),
         "facts": [["특징점", f"원본 {len(o['k1'])}개, 편집본 {len(o['k2'])}개"],
                   ["ratio test 통과", f"{n_good}쌍"],
                   ["RANSAC inlier", f"{n_in}개 (8개 미만이면 기각)"],
                   ["결과", orb_verdict]]},

        {"key": "align", "num": "2", "short": "정렬", "title": "후보 변환 중 잔차가 가장 작은 것",
         "tech": "유사변환 · 템플릿 매칭 · 중앙값", "code": "L188–233, L251–259", "feeds": ["shift", "scale"],
         "text": "변환 없음, ORB + RANSAC, 다중 배율 템플릿 매칭(0.80~1.25배) 세 후보로 원본을 옮겨 보고, "
                 "본체 안 Lab 잔차의 중앙값이 가장 작은 것을 고릅니다. 중앙값이라 장식이 일부 덮어도 흔들리지 않습니다. "
                 "고른 행렬에서 배율 s = √(a²+b²)를 읽고, 이동은 바닥 중앙(접지점)이 옮겨 간 거리로 잽니다.",
         "figs": figs(("align_before", "정렬 전: 원본 실루엣을 그대로 겹침. 주황 점은 원본 접지점"),
                      ("align_after", "정렬 후: 고른 변환으로 옮긴 실루엣. 초록 점은 옮겨 간 접지점")),
         "facts": [["잔차 중앙값", resid],
                   ["채택", chosen],
                   ["배율", f"{r.scale:.3f}배, 회전 {r.rotation_deg:+.1f}°"],
                   ["접지점 이동", f"x {r.dx:+.1f}px, y {r.dy:+.1f}px = {r.shift_artpx:.2f} 아트px"]]},

        {"key": "diff", "num": "3", "short": "차영상", "title": "정렬된 원본과의 차이 → 임계값",
         "tech": "배경 차분 · global threshold", "code": "L265–268, L285–291, L310",
         "feeds": ["replaced", "silhouette"],
         "text": "배경 차분의 배경 모델 자리에 정렬된 원본을 넣습니다. 픽셀마다 ΔE(정렬된 원본, 편집본)를 재고 "
                 f"고정 임계값 {p.change_tol:g}를 넘으면 바뀐 곳입니다. Otsu 대신 고정값을 써서 그림마다 기준이 "
                 "흔들리지 않게 했습니다. 정렬한 뒤에도 본체 대부분이 바뀌었으면 다른 물체로 봅니다.",
         "figs": figs(("diff_heat", "차영상 ΔE. 밝을수록 많이 바뀜"),
                      ("diff_raw", f"ΔE > {p.change_tol:g} 이진화")),
         "facts": [["임계값", f"ΔE > {p.change_tol:g}"],
                   ["넘은 픽셀", f"{raw_n:,}px"],
                   ["본체 변경 (교체)", f"{r.body_changed:.0%}, 허용 {p.max_body_changed:.0%}"],
                   ["실루엣 손실", f"{1 - r.sil_recall:.1%}, 허용 {1 - p.min_sil_recall:.0%}"]]},

        {"key": "morph", "num": "4", "short": "Morphology", "title": "마스크 다듬기와 허용 구역",
         "tech": "opening · closing · dilation", "code": "L267–274", "feeds": ["overflow"],
         "text": f"opening({tr['morph']['k_open']}×{tr['morph']['k_open']}, 반 칸)으로 생성기가 다시 그리며 생긴 점을 지우고, "
                 f"closing({px}×{px}, 한 칸)으로 장식 덩어리 속 구멍을 메웁니다. 여기에 편집본 전경을 AND 하면 장식 마스크입니다. "
                 f"원본 실루엣을 원판으로 {p.margin_px:g}칸 dilation한 곳이 허용 구역이고, 그 밖의 장식이 영역 넘침입니다.",
         "figs": figs(("morph_open", "opening 후. 빨강은 지워진 점"),
                      ("morph_close", "closing 후. 초록은 메워진 구멍"),
                      ("morph_zone", "하늘색 장식, 자홍 넘침, 노란 선 허용 구역, 흰 선 실루엣")),
         "facts": [["장식 면적", f"본체의 {r.deco_ratio:.0%}"],
                   ["허용 구역", f"실루엣 + 반지름 {p.margin_px * px:g}px 원판"],
                   ["넘침", f"본체의 {r.overflow_ratio:.1%}, 허용 {p.max_overflow:.0%}"]]},

        {"key": "canny", "num": "5", "short": "Canny", "title": "원본 윤곽이 남았나",
         "tech": "Gaussian blur · Canny · 재현율", "code": "L276–283", "feeds": ["structure"],
         "text": f"칸 크기에 비례한 σ = 0.3·px + 0.3 = {tr['canny']['sigma']:.1f}로 흐린 뒤 Canny(30, 80)로 두 그림의 윤곽을 뽑습니다. "
                 "장식에 가려진 원본 윤곽은 지워진 게 아니라 가려진 것이므로 채점에서 빼고, "
                 "남은 원본 윤곽 중 편집본의 반 칸 안에 윤곽이 있는 비율을 셉니다.",
         "figs": figs(("canny_orig", "정렬된 원본의 Canny"),
                      ("canny_edit", "편집본의 Canny"),
                      ("canny_score", "초록 유지, 빨강 사라짐, 하늘색은 장식이라 제외")),
         "facts": [["채점 대상 윤곽", f"{tr['canny']['n_valid']:,}px (40px 미만이면 측정 안 함)"],
                   ["재현율", f"{_pct(r.edge_recall)}, 기준 {p.min_edge_recall:.0%} 이상"]]},

        {"key": "laplacian", "num": "6", "short": "Laplacian", "title": "칸 단위 무늬가 남았나",
         "tech": "2차 미분 필터 · INTER_AREA 축소", "code": "L293–309", "feeds": ["structure"],
         "text": f"INTER_AREA로 {w}×{h}를 {w // px}×{h // px}로 줄여 한 칸이 한 픽셀이 되게 합니다. "
                 "생성기의 칸 안쪽 블러는 평균에 묻히고 칸 단위 무늬만 남습니다. "
                 "가장자리를 반 칸 깎은 본체 안에서 |∇²|의 평균을 원본과 비교합니다.",
         "figs": figs(("lap_orig", "원본 |∇²|. 한 칸 = 한 픽셀"),
                      ("lap_edit", "편집본 |∇²|. 원본과 같은 색 척도")),
         "facts": ([["원본 L_O", f"{lap['L_o']:.1f}"], ["편집본 L_E", f"{lap['L_e']:.1f}"]] if lap else
                   [["측정", "본체가 너무 작아 측정 안 함"]]) +
                  [["비율 L_E / L_O", f"{_pct(r.detail_ratio)}, 기준 {p.min_detail_ratio:.0%} 이상"
                    if not math.isnan(r.detail_ratio) else "측정 안 함 (원본이 단색에 가까움)"]]},

        {"key": "verdict", "num": "7", "short": "판정", "title": "원인마다 측정값 ÷ 허용치",
         "tech": "정규화 심각도", "code": "L313–330",
         "feeds": ["shift", "scale", "overflow", "silhouette", "structure", "replaced"],
         "text": "원인마다 측정값을 허용치로 나눠 심각도를 만듭니다. 1을 넘는 원인이 하나라도 있으면 탈락하고, "
                 "대표 원인은 심각도가 가장 큰 것입니다. 교체가 걸리면 이동·배율 숫자는 의미가 없으므로 교체를 앞세웁니다.",
         "figs": [],
         "facts": [["탈락 원인", ", ".join(CAUSE_LABEL[k] for k in r.reasons) or "없음"],
                   ["가장 큰 심각도", f"{r.score:.2f}" + (" (1 초과 → 탈락)" if r.score > 1 else " (1 이하 → 통과)")]]},
    ]
    return steps


def _compare(ssim: dict, gate: dict, r) -> dict:
    """Whether the two graders agree, and the reason when they do not."""
    s_ok, g_ok = ssim["passed"], gate["passed"]
    cause = gate["primary_label"]
    if s_ok and g_ok:
        return {"kind": "agree-pass", "title": "둘 다 통과", "body": "SSIM과 지표 모두 기준 안입니다."}
    if not s_ok and not g_ok:
        return {"kind": "agree-fail", "title": "둘 다 탈락",
                "body": f"지표가 잡은 원인은 {cause}입니다. " + gate["action"]}
    if s_ok:
        return {"kind": "ssim-missed", "title": "SSIM 통과, 지표 탈락",
                "body": f"SSIM 점수는 높지만 {cause} 때문에 지표에서 탈락했습니다. " + gate["action"]}
    return {"kind": "ssim-overkill", "title": "SSIM 탈락, 지표 통과",
            "body": f"장식이 본체 면적의 {r.deco_ratio:.0%}를 덮어서 SSIM이 내려갔습니다. "
                    "위치, 크기, 윤곽은 허용치 안입니다."}
