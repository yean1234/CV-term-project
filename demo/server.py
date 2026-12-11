"""FastAPI app for the demo.

    python -m demo            # http://127.0.0.1:7860

    GET  /api/config          engines, example requests, SSIM pass marks
    GET  /api/sample/{kind}   a procedural sprite (PNG with alpha)
    POST /api/edit            asset + request -> edit, SSIM, cause-separated gate
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from structgate.sprites import KINDS, make_sprite

from . import editors, pipeline, simulator

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 12 * 1024 * 1024

KIND_LABEL = {"tree": "나무", "house": "집", "stall": "노점", "fountain": "분수",
              "rock": "바위", "lamp": "가로등", "chest": "상자", "barrel": "통"}

EXAMPLES = [
    {"label": "눈 쌓기", "text": "지붕과 윗면에 눈이 소복이 쌓이게 해 줘"},
    {"label": "전구줄", "text": "크리스마스 전구줄을 둘러 줘"},
    {"label": "화려하게", "text": "눈과 전구, 오너먼트로 화려하게 꾸며 줘"},
    {"label": "영어로 살짝", "text": "Add a light dusting of snow and a few small ornaments"},
]


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from .env at the repo root (no extra dependency)."""
    f = ROOT / ".env"
    if not f.is_file():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_dotenv()
app = FastAPI(title="structgate demo", docs_url=None, redoc_url=None)


def _env_token() -> str:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""


@app.exception_handler(pipeline.ImageError)
async def _image_error(_, exc: pipeline.ImageError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(editors.EditError)
async def _edit_error(_, exc: editors.EditError):
    return JSONResponse({"detail": str(exc)}, status_code=exc.status)


@app.get("/api/config")
def config():
    avail = editors.availability(bool(_env_token()))
    th = pipeline.ssim_thresholds()
    return {
        "engines": [{"key": e.key, "kind": e.kind, "name": e.name, "blurb": e.blurb,
                     "model": e.model, "license": e.license, **avail[e.key]} for e in editors.ENGINES],
        "token_from_env": bool(_env_token()),
        "samples": [{"kind": k, "label": KIND_LABEL[k]} for k in KINDS],
        "examples": EXAMPLES,
        "defects": [{"key": k, "label": v} for k, v in simulator.DEFECTS.items()],
        "thresholds": th,
        "guard": editors.GUARD,
    }


@app.get("/api/sample/{kind}")
def sample(kind: str, seed: int = 7, k: int = 4, canvas: int = 64):
    if kind not in KINDS:
        raise HTTPException(404, "없는 예시입니다.")
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    spr = make_sprite(kind, rng)
    h, w = spr.shape[:2]
    layer = np.zeros((canvas, canvas, 4), np.uint8)
    y0, x0 = canvas - h - 9, (canvas - w) // 2
    layer[y0:y0 + h, x0:x0 + w] = spr
    k = int(np.clip(k, 1, 8))
    up = np.repeat(np.repeat(layer, k, axis=0), k, axis=1)
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(up, cv2.COLOR_RGBA2BGRA))
    return Response(buf.tobytes(), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"})


async def _read(upload: Optional[UploadFile], what: str) -> bytes:
    if upload is None:
        raise pipeline.ImageError(f"{what}를 올려 주세요.")
    data = await upload.read()
    if not data:
        raise pipeline.ImageError(f"{what} 파일이 비어 있습니다.")
    if len(data) > MAX_UPLOAD:
        raise pipeline.ImageError(f"{what} 파일이 너무 큽니다. 12MB 이하로 올려 주세요.")
    return data


@app.post("/api/edit")
async def edit(
    image: UploadFile = File(None),
    edited: UploadFile = File(None),
    prompt: str = Form(""),
    engine: str = Form("sim"),
    guard: bool = Form(True),
    defect: str = Form("none"),
    seed: int = Form(0),
    x_hf_token: Optional[str] = Header(None),
):
    eng = editors.BY_KEY.get(engine)
    if eng is None:
        raise HTTPException(400, "알 수 없는 편집 방법입니다.")
    prompt = prompt.strip()
    if eng.kind != "upload" and not prompt:
        raise pipeline.ImageError("어떤 장식을 입힐지 적어 주세요.")
    if len(prompt) > 1000:
        raise pipeline.ImageError("요청이 너무 깁니다. 1000자 안으로 줄여 주세요.")
    if defect not in simulator.DEFECTS:
        defect = "none"

    orig_bytes = await _read(image, "원본 에셋")
    edit_bytes = await _read(edited, "편집본") if eng.kind == "upload" else None
    token = (x_hf_token or "").strip() or _env_token()

    from starlette.concurrency import run_in_threadpool

    return await run_in_threadpool(_run, eng, orig_bytes, edit_bytes, prompt, guard, defect, seed, token)


def _run(eng: editors.Engine, orig_bytes: bytes, edit_bytes: Optional[bytes], prompt: str,
         guard: bool, defect: str, seed: int, token: str) -> dict:
    warnings = []
    rgb, alpha = pipeline.decode_image(orig_bytes)
    rgb, alpha, reduced = pipeline.limit_size(rgb, alpha)
    if reduced:
        warnings.append(f"원본이 커서 긴 변을 {pipeline.MAX_SIDE}px로 줄여 분석했습니다.")
    omask = pipeline.body_mask(rgb, alpha)
    cover = float(omask.mean())
    if cover > 0.85:
        warnings.append("배경이 단색이나 투명이 아닌 것 같습니다. 물체와 배경을 가르지 못하면 판정이 부정확합니다.")

    t0 = time.perf_counter()
    info = {"key": eng.key, "kind": eng.kind, "name": eng.name, "model": eng.model}
    if eng.kind == "upload":
        e_rgb, e_alpha = pipeline.decode_image(edit_bytes)
        if e_alpha is not None:  # a transparent edit sits on the original's background, not on grey
            e_rgb[~e_alpha] = pipeline.background_color(rgb).astype(np.uint8)
        if e_rgb.shape == rgb.shape and np.array_equal(e_rgb, rgb):
            warnings.append("원본과 편집본이 같은 이미지입니다. 편집본 자리에 장식을 입힌 결과를 올렸는지 확인해 주세요.")
        if abs(e_rgb.shape[0] / e_rgb.shape[1] - rgb.shape[0] / rgb.shape[1]) > 0.02:
            warnings.append("편집본의 가로세로 비율이 원본과 다릅니다. 원본 크기에 맞춰 늘려서 비교했습니다.")
        edit_img = pipeline.fit_to(e_rgb, rgb.shape[:2])
    elif eng.kind == "sim":
        edit_img, sim = simulator.simulate(rgb, omask, prompt, defect, seed)
        info["read_as"] = sim["read_as"]
        info["defect"] = simulator.DEFECTS[defect] if defect != "none" else ""
    else:
        sent = editors.build_prompt(prompt, guard)
        canvas, framing = pipeline.to_model_canvas(rgb)
        if eng.kind == "space":
            out = editors.run_space(eng, canvas, sent, token)
            info["space"] = eng.space
        elif eng.kind == "hosted":
            out = editors.run_hosted(eng, canvas, sent, token)
        else:
            out = editors.run_local(eng, canvas, sent)
        edit_img, reshaped = pipeline.from_model_canvas(out, framing)
        if reshaped:
            warnings.append("모델이 다른 가로세로 비율로 그렸습니다. 원본 크기에 맞춰 늘려서 비교했습니다.")
        info["prompt_sent"] = sent
        info["model_size"] = f"{out.shape[1]}×{out.shape[0]}"
    info["seconds"] = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    result = pipeline.score(rgb, omask, edit_img)
    info["score_seconds"] = round(time.perf_counter() - t1, 2)
    result.update(original=pipeline.png_data_url(rgb), edited=pipeline.png_data_url(edit_img),
                  engine=info, warnings=warnings, prompt=prompt)
    return result


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
