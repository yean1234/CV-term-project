"""Editing back ends: open instruction-editing models, behind one call.

    space    public Hugging Face Spaces on ZeroGPU (free; a token is optional)
    local    the same kind of model through diffusers on this machine
    sim      demo/simulator.py, a rule-based stand-in (handled by the server)

All of them take the framed asset (see pipeline.to_model_canvas) and a text
instruction and return an RGB image.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import numpy as np

from .pipeline import MODEL_SIDE, png_bytes


class EditError(RuntimeError):
    """A failure the user can act on; the message is shown as-is."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Engine:
    key: str
    kind: str          # "space" | "local" | "sim" | "upload"
    name: str
    blurb: str
    model: str = ""
    license: str = ""
    space: str = ""    # Hugging Face Space id, for kind == "space"


LOCAL_MODEL = os.environ.get("DEMO_LOCAL_MODEL", "timbrooks/instruct-pix2pix")

ENGINES = [
    Engine("space-klein", "space", "FLUX.2 klein 4B", "4스텝, 가장 빠름",
           "black-forest-labs/FLUX.2-klein-4B", "Apache-2.0", space="black-forest-labs/FLUX.2-klein-4B"),
    Engine("space-qwen", "space", "Qwen-Image-Edit", "한국어 프롬프트 가능",
           "Qwen/Qwen-Image-Edit", "Apache-2.0", space="Qwen/Qwen-Image-Edit"),
    Engine("space-kontext", "space", "FLUX.1 Kontext dev", "영어 프롬프트 권장",
           "black-forest-labs/FLUX.1-Kontext-dev", "비상업", space="black-forest-labs/FLUX.1-Kontext-Dev"),
    Engine("local", "local", "로컬 실행", "diffusers로 실행. GPU가 없으면 몇 분 걸림", LOCAL_MODEL),
    Engine("sim", "sim", "시뮬레이터", "모델 없이 규칙으로 눈, 전구, 오너먼트를 그림"),
    Engine("upload", "upload", "편집본 채점", ""),
]
BY_KEY = {e.key: e for e in ENGINES}

# Appended to the user's request: editing models repaint the whole frame unless told not to.
GUARD = ("Keep the object's exact shape, size, position and pixel-art style. "
         "Keep the flat background unchanged. Only add the decoration on the object itself.")


def build_prompt(user_prompt: str, guard: bool) -> str:
    p = " ".join(user_prompt.split())
    if guard:
        p = (p if p.endswith((".", "!", "?")) else p + ".") + " " + GUARD
    return p


def _has(*modules: str) -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in modules)


def space_ready() -> bool:
    return _has("gradio_client")


def local_ready() -> bool:
    return _has("torch", "diffusers")


def availability() -> dict:
    """What the page needs to enable or explain each engine."""
    out = {}
    for e in ENGINES:
        ok, why = True, ""
        if e.kind == "space" and not space_ready():
            ok, why = False, "pip install gradio_client 필요"
        elif e.kind == "local" and not local_ready():
            ok, why = False, "pip install -r requirements-demo-local.txt 필요"
        out[e.key] = {"ready": ok, "why": why}
    return out


def _to_rgb(pil_image) -> np.ndarray:
    return np.asarray(pil_image.convert("RGB"))


def _short(e: Exception, n: int = 200) -> str:
    s = " ".join(str(e).split())
    return s[:n] + ("…" if len(s) > n else "")


# ------------------------------------------------------------------- space

# The public demo Spaces of each model, called through their Gradio API.  Only the
# arguments that matter are passed, so a Space can change its other controls freely.
_SPACE_CALLS = {
    "black-forest-labs/FLUX.2-klein-4B": lambda image, prompt: dict(
        prompt=prompt, input_images=[{"image": image, "caption": None}],
        width=MODEL_SIDE, height=MODEL_SIDE, api_name="/infer"),
    "Qwen/Qwen-Image-Edit": lambda image, prompt: dict(
        image=image, prompt=prompt, rewrite_prompt=False, api_name="/infer"),
    "black-forest-labs/FLUX.1-Kontext-Dev": lambda image, prompt: dict(
        input_image=image, prompt=prompt, api_name="/infer"),
}


def run_space(engine: Engine, canvas: np.ndarray, prompt: str, token: str) -> np.ndarray:
    if not space_ready():
        raise EditError("gradio_client가 없습니다. pip install gradio_client", 400)
    import tempfile
    from concurrent.futures import TimeoutError as FutureTimeout

    from gradio_client import Client, handle_file

    from .pipeline import decode_image

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "asset.png")
        with open(src, "wb") as f:
            f.write(png_bytes(canvas))
        try:
            client = Client(engine.space, token=token or None, verbose=False, download_files=tmp)
            job = client.submit(**_SPACE_CALLS[engine.space](handle_file(src), prompt))
            res = job.result(timeout=300)
        except FutureTimeout as e:
            raise EditError("Space 응답이 5분을 넘겼습니다. 잠시 후 다시 시도하세요.", 504) from e
        except Exception as e:  # gradio_client raises its own AppError / httpx errors
            raise _space_error(e, bool(token)) from e
        first = res[0] if isinstance(res, (list, tuple)) else res
        path = first if isinstance(first, str) else (first or {}).get("path")
        if not path or not os.path.isfile(path):
            raise EditError("Space에서 이미지가 오지 않았습니다.")
        with open(path, "rb") as f:
            rgb, _ = decode_image(f.read())
    return rgb


def _space_error(e: Exception, has_token: bool) -> EditError:
    text = str(e)
    low = text.lower()
    if "zerogpu" in low or "quota" in low or "runs limit" in low:
        if has_token:
            return EditError("오늘 무료 GPU 한도를 다 썼습니다. 24시간 뒤에 초기화됩니다.", 429)
        return EditError("무료 GPU 한도를 다 썼습니다. 토큰을 넣거나 내일 다시 시도하세요.", 429)
    if "401" in text or "unauthorized" in low or "invalid" in low and "token" in low:
        return EditError("토큰이 유효하지 않습니다.", 401)
    if any(w in low for w in ("connect", "timed out", "name resolution", "network")):
        return EditError(f"Space에 연결할 수 없습니다. {_short(e)}")
    return EditError(f"Space 호출 실패. {_short(e)}")


# ------------------------------------------------------------------- local

_pipe = None
_pipe_model = None
_pipe_lock = threading.Lock()


def _load_local(model_id: str):
    global _pipe, _pipe_model
    if _pipe is not None and _pipe_model == model_id:
        return _pipe
    import torch
    from diffusers import DiffusionPipeline

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device, dtype = "mps", torch.float32
    else:
        device, dtype = "cpu", torch.float32
    # DiffusionPipeline reads model_index.json and picks the right pipeline class, so the
    # same code loads InstructPix2Pix, FLUX Kontext or Qwen-Image-Edit.
    extra = {}
    if os.environ.get("DEMO_LOCAL_VARIANT"):       # e.g. "fp16": smaller download
        extra["variant"] = os.environ["DEMO_LOCAL_VARIANT"]
    pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype, **extra)
    pipe.set_progress_bar_config(disable=True)
    if device == "cuda" and os.environ.get("DEMO_LOCAL_OFFLOAD", "1") == "1":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    _pipe, _pipe_model = pipe, model_id
    return pipe


def run_local(engine: Engine, canvas: np.ndarray, prompt: str) -> np.ndarray:
    if not local_ready():
        raise EditError("torch, diffusers가 없습니다. pip install -r requirements-demo-local.txt", 400)
    import inspect

    import cv2
    import torch
    from PIL import Image

    side = int(os.environ.get("DEMO_LOCAL_SIDE", "0")) or (MODEL_SIDE if torch.cuda.is_available() else 512)
    img = canvas if side == MODEL_SIDE else cv2.resize(canvas, (side, side), interpolation=cv2.INTER_AREA)
    with _pipe_lock:
        try:
            pipe = _load_local(engine.model)
            accepted = inspect.signature(pipe.__call__).parameters
            kwargs = {"image": Image.fromarray(img), "prompt": prompt}
            # each pipeline has its own sensible step count; only a CPU run needs it cut down
            steps = int(os.environ.get("DEMO_LOCAL_STEPS", "0")) or (0 if torch.cuda.is_available() else 12)
            if steps and "num_inference_steps" in accepted:
                kwargs["num_inference_steps"] = steps
            if "image_guidance_scale" in accepted:  # InstructPix2Pix: stay close to the input
                kwargs["image_guidance_scale"] = 1.6
            with torch.inference_mode():
                out = pipe(**kwargs).images[0]
        except EditError:
            raise
        except Exception as e:  # weights missing, out of memory, unsupported pipeline ...
            raise EditError(f"로컬 모델 실행 실패. {_short(e)}", 500) from e
    return _to_rgb(out)

