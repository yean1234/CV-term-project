"""Editing back ends: open instruction-editing models, behind one call.

    hosted   Hugging Face Inference Providers (needs an HF token, no GPU)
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
    kind: str          # "hosted" | "local" | "sim" | "upload"
    name: str
    blurb: str
    model: str = ""
    license: str = ""


LOCAL_MODEL = os.environ.get("DEMO_LOCAL_MODEL", "timbrooks/instruct-pix2pix")

ENGINES = [
    Engine("qwen-edit", "hosted", "Qwen-Image-Edit 2511",
           "한국어 요청도 잘 따르는 편집 모델", "Qwen/Qwen-Image-Edit-2511", "Apache-2.0"),
    Engine("flux2-klein", "hosted", "FLUX.2 klein 4B",
           "가볍고 빠른 FLUX 계열 편집 모델", "black-forest-labs/FLUX.2-klein-4B", "Apache-2.0"),
    Engine("flux-kontext", "hosted", "FLUX.1 Kontext dev",
           "캡스톤에서 쓴 FLUX 계열. 영어 요청에 더 잘 반응합니다",
           "black-forest-labs/FLUX.1-Kontext-dev", "비상업 라이선스"),
    Engine("local", "local", "내 컴퓨터에서 실행",
           "diffusers로 이 컴퓨터에서 돌립니다. GPU가 없으면 몇 분 걸립니다", LOCAL_MODEL, ""),
    Engine("sim", "sim", "규칙 기반 시뮬레이터",
           "모델이 아닙니다. 눈, 전구, 오너먼트를 규칙으로 그리고 결함을 일부러 넣어 볼 수 있습니다"),
    Engine("upload", "upload", "편집본 직접 올리기",
           "다른 도구로 만든 결과를 올려 채점만 합니다"),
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


def local_ready() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers"))


def availability(env_token: bool) -> dict:
    """What the page needs to enable or explain each engine."""
    out = {}
    for e in ENGINES:
        if e.kind == "hosted":
            out[e.key] = {"ready": True, "needs_token": not env_token}
        elif e.kind == "local":
            ok = local_ready()
            out[e.key] = {"ready": ok, "needs_token": False,
                          "why": "" if ok else "torch와 diffusers를 설치하면 쓸 수 있습니다 "
                                               "(pip install -r requirements-demo-local.txt)"}
        else:
            out[e.key] = {"ready": True, "needs_token": False}
    return out


# ------------------------------------------------------------------ hosted

def _to_rgb(pil_image) -> np.ndarray:
    return np.asarray(pil_image.convert("RGB"))


def run_hosted(engine: Engine, canvas: np.ndarray, prompt: str, token: str) -> np.ndarray:
    if not token:
        raise EditError("이 모델은 Hugging Face 토큰이 필요합니다. 설정에 토큰을 넣거나 "
                        "HF_TOKEN 환경 변수를 지정해 주세요.", 401)
    from huggingface_hub import InferenceClient
    from huggingface_hub.errors import BadRequestError, HfHubHTTPError, InferenceTimeoutError

    provider = os.environ.get("DEMO_HF_PROVIDER", "auto")
    client = InferenceClient(provider=provider, api_key=token, timeout=300)
    data = png_bytes(canvas)
    size = {"width": MODEL_SIDE, "height": MODEL_SIDE}
    try:
        try:
            out = client.image_to_image(data, prompt=prompt, model=engine.model, target_size=size)
        except BadRequestError:
            # some providers reject an explicit output size; the framing code resizes anyway
            out = client.image_to_image(data, prompt=prompt, model=engine.model)
    except InferenceTimeoutError as e:
        raise EditError("모델이 제때 응답하지 않았습니다. 잠시 뒤 다시 시도해 주세요.", 504) from e
    except HfHubHTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in (401, 403):
            raise EditError("Hugging Face 토큰이 거부됐습니다. 'Inference Providers' 호출 권한이 있는 "
                            "토큰인지 확인해 주세요.", 401) from e
        if code == 402:
            raise EditError("Hugging Face 추론 크레딧이 모두 소진됐습니다. 다른 모델을 고르거나 "
                            "크레딧을 충전해 주세요.", 402) from e
        if code == 429:
            raise EditError("요청이 너무 잦습니다. 잠시 뒤 다시 시도해 주세요.", 429) from e
        raise EditError(f"모델 호출에 실패했습니다 (HTTP {code or '?'}). {_short(e)}") from e
    except (ValueError, StopIteration) as e:  # no provider serves the model for this account
        raise EditError(f"이 모델을 제공하는 추론 제공자를 찾지 못했습니다. {_short(e)}") from e
    except OSError as e:
        raise EditError(f"Hugging Face에 연결하지 못했습니다. 네트워크를 확인해 주세요. {_short(e)}") from e
    return _to_rgb(out)


def _short(e: Exception, n: int = 200) -> str:
    s = " ".join(str(e).split())
    return s[:n] + ("…" if len(s) > n else "")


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
        raise EditError("torch와 diffusers가 설치돼 있지 않습니다. "
                        "pip install -r requirements-demo-local.txt 를 먼저 실행해 주세요.", 400)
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
            raise EditError(f"로컬 모델 실행에 실패했습니다 ({engine.model}). {_short(e)}", 500) from e
    return _to_rgb(out)

