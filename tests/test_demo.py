"""Smoke tests for the web demo (no network, no model)."""
from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo import editors, pipeline, simulator
from demo.server import app

client = TestClient(app)


def _sample(kind="house") -> bytes:
    r = client.get(f"/api/sample/{kind}")
    assert r.status_code == 200
    return r.content


def _decode(url: str) -> np.ndarray:
    data = base64.b64decode(url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


@pytest.mark.parametrize("shape", [(256, 256), (96, 64), (40, 100), (1024, 1024), (300, 300), (1400, 900)])
def test_framing_round_trip(shape):
    """Sending an asset to a model and back must not move or blur it by itself."""
    rng = np.random.default_rng(0)
    img = np.full((*shape, 3), 128, np.uint8)
    h, w = shape
    img[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = rng.integers(0, 255, (h // 2, w // 2, 3), dtype=np.uint8)
    canvas, fr = pipeline.to_model_canvas(img)
    assert canvas.shape == (pipeline.MODEL_SIDE, pipeline.MODEL_SIDE, 3)
    back, reshaped = pipeline.from_model_canvas(canvas, fr)
    assert back.shape == img.shape and not reshaped
    if max(shape) <= pipeline.MODEL_SIDE:
        assert np.array_equal(back, img)          # integer enlargement is lossless
    else:
        assert np.abs(back.astype(int) - img).mean() < 40


def test_model_output_of_another_size_is_mapped_back():
    rgb, alpha = pipeline.decode_image(_sample())
    canvas, fr = pipeline.to_model_canvas(rgb)
    bigger = cv2.resize(canvas, (1328, 1328), interpolation=cv2.INTER_NEAREST)
    back, reshaped = pipeline.from_model_canvas(bigger, fr)
    assert back.shape == rgb.shape and not reshaped
    r = pipeline.score(rgb, pipeline.body_mask(rgb, alpha), back)
    assert r["gate"]["passed"] and r["ssim"]["value"] > 0.95


def test_config_lists_engines():
    cfg = client.get("/api/config").json()
    keys = [e["key"] for e in cfg["engines"]]
    assert {"space-klein", "space-qwen", "space-kontext", "qwen-edit", "flux2-klein", "flux-kontext",
            "local", "sim", "upload"} <= set(keys)
    assert all(e.space in editors._SPACE_CALLS for e in editors.ENGINES if e.kind == "space")
    assert 0 < cfg["thresholds"]["ssim"] < 1


@pytest.mark.parametrize("defect,expected", [("none", None), ("shift", "shift"), ("scale", "scale"),
                                             ("overflow", "overflow")])
def test_simulator_edit_is_scored(defect, expected):
    r = client.post("/api/edit", files={"image": ("o.png", _sample(), "image/png")},
                    data={"prompt": "눈이 조금 쌓이게 해 줘", "engine": "sim", "defect": defect, "seed": "1"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert _decode(d["edited"]).shape[:2] == (256, 256)
    assert set(d["gate"]["layers"]) == {"decoration", "overflow", "edges_lost", "silhouette", "allowed"}
    assert len(d["gate"]["causes"]) == 6
    if expected is None:
        assert d["gate"]["passed"]
    else:
        assert not d["gate"]["passed"] and d["gate"]["primary"] == expected


def test_uploaded_edit_is_scored_without_a_prompt():
    orig = _sample("tree")
    r = client.post("/api/edit", data={"engine": "upload"},
                    files={"image": ("o.png", orig, "image/png"), "edited": ("e.png", orig, "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["gate"]["passed"] and d["ssim"]["passed"] and d["compare"]["kind"] == "agree-pass"


def test_uploaded_edit_of_another_size_and_with_transparency():
    """A pair made elsewhere: the edit is 2x larger and has a transparent background."""
    orig = _sample("house")                                   # RGBA, 256x256
    rgba = cv2.imdecode(np.frombuffer(orig, np.uint8), cv2.IMREAD_UNCHANGED)
    big = cv2.resize(rgba, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(big[..., 3])
    big[ys.min():ys.min() + 8, xs.min():xs.max()] = (255, 255, 255, 255)   # a strip of "snow" on the roof
    ok, buf = cv2.imencode(".png", big)
    r = client.post("/api/edit", data={"engine": "upload"},
                    files={"image": ("o.png", orig, "image/png"), "edited": ("e.png", buf.tobytes(), "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert _decode(d["edited"]).shape[:2] == (256, 256)
    assert d["gate"]["causes"][0]["measured"].startswith("0.00") and not d["warnings"]


def test_same_image_twice_is_flagged():
    orig = _sample("rock")
    r = client.post("/api/edit", data={"engine": "upload"},
                    files={"image": ("o.png", orig, "image/png"), "edited": ("e.png", orig, "image/png")})
    assert any("같은 이미지" in w for w in r.json()["warnings"])


def test_hosted_model_path(monkeypatch):
    """The hosted path, with the provider call replaced: prompt guard, framing, scoring."""
    seen = {}

    def fake(engine, canvas, prompt, token):
        seen.update(model=engine.model, prompt=prompt, token=token, shape=canvas.shape)
        out = canvas.copy()
        out[:40] = 255  # "snow" along the top of the frame, far from the body
        return out

    monkeypatch.setattr(editors, "run_hosted", fake)
    r = client.post("/api/edit", files={"image": ("o.png", _sample(), "image/png")},
                    data={"prompt": "눈을 얹어 줘", "engine": "qwen-edit"}, headers={"X-HF-Token": "hf_test"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert seen["model"] == "Qwen/Qwen-Image-Edit-2511" and seen["token"] == "hf_test"
    assert seen["shape"] == (1024, 1024, 3)
    assert seen["prompt"].startswith("눈을 얹어 줘.") and editors.GUARD in seen["prompt"]
    assert d["engine"]["prompt_sent"] == seen["prompt"]
    assert "overflow" in [x["key"] for x in d["gate"]["reasons"]]


def test_free_space_path_needs_no_token(monkeypatch):
    seen = {}

    def fake(engine, canvas, prompt, token):
        seen.update(space=engine.space, token=token, shape=canvas.shape)
        return canvas

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(editors, "run_space", fake)
    r = client.post("/api/edit", files={"image": ("o.png", _sample(), "image/png")},
                    data={"prompt": "눈을 얹어 줘", "engine": "space-klein"})
    assert r.status_code == 200, r.text
    assert seen == {"space": "black-forest-labs/FLUX.2-klein-4B", "token": "", "shape": (1024, 1024, 3)}
    assert r.json()["gate"]["passed"] and r.json()["engine"]["space"] == seen["space"]


def test_space_quota_error_says_what_to_do():
    e = editors._space_error(RuntimeError("You have exceeded your ZeroGPU runs limit. Authenticate with ..."), False)
    assert e.status == 429 and "토큰" in str(e)


def test_errors_are_readable(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    img = ("o.png", _sample(), "image/png")
    r = client.post("/api/edit", files={"image": img}, data={"prompt": "눈", "engine": "qwen-edit"})
    assert r.status_code == 401 and "토큰" in r.json()["detail"]
    r = client.post("/api/edit", files={"image": img}, data={"prompt": "", "engine": "sim"})
    assert r.status_code == 400
    r = client.post("/api/edit", files={"image": ("o.png", b"not an image", "image/png")},
                    data={"prompt": "눈", "engine": "sim"})
    assert r.status_code == 400 and "읽을 수 없습니다" in r.json()["detail"]


def test_simulator_reads_the_request():
    assert simulator.read_request("전구줄만 살짝 둘러 줘") == (["lights"], "light")
    assert simulator.read_request("make it festive")[0] == ["snow", "lights", "ornaments"]
