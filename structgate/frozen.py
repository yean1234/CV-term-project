"""The synthetic benchmark (validation A), frozen to one file.

make_dataset() is seeded, but the same seed does not give the same pixels on every
machine: OpenCV's blur and nearest-neighbour warps and numpy's random streams are
not guaranteed to match across versions (regenerating on OpenCV 5.1 moved 13 of 720
cases and the masked-SSIM pass mark).  So the reported numbers come from one copy of
the data, frozen on one machine:

    data/synthetic/synthetic_v1.npz    the pixels; not in git (GitHub release asset)
    data/synthetic/synthetic_v1.json   content hash per split and the environment that made it

How the copy is made: docs/freeze-synthetic-mac.md
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .synth import Case, make_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "synthetic"
NAME = "synthetic_v1"
SPLITS = {"dev": (240, 1), "test": (480, 3)}   # split -> (cases, seed), as in the benchmark

_ARRAYS = ("original", "original_mask", "edited", "deco_mask")
_TEXT = ("case_id", "kind", "defect", "deco_level")


def npz_path(directory: Path = DATA_DIR) -> Path:
    return Path(directory) / f"{NAME}.npz"


def manifest_path(directory: Path = DATA_DIR) -> Path:
    return Path(directory) / f"{NAME}.json"


def generate(splits: dict = SPLITS) -> dict[str, list[Case]]:
    return {name: make_dataset(n, seed=seed) for name, (n, seed) in splits.items()}


def content_hash(cases: list[Case]) -> str:
    """SHA-256 over the pixels and the ground truth, independent of how they are stored."""
    h = hashlib.sha256()
    for c in cases:
        h.update(c.case_id.encode())
        for name in _ARRAYS:
            h.update(np.ascontiguousarray(getattr(c, name)).tobytes())
        h.update(np.float64([c.true_dx, c.true_dy, c.true_scale]).tobytes())
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    return {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
            "platform": platform.platform(), "machine": platform.machine(), "git_commit": commit}


def save(splits: dict[str, list[Case]], directory: Path = DATA_DIR) -> dict:
    """Write the .npz and its manifest; returns the manifest."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, cases in splits.items():
        for field in _ARRAYS:
            arrays[f"{name}_{field}"] = np.stack([getattr(c, field) for c in cases])
        for field in _TEXT:
            arrays[f"{name}_{field}"] = np.array([getattr(c, field) for c in cases])
        arrays[f"{name}_px"] = np.array([c.px for c in cases], np.int64)
        arrays[f"{name}_truth"] = np.array([[c.true_dx, c.true_dy, c.true_scale] for c in cases], np.float64)
        arrays[f"{name}_meta"] = np.array([json.dumps(c.meta, sort_keys=True) for c in cases])
    path = npz_path(directory)
    np.savez_compressed(path, **arrays)
    manifest = {
        "name": NAME,
        "file": path.name,
        "file_sha256": file_sha256(path),
        "splits": {name: {"n": len(cases), "seed": SPLITS.get(name, (None, None))[1],
                          "content_sha256": content_hash(cases)} for name, cases in splits.items()},
        "made_with": environment(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path(directory).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load(directory: Path = DATA_DIR, verify: bool = True) -> dict[str, list[Case]]:
    """Read the frozen copy.  With verify, a copy that does not match its manifest is an error."""
    with np.load(npz_path(directory), allow_pickle=False) as z:
        names = sorted({k.rsplit("_", 1)[0] for k in z.files if k.endswith("_px")})
        splits = {}
        for name in names:
            cols = {f: z[f"{name}_{f}"] for f in (*_ARRAYS, *_TEXT, "px", "truth", "meta")}
            splits[name] = [
                Case(case_id=str(cols["case_id"][i]), kind=str(cols["kind"][i]), defect=str(cols["defect"][i]),
                     deco_level=str(cols["deco_level"][i]), px=int(cols["px"][i]),
                     original=cols["original"][i], original_mask=cols["original_mask"][i],
                     edited=cols["edited"][i], deco_mask=cols["deco_mask"][i],
                     true_dx=float(cols["truth"][i, 0]), true_dy=float(cols["truth"][i, 1]),
                     true_scale=float(cols["truth"][i, 2]), meta=json.loads(str(cols["meta"][i])))
                for i in range(len(cols["case_id"]))
            ]
    if verify:
        want = read_manifest(directory)
        if want is None:
            raise FileNotFoundError(f"{manifest_path(directory)} is missing; cannot verify {npz_path(directory)}")
        for name, cases in splits.items():
            if content_hash(cases) != want["splits"][name]["content_sha256"]:
                raise ValueError(f"{npz_path(directory)}: split '{name}' does not match its manifest")
    return splits


def read_manifest(directory: Path = DATA_DIR) -> dict | None:
    p = manifest_path(directory)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
