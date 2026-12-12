"""The frozen benchmark file must hold exactly what the generator drew."""
from __future__ import annotations

import json

import numpy as np
import pytest

from structgate import frozen
from structgate.synth import make_dataset


def test_save_load_round_trip(tmp_path):
    splits = {"dev": make_dataset(6, seed=1), "test": make_dataset(4, seed=3)}
    manifest = frozen.save(splits, tmp_path)
    back = frozen.load(tmp_path, verify=True)
    assert set(back) == {"dev", "test"}
    for name, cases in splits.items():
        assert manifest["splits"][name]["content_sha256"] == frozen.content_hash(back[name])
        for a, b in zip(cases, back[name]):
            assert (a.case_id, a.kind, a.defect, a.deco_level, a.px, a.meta) == \
                   (b.case_id, b.kind, b.defect, b.deco_level, b.px, b.meta)
            assert (a.true_dx, a.true_dy, a.true_scale) == (b.true_dx, b.true_dy, b.true_scale)
            for f in ("original", "original_mask", "edited", "deco_mask"):
                x, y = getattr(a, f), getattr(b, f)
                assert x.dtype == y.dtype and np.array_equal(x, y)


def test_a_copy_that_does_not_match_its_manifest_is_refused(tmp_path):
    frozen.save({"dev": make_dataset(4, seed=1)}, tmp_path)
    m = frozen.read_manifest(tmp_path)
    m["splits"]["dev"]["content_sha256"] = "0" * 64
    frozen.manifest_path(tmp_path).write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError):
        frozen.load(tmp_path, verify=True)


def test_first_n_cases_are_the_n_case_set():
    """The benchmark's --quick run slices the frozen splits instead of regenerating."""
    short, long = make_dataset(6, seed=3), make_dataset(10, seed=3)
    assert frozen.content_hash(short) == frozen.content_hash(long[:6])
