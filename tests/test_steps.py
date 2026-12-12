"""The step-by-step view must show what gate.analyze actually did."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from structgate.gate import analyze
from structgate.steps import draw, trace
from structgate.synth import make_dataset

CASES = make_dataset(20, seed=1)   # every decoration level and every defect type


def _same(a, b) -> bool:
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


@pytest.mark.parametrize("c", CASES, ids=[f"{c.defect}-{c.deco_level}" for c in CASES])
def test_trace_repeats_the_gate(c):
    plain = analyze(c.original, c.original_mask, c.edited)
    tr = trace(c.original, c.original_mask, c.edited)
    r, m, px = tr["result"], tr["result"].masks, tr["px"]

    # keeping the intermediates does not change the verdict or any number
    assert all(_same(v, plain.row()[k]) for k, v in r.row().items())

    # the ORB matches drawn are the ones the gate counted
    assert int(tr["orb"]["inliers"].sum()) == r.orb_inliers

    # threshold -> opening (redrawn here) -> closing (kept by the gate) -> decoration
    closed = cv2.morphologyEx(tr["morph"]["opened"].astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((px, px), np.uint8)) > 0
    assert np.array_equal(closed, m["changed"])
    assert np.array_equal(m["changed"] & m["edit_fg"], m["decoration"])

    # the chosen candidate has the smallest residual, or is identity within 1.0 of it
    res = tr["align"]["residual"]
    assert res[r.method] <= min(res.values()) + 1.0

    # the Laplacian maps give the gate's detail ratio
    lap = tr["laplacian"]
    if not math.isnan(r.detail_ratio):
        assert lap["L_e"] / lap["L_o"] == pytest.approx(r.detail_ratio, rel=1e-6)


def test_every_step_has_its_pictures():
    c = next(c for c in CASES if c.defect == "overflow")
    pics = draw(trace(c.original, c.original_mask, c.edited))
    for key in ("prep_orig", "prep_dist", "prep_fg", "orb", "align_before", "align_after", "diff_heat",
                "diff_raw", "morph_open", "morph_close", "morph_zone", "canny_orig", "canny_edit",
                "canny_score", "lap_orig", "lap_edit"):
        assert key in pics and pics[key].dtype == np.uint8 and pics[key].shape[2] == 3, key


def test_analyze_keeps_no_intermediates_unless_asked():
    c = CASES[0]
    assert "diff" not in analyze(c.original, c.original_mask, c.edited).masks
    assert "diff" in analyze(c.original, c.original_mask, c.edited, trace=True).masks
