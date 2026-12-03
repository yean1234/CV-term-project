"""Run the gate on real (original, edited) pairs and, if labels exist, compare with SSIM.

    python scripts/run_pairs.py --pairs pairs.csv --out private/real

pairs.csv columns:
    original   path to the original asset (RGBA, or RGB on a flat background)
    edited     path to the generator's output (same canvas as the original)
    label      optional: blind human verdict, "ok"/"bad" (or 1 = ok, 0 = bad)
    name       optional

Relative paths are resolved against the CSV's folder.  With labels, the script
prints ROC AUC for SSIM, masked SSIM and the gate score, plus a bootstrap 95% CI
for the AUC difference (gate - masked SSIM): validation B of the proposal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from structgate.baselines import ssim_global, ssim_masked  # noqa: E402
from structgate.gate import analyze, background_color, lab_dist  # noqa: E402
from structgate.viz import panel  # noqa: E402


def load_rgb_and_mask(path: Path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        alpha = im[..., 3] > 0
        rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
        if alpha.all() or not alpha.any():
            alpha = None
        else:
            bg = np.full_like(rgb, 128)
            rgb = np.where(alpha[..., None], rgb, bg)
    else:
        rgb, alpha = cv2.cvtColor(im, cv2.COLOR_BGR2RGB), None
    if alpha is None:  # flat background: anything that differs from the border colour
        bg = np.full_like(rgb, background_color(rgb).astype(np.uint8))
        alpha = lab_dist(rgb, bg) > 3.0
    return rgb, alpha


def to_ok(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in ("ok", "good", "pass", "1", "true", "accept", "통과"):
        return 1.0
    if s in ("bad", "fail", "0", "false", "reject", "탈락"):
        return 0.0
    return np.nan


def auc_and_ci(y_bad, scores: dict, n_boot=2000, seed=0):
    from sklearn.metrics import roc_auc_score

    out = {k: float(roc_auc_score(y_bad, v)) for k, v in scores.items()}
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y_bad)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y_bad[i])) < 2:
            continue
        diffs.append(roc_auc_score(y_bad[i], scores["gate"][i]) - roc_auc_score(y_bad[i], scores["ssim_masked"][i]))
    out["gate_minus_masked_ssim_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", default=str(ROOT / "private" / "real"))
    ap.add_argument("--no-panels", action="store_true")
    args = ap.parse_args()
    csv = Path(args.pairs)
    base = csv.parent
    out = Path(args.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(csv)
    rows = []
    for i, pr in pairs.iterrows():
        o_path, e_path = base / pr["original"], base / pr["edited"]
        orig, omask = load_rgb_and_mask(o_path)
        edit, _ = load_rgb_and_mask(e_path)
        if edit.shape != orig.shape:
            edit = cv2.resize(edit, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
        r = analyze(orig, omask, edit)
        name = pr.get("name", Path(e_path).stem) if isinstance(pr.get("name", None), str) else Path(e_path).stem
        row = dict(name=name, original=str(pr["original"]), edited=str(pr["edited"]),
                   label_ok=to_ok(pr.get("label", np.nan)),
                   ssim=ssim_global(orig, edit), ssim_masked=ssim_masked(orig, omask, edit))
        row.update(r.row())
        rows.append(row)
        if not args.no_panels:
            p = panel(orig, edit, r, title=f"{name} | SSIM {row['ssim']:.2f}", scale=2 if orig.shape[0] <= 320 else 1)
            cv2.imwrite(str(out / "panels" / f"{i:03d}_{name}.png"), cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
        print(f"{name:28s} {'PASS' if r.passed else 'FAIL':4s} {r.primary_reason:10s} "
              f"shift={r.shift_artpx:.2f}px scale={r.scale:.3f} overflow={r.overflow_ratio:.1%} "
              f"edge={r.edge_recall:.2f} detail={r.detail_ratio:.2f} changed={r.body_changed:.0%} "
              f"[{r.method}, {r.orb_inliers} inliers, px={r.px}]  SSIM={row['ssim']:.3f} mSSIM={row['ssim_masked']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)

    lab = df.dropna(subset=["label_ok"])
    if len(lab) >= 4 and lab.label_ok.nunique() == 2:
        y_bad = (lab.label_ok.values == 0).astype(int)
        res = auc_and_ci(y_bad, {"gate": lab.gate_score.values, "ssim": 1 - lab.ssim.values,
                                 "ssim_masked": 1 - lab.ssim_masked.values})
        agree = float(((~lab.passed.values).astype(int) == y_bad).mean())
        res.update(n=len(lab), n_bad=int(y_bad.sum()), gate_verdict_agreement=agree)
        (out / "human_label_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    else:
        print("no usable human labels in the CSV: skipped validation B")


if __name__ == "__main__":
    main()
