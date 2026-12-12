"""Validation A: score the gate and the SSIM baselines on synthetic edits with known truth.

    python scripts/run_synthetic_benchmark.py            # dev 240 + test 480 cases
    python scripts/run_synthetic_benchmark.py --quick    # small smoke run

The cases come from the frozen copy data/synthetic/synthetic_v1.npz when it exists
(structgate/frozen.py, docs/freeze-synthetic-mac.md).  Without it they are regenerated
from the seeds, which can differ slightly between OpenCV / numpy versions; the run then
says whether they match the frozen copy's hash.

Thresholds of the gate are fixed in GateParams (defined in art pixels). During
development they were checked on seeds 1 and 2 only; the reported test split uses
seed 3, which was never looked at before the final run.
SSIM thresholds ARE fitted on the dev split (best balanced accuracy) and then applied
to the test split, which favours the baselines.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from structgate.baselines import ssim_global, ssim_masked  # noqa: E402
from structgate.gate import analyze  # noqa: E402
from structgate import frozen  # noqa: E402
from structgate.synth import DEFECTS  # noqa: E402
from structgate.viz import panel  # noqa: E402

# which gate causes count as the right diagnosis for each injected defect
EXPECTED = {
    "shift": {"shift"},
    "scale": {"scale"},
    "overflow": {"overflow"},
    "replace_shape": {"replaced", "silhouette", "structure"},
    "replace_texture": {"replaced", "structure"},
    "structure_loss": {"structure", "silhouette", "replaced"},
}


def evaluate(cases, split):
    rows, results = [], []
    for c in cases:
        r = analyze(c.original, c.original_mask, c.edited)
        gt, est = c.deco_mask, r.masks["decoration"]
        inter = (gt & est).sum()
        row = dict(
            split=split, case_id=c.case_id, kind=c.kind, defect=c.defect, deco_level=c.deco_level,
            label_ok=c.label_ok, gt_deco_ratio=c.deco_ratio, true_dx=c.true_dx, true_dy=c.true_dy,
            true_scale=c.true_scale, ssim=ssim_global(c.original, c.edited),
            ssim_masked=ssim_masked(c.original, c.original_mask, c.edited),
            deco_iou=inter / max((gt | est).sum(), 1) if gt.any() else np.nan,
            deco_recall=inter / max(gt.sum(), 1) if gt.any() else np.nan,
        )
        row.update(r.row())
        row["diagnosis_ok"] = (row["primary_reason"] in EXPECTED[c.defect]) if c.defect != "none" else row["passed"]
        rows.append(row)
        results.append(r)
    return pd.DataFrame(rows), results


def best_threshold(scores_bad, labels_bad):
    """Threshold on a 'higher = worse' score maximising balanced accuracy."""
    best = (0, None)
    for t in np.unique(scores_bad):
        pred = scores_bad >= t
        tpr = pred[labels_bad].mean()
        tnr = (~pred[~labels_bad]).mean()
        if (tpr + tnr) / 2 > best[0]:
            best = ((tpr + tnr) / 2, t)
    return best[1]


def load_cases(mode: str):
    """The frozen copy, or freshly generated cases checked against the frozen copy's hash."""
    manifest = frozen.read_manifest()
    if mode == "frozen" or (mode == "auto" and frozen.npz_path().is_file()):
        splits = frozen.load(verify=True)
        info = {"source": "frozen", "file": frozen.npz_path().name,
                "made_with": manifest["made_with"], "created": manifest["created"]}
        print(f"data: frozen copy {frozen.npz_path().name} "
              f"({manifest['made_with'].get('platform', '?')}, {manifest['created']})")
    else:
        splits = frozen.generate()
        info = {"source": "generated", "made_with": frozen.environment()}
        if manifest is None:
            print("data: regenerated from seeds (no frozen copy to compare with)")
        else:
            same = all(frozen.content_hash(splits[n]) == manifest["splits"][n]["content_sha256"] for n in splits)
            info["matches_frozen"] = same
            print("data: regenerated from seeds, " + ("identical to the frozen copy" if same else
                  "WARNING: differs from the frozen copy, numbers are not comparable to the README"))
    info["content_sha256"] = {n: frozen.content_hash(c) for n, c in splits.items()}
    return splits, info


def bal_acc(pred_bad, is_bad):
    return 0.5 * (pred_bad[is_bad].mean() + (~pred_bad[~is_bad]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    ap.add_argument("--data", choices=["auto", "frozen", "generate"], default="auto",
                    help="auto: the frozen copy if it exists, otherwise regenerate")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_dev, n_test = (48, 96) if args.quick else (240, 480)

    t0 = time.time()
    splits, dataset = load_cases(args.data)
    # make_dataset draws case i after cases 0..i-1, so the first n cases are the n-case set
    dev_cases, test_cases = splits["dev"][:n_dev], splits["test"][:n_test]
    dev, _ = evaluate(dev_cases, "dev")
    test, test_res = evaluate(test_cases, "test")
    df = pd.concat([dev, test], ignore_index=True)
    df.to_csv(out / "cases.csv", index=False)
    print(f"evaluated {len(df)} cases in {time.time() - t0:.1f}s")

    # ---------------------------------------------------- binary pass / fail
    summary = {"n_dev": len(dev), "n_test": len(test), "dataset": dataset}
    is_bad_dev, is_bad = ~dev.label_ok.values, ~test.label_ok.values
    gate_pred = ~test.passed.values
    summary["gate"] = dict(
        balanced_acc=bal_acc(gate_pred, is_bad),
        auc=roc_auc_score(is_bad, test.gate_score),
        false_reject_rate=float(gate_pred[~is_bad].mean()),
        miss_rate=float((~gate_pred[is_bad]).mean()),
        dev_balanced_acc=bal_acc(~dev.passed.values, is_bad_dev),
    )
    for name in ("ssim", "ssim_masked"):
        bad_dev = 1 - dev[name].values
        t = best_threshold(bad_dev, is_bad_dev)
        pred = (1 - test[name].values) >= t
        summary[name] = dict(
            threshold=float(1 - t), balanced_acc=bal_acc(pred, is_bad),
            auc=roc_auc_score(is_bad, 1 - test[name]),
            false_reject_rate=float(pred[~is_bad].mean()), miss_rate=float((~pred[is_bad]).mean()),
        )
        test[f"{name}_pred_bad"] = pred
    test["gate_pred_bad"] = gate_pred

    # per-condition detection (test)
    cond = test.assign(cond=np.where(test.label_ok, "ok/" + test.deco_level, test.defect))
    by = cond.groupby("cond").agg(
        n=("case_id", "size"),
        gate_flagged=("gate_pred_bad", "mean"),
        ssim_flagged=("ssim_pred_bad", "mean"),
        ssim_masked_flagged=("ssim_masked_pred_bad", "mean"),
        gate_right_cause=("diagnosis_ok", "mean"),
        mean_ssim=("ssim", "mean"),
    )
    order = ["ok/none", "ok/light", "ok/medium", "ok/heavy", *DEFECTS]
    by = by.reindex([o for o in order if o in by.index])
    by.to_csv(out / "by_condition.csv")

    # cause confusion (defects only)
    bad = test[~test.label_ok]
    conf = pd.crosstab(bad.defect, bad.primary_reason).reindex(list(DEFECTS))
    conf.to_csv(out / "cause_confusion.csv")
    summary["cause_accuracy_on_defects"] = float(bad.diagnosis_ok.mean())
    det = bad[bad.gate_pred_bad]
    summary["cause_accuracy_given_detected"] = float(det.diagnosis_ok.mean()) if len(det) else None

    # measurement error where the truth is a pure similarity transform
    geo = test[test.defect.isin(["none", "shift", "scale"])]
    err_shift = np.hypot(geo.dx - geo.true_dx, geo.dy - geo.true_dy) / geo.px
    err_scale = (geo.scale - geo.true_scale).abs()
    summary["measurement"] = dict(
        shift_mae_artpx=float(err_shift.mean()), shift_p90_artpx=float(err_shift.quantile(0.9)),
        scale_mae=float(err_scale.mean()), scale_p90=float(err_scale.quantile(0.9)),
        method_counts=geo.method.value_counts().to_dict(),
    )
    ok = test[test.label_ok & (test.deco_level != "none")]
    summary["decoration_segmentation"] = dict(iou_mean=float(ok.deco_iou.mean()), recall_mean=float(ok.deco_recall.mean()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    # ---------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, score, col in [("gate (ours)", test.gate_score, "#1f6feb"),
                             ("masked SSIM", 1 - test.ssim_masked, "#d29922"),
                             ("SSIM", 1 - test.ssim, "#8b949e")]:
        fpr, tpr, _ = roc_curve(is_bad, score)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name}  AUC {roc_auc_score(is_bad, score):.3f}")
    ax.plot([0, 1], [0, 1], ":", color="#999")
    ax.set_xlabel("false reject rate (good edits rejected)")
    ax.set_ylabel("defect detection rate")
    ax.set_title("Synthetic test set (n=%d)" % len(test))
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_roc.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    pal = {"none": "#2da44e", "shift": "#cf222e", "scale": "#bc4c00", "overflow": "#8250df",
           "replace_shape": "#0969da", "replace_texture": "#1b7c83", "structure_loss": "#6e7781"}
    for d, g in test.groupby("defect"):
        lab_ = "good edit" if d == "none" else d
        axes[0].scatter(g.gt_deco_ratio, g.ssim, s=12, alpha=0.75, color=pal[d], label=lab_)
        axes[1].scatter(g.gt_deco_ratio, np.minimum(g.gate_score, 6), s=12, alpha=0.75, color=pal[d])
    axes[0].axhline(summary["ssim"]["threshold"], color="k", ls="--", lw=1)
    axes[0].set_ylabel("SSIM (higher = 'more similar')")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    axes[1].set_ylabel("gate score (>1 = fail, clipped at 6)")
    for a in axes:
        a.set_xlabel("decoration amount (true area / body area)")
    axes[0].legend(fontsize=7, frameon=False, ncol=2)
    axes[0].set_title("SSIM mixes 'decorated' with 'broken'")
    axes[1].set_title("Gate separates them by cause")
    fig.tight_layout()
    fig.savefig(out / "fig_decoration_vs_score.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    s = test[test.defect.isin(["none", "shift"])]
    axes[0].scatter(np.hypot(s.true_dx, s.true_dy) / s.px, s.shift_artpx, s=10, alpha=0.7)
    axes[0].plot([0, 4], [0, 4], "k:")
    axes[0].set_xlabel("true shift (art px)")
    axes[0].set_ylabel("estimated shift (art px)")
    sc = test[test.defect.isin(["none", "scale"])]
    axes[1].scatter(sc.true_scale, sc.scale, s=10, alpha=0.7)
    axes[1].plot([0.8, 1.25], [0.8, 1.25], "k:")
    axes[1].set_xlabel("true scale")
    axes[1].set_ylabel("estimated scale")
    fig.suptitle("Measurement error on known transforms (ORB + RANSAC)")
    fig.tight_layout()
    fig.savefig(out / "fig_measurement.png", dpi=180)
    plt.close(fig)

    # example panels: one per condition, plus the hypothesis pair for the slide
    ex_dir = out / "examples"
    ex_dir.mkdir(exist_ok=True)
    rows = []
    for cond_name in order:
        idx = cond.index[cond.cond == cond_name]
        if len(idx) == 0:
            continue
        i = idx[0]
        c, r = test_cases[i], test_res[i]
        p = panel(c.original, c.edited, r, title=f"{cond_name} | SSIM {test.ssim[i]:.2f}", scale=1)
        cv2.imwrite(str(ex_dir / f"{cond_name.replace('/', '_')}.png"), cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
        rows.append(p)
    w = max(r_.shape[1] for r_ in rows)
    rows = [np.pad(r_, ((0, 0), (0, w - r_.shape[1]), (0, 0))) for r_ in rows]
    grid = np.vstack([np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else np.hstack([rows[i], np.zeros_like(rows[i])])
                      for i in range(0, len(rows), 2)])
    cv2.imwrite(str(out / "fig_examples.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    print(json.dumps(summary, indent=2, default=float))
    print(by.round(3).to_string())
    print(conf.fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
