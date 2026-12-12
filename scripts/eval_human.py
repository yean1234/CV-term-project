"""Validation B: 104 real FLUX edits with one human blind label each.

Input : results/human/per_image.csv  (checker + SSIM outputs, asset names anonymised)
Output: results/human/summary.json and fig_*.png

Label rule: bad = human_body != ok  or  human_margin in {exceed, edge}.
CIs are asset-level bootstrap (13 assets, 2000 resamples) because the 8 images of one
asset are not independent.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score,
                             cohen_kappa_score, matthews_corrcoef, confusion_matrix)
from statsmodels.stats.contingency_tables import mcnemar

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/human")
df = pd.read_csv(OUT / "per_image.csv")
df["asset"] = df.name.str.split("__").str[0].str.split("_", n=1).str[1]
y = (df.human_label == "bad").astype(int).values
assets = df.asset.unique()
rng = np.random.default_rng(0)

def boot(fn, B=2000):
    vals = []
    for _ in range(B):
        idx = np.concatenate([np.where(df.asset.values == a)[0] for a in rng.choice(assets, len(assets))])
        try:
            v = fn(idx)
            if not np.isnan(v): vals.append(v)
        except ValueError:
            pass
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]

def binm(yt, yp):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return dict(TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn), acc=round((tp + tn) / len(yt), 3),
                precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3),
                specificity=round(tn / max(tn + fp, 1), 3), f1=round(2 * tp / max(2 * tp + fp + fn, 1), 3),
                mcc=round(matthews_corrcoef(yt, yp), 3), kappa=round(cohen_kappa_score(yt, yp), 3))

# ---- continuous scores (higher = more likely bad)
scores = {"checker score": df.gate_score.values, "SSIM": 1 - df.ssim.values,
          "masked SSIM": 1 - df.ssim_masked.values}
out = {"n": len(df), "n_bad": int(y.sum()), "n_assets": len(assets), "scores": {}}
for k, s in scores.items():
    out["scores"][k] = dict(roc_auc=round(roc_auc_score(y, s), 3),
                            roc_auc_ci=boot(lambda i: roc_auc_score(y[i], s[i])),
                            pr_auc=round(average_precision_score(y, s), 3))
for other in ["SSIM", "masked SSIM"]:
    d = lambda i: roc_auc_score(y[i], scores["checker score"][i]) - roc_auc_score(y[i], scores[other][i])
    out["scores"][f"auc_diff_checker_minus_{other}"] = dict(diff=round(d(np.arange(len(y))), 3), ci=boot(d))

# ---- verdicts
scale_err = (df.scale - 1).abs()
f_over = df.overflow_ratio > 0.03
f_pos = (df.shift_artpx > 0.5) | (scale_err > 0.04)
f_struct = ((df.edge_recall < 0.55) & df.edge_recall.notna()) | (df.detail_ratio < 0.45)
verdicts = {"checker (full)": (~df.gate_passed).astype(int).values,
            "checker w/o 'replaced' (post-hoc)": (f_over | f_pos | f_struct | (df.primary_reason == "silhouette")).astype(int).values}

def loao(s):  # SSIM threshold picked on the other 12 assets (max accuracy), applied to the held-out asset
    pred = np.zeros(len(y), int)
    for a in assets:
        tr, te = df.asset.values != a, df.asset.values == a
        cand = np.unique(s[tr]); accs = [((s[tr] >= t) == y[tr]).mean() for t in cand]
        pred[te] = (s[te] >= cand[int(np.argmax(accs))]).astype(int)
    return pred
verdicts["SSIM (LOAO threshold)"] = loao(scores["SSIM"])
verdicts["masked SSIM (LOAO threshold)"] = loao(scores["masked SSIM"])
out["verdicts"] = {}
for k, v in verdicts.items():
    m = binm(y, v); m["kappa_ci"] = boot(lambda i: cohen_kappa_score(y[i], v[i]))
    m["mcc_ci"] = boot(lambda i: matthews_corrcoef(y[i], v[i]))
    for pt in ["normal", "stress"]:
        s = (df.prompt_type == pt).values; m[pt] = binm(y[s], v[s])
    out["verdicts"][k] = m
full = verdicts["checker (full)"]
for k in ["SSIM (LOAO threshold)", "masked SSIM (LOAO threshold)"]:
    a, b = full == y, verdicts[k] == y
    t = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    out["verdicts"][k]["mcnemar_p_vs_full_checker"] = round(float(mcnemar(t, exact=True).pvalue), 3)

# ---- per-cause: overflow check vs human "margin exceeded"
ym = (df.human_margin == "exceed").astype(int).values
vo = f_over.astype(int).values
m = binm(ym, vo); m["kappa_ci"] = boot(lambda i: cohen_kappa_score(ym[i], vo[i]))
m["roc_auc"] = round(roc_auc_score(ym, df.overflow_ratio), 3)
out["overflow_vs_human_margin"] = m

# ---- why the full verdict fails: body_changed on real FLUX repaint
out["body_changed"] = dict(threshold=0.60, ok_median=round(float(df.body_changed[y == 0].median()), 3),
                           bad_median=round(float(df.body_changed[y == 1].median()), 3),
                           ok_failed_as_replaced=int(((df.primary_reason == "replaced") & (y == 0)).sum()),
                           n_ok=int((y == 0).sum()))
# ---- by prompt type
out["by_prompt"] = {}
for pt in ["normal", "stress"]:
    s = (df.prompt_type == pt).values
    out["by_prompt"][pt] = dict(n=int(s.sum()), n_bad=int(y[s].sum()),
                                roc_auc={k: round(roc_auc_score(y[s], v[s]), 3) for k, v in scores.items()})
(OUT / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

# ================= figures
C = {"checker score": "#3346D3", "SSIM": "#8A8F9E", "masked SSIM": "#C2410C"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(5, 5))
for k, s in scores.items():
    f, t, _ = roc_curve(y, s); r = out["scores"][k]
    ax.plot(f, t, color=C[k], lw=2, label=f"{k}  AUC {r['roc_auc']:.2f} [{r['roc_auc_ci'][0]:.2f}, {r['roc_auc_ci'][1]:.2f}]")
ax.plot([0, 1], [0, 1], ":", color="#bbb")
ax.set(xlabel="False positive rate", ylabel="True positive rate",
       title=f"ROC vs human labels (n={len(y)}, bad={y.sum()})")
ax.legend(loc="lower right", fontsize=9, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_roc.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
groups = ["normal", "stress"]; w = 0.26
for j, k in enumerate(scores):
    vals = [out["by_prompt"][g]["roc_auc"][k] for g in groups]
    b = ax.bar(np.arange(2) + (j - 1) * w, vals, w, color=C[k], label=k)
    ax.bar_label(b, fmt="%.2f", fontsize=9)
ax.axhline(0.5, ls=":", color="#bbb")
ax.set_xticks(range(2), [f"normal prompts\n(snow, lights; bad {out['by_prompt']['normal']['n_bad']}/52)",
                         f"stress prompts\n(protrude, reframe; bad {out['by_prompt']['stress']['n_bad']}/52)"])
ax.set(ylim=(0, 1), ylabel="ROC-AUC", title="Same metric, different prompt types")
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
fig.tight_layout(); fig.savefig(OUT / "fig_auc_by_prompt.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.8))
rows = [("checker (full)", "#3346D3"), ("checker w/o 'replaced' (post-hoc)", "#7C8CF0"),
        ("SSIM (LOAO threshold)", "#8A8F9E"), ("masked SSIM (LOAO threshold)", "#C2410C")]
labels = [r[0] for r in rows] + ["overflow check vs human 'margin exceeded'"]
ks = [out["verdicts"][r[0]]["kappa"] for r in rows] + [out["overflow_vs_human_margin"]["kappa"]]
cis = [out["verdicts"][r[0]]["kappa_ci"] for r in rows] + [out["overflow_vs_human_margin"]["kappa_ci"]]
cols = [r[1] for r in rows] + ["#1F8A5B"]
yy = np.arange(len(ks))[::-1]
ax.barh(yy, ks, color=cols, height=0.6)
ax.errorbar(ks, yy, xerr=[[k - c[0] for k, c in zip(ks, cis)], [c[1] - k for k, c in zip(ks, cis)]],
            fmt="none", ecolor="#333", capsize=3)
for k, yv in zip(ks, yy): ax.text(max(k, 0) + 0.02, yv + 0.22, f"{k:.2f}", fontsize=9)
ax.set_yticks(yy, labels, fontsize=9); ax.axvline(0, color="#999", lw=0.8)
ax.set(xlim=(-0.1, 1), xlabel="Cohen's kappa with human label (95% asset-bootstrap CI)")
fig.tight_layout(); fig.savefig(OUT / "fig_kappa.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
bins = np.linspace(0, 1, 21)
ax.hist(df.body_changed[y == 0], bins, alpha=.75, color="#1F8A5B", label=f"human ok (n={(y==0).sum()})")
ax.hist(df.body_changed[y == 1], bins, histtype="step", lw=2.2, color="#C2410C", label=f"human bad (n={y.sum()})")
ax.axvline(0.60, color="#16213E", ls="--"); ax.text(0.61, ax.get_ylim()[1] * .9, "'replaced' threshold 0.60\n(tuned on synthetic)", fontsize=9)
ax.set(xlabel="body_changed (share of body pixels whose colour changed)", ylabel="images",
       title="FLUX repaints texture even when humans say ok")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_body_changed.png", dpi=160); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, k in zip(axs, ["checker (full)", "checker w/o 'replaced' (post-hoc)", "SSIM (LOAO threshold)"]):
    m = out["verdicts"][k]; M = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    ax.imshow(M, cmap="Blues", vmin=0, vmax=60)
    for i in range(2):
        for j in range(2): ax.text(j, i, M[i, j], ha="center", va="center", fontsize=13, color="white" if M[i, j] > 35 else "#16213E")
    ax.set_xticks([0, 1], ["pass", "fail"]); ax.set_yticks([0, 1], ["ok", "bad"])
    ax.set(xlabel="predicted", ylabel="human", title=f"{k}\nacc {m['acc']:.2f}  κ {m['kappa']:.2f}")
    ax.title.set_fontsize(9)
fig.tight_layout(); fig.savefig(OUT / "fig_confusion.png", dpi=160); plt.close(fig)
print(json.dumps({k: (v["kappa"], v["acc"]) for k, v in out["verdicts"].items()}))
