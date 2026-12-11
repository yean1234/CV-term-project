# Validation B — 104 real FLUX edits vs one human blind label

- **Data**: 13 game assets × 2 prompt types × 4 edits = 104 pairs (original vs FLUX-decorated, aligned & padded).
  Each pair was labelled blind by one person (body ok/changed, margin ok/edge/exceed).
  `bad` = body changed **or** margin edge/exceed → **58 bad / 46 ok**.
- Asset names are anonymised (A01–A13); images are not published (team assets).
- `per_image.csv` = checker + SSIM outputs per pair. `python scripts/eval_human.py` reproduces `summary.json` and all figures.
- CIs: asset-level bootstrap (2000×) because images of one asset are correlated.

## Results

| | ROC-AUC [95% CI] | PR-AUC |
|---|---|---|
| checker score | **0.82** [0.69, 0.94] | 0.85 |
| SSIM | 0.80 [0.71, 0.89] | 0.85 |
| masked SSIM | 0.70 [0.61, 0.77] | 0.77 |

checker − SSIM = +0.03 [−0.09, +0.12] (not significant); checker − masked SSIM = +0.13 [+0.02, +0.22].

| verdict | acc | F1 | MCC | Cohen κ [95% CI] |
|---|---|---|---|---|
| checker (full, synthetic thresholds) | 0.61 | 0.72 | 0.19 | 0.14 [−0.04, 0.37] |
| checker without `replaced` (**post-hoc**, no retuning) | 0.79 | 0.81 | 0.57 | 0.57 [0.40, 0.73] |
| SSIM, leave-one-asset-out threshold | 0.73 | — | 0.47 | 0.47 [0.35, 0.57] |
| masked SSIM, leave-one-asset-out threshold | 0.64 | — | 0.26 | 0.26 [0.06, 0.47] |
| overflow check vs human "margin exceeded" | 0.86 | — | — | **0.71** [0.56, 0.84], AUC 0.94 |

Full numbers incl. precision/recall/specificity and McNemar p-values: `summary.json`.

## What works / what doesn't

- **Works**: overflow (decoration crossing the safe margin) agrees with the human well (κ 0.71); the continuous score ranks images at least as well as SSIM and much better than masked SSIM.
- **Fails**: the full pass/fail verdict (κ 0.14). Cause: the `replaced` rule (body_changed > 0.60) was tuned on synthetic edits,
  but FLUX repaints texture even when humans say ok (ok median body_changed 0.80) → 36 of 46 ok images rejected as `replaced`
  (`fig_body_changed.png`). Dropping that rule gives κ 0.57, but this is post-hoc and needs a fresh label set to confirm.
- **Prompt dependence**: neither the checker nor SSIM reads the prompt, but the prompt changes what kind of error appears.
  Normal prompts (snow, lights): checker AUC 0.79 vs SSIM 0.62. Stress prompts (protrude, reframe): 0.65 vs 0.70 — large
  reframing/zoom breaks alignment, so failure reasons become unreliable (`fig_auc_by_prompt.png`).
- **Single rater**: κ is against one person; inter-rater reliability (e.g. Krippendorff α) would need ≥2 more raters.

![ROC](fig_roc.png) ![kappa](fig_kappa.png)
![by prompt](fig_auc_by_prompt.png) ![body_changed](fig_body_changed.png)
![confusion](fig_confusion.png)
