"""Compare two runs of the synthetic benchmark (e.g. this machine vs the committed results).

    python scripts/compare_benchmark.py results/synthetic /tmp/bench_mac

Prints the headline numbers side by side and, per column of cases.csv, how many
cases differ by more than TOL (float noise below it is ignored).  Exit code 0 when
nothing differs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-6

HEADLINE = [
    ("gate", "balanced_acc", "검사기 균형 정확도"), ("gate", "auc", "검사기 AUC"),
    ("gate", "false_reject_rate", "검사기 정상 오탈락"), ("gate", "miss_rate", "검사기 결함 놓침"),
    ("ssim", "threshold", "SSIM 합격선"), ("ssim", "balanced_acc", "SSIM 균형 정확도"),
    ("ssim_masked", "threshold", "마스크 SSIM 합격선"), ("ssim_masked", "balanced_acc", "마스크 SSIM 균형 정확도"),
    (None, "cause_accuracy_given_detected", "원인 일치 (잡은 것 중)"),
]


def get(d, group, key):
    return d.get(key) if group is None else d.get(group, {}).get(key)


def close(x, y) -> bool:
    if x is None or y is None:
        return x is y
    return abs(x - y) <= TOL


def main(a: str, b: str) -> int:
    a, b = Path(a), Path(b)
    sa = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((b / "summary.json").read_text(encoding="utf-8"))
    same = True
    print(f"{'':28s}{a.name[:14]:>16s}{b.name[:14]:>16s}")
    for group, key, label in HEADLINE:
        va, vb = get(sa, group, key), get(sb, group, key)
        mark = "" if close(va, vb) else "  ← 다름"
        same &= close(va, vb)
        fmt = lambda v: "-" if v is None else f"{v:.5f}"
        print(f"{label:28s}{fmt(va):>16s}{fmt(vb):>16s}{mark}")

    ca, cb = pd.read_csv(a / "cases.csv"), pd.read_csv(b / "cases.csv")
    m = ca.merge(cb, on=["split", "case_id"], suffixes=("_a", "_b"))
    print(f"\ncases.csv: 사례 {len(ca)} / {len(cb)}, 공통 {len(m)}")
    for col in [c for c in ca.columns if c not in ("split", "case_id") and c in cb.columns]:
        x, y = m[f"{col}_a"], m[f"{col}_b"]
        if x.dtype.kind in "fi" and y.dtype.kind in "fi":
            diff = ~np.isclose(x.fillna(-9e9), y.fillna(-9e9), rtol=0, atol=TOL)
        else:   # missing values compare equal (pandas' string dtype keeps NaN through astype)
            diff = x.fillna("").astype(str).values != y.fillna("").astype(str).values
        if diff.any():
            same = False
            print(f"  {col:22s} {int(diff.sum()):4d}건 다름")
    print("\n결과: " + ("완전히 같음" if same and len(ca) == len(cb) == len(m) else "다름"))
    return 0 if same else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
