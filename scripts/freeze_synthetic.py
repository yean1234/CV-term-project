"""Freeze the synthetic benchmark (validation A) to a file.

    python scripts/freeze_synthetic.py --check    # is this machine's data the data behind the README?
    python scripts/freeze_synthetic.py            # write data/synthetic/synthetic_v1.{npz,json}

The check regenerates dev (240, seed 1) and test (480, seed 3) and compares their
ground truth (kind, defect, decoration area, true shift and scale) with the committed
results/synthetic/cases.csv.  Ground truth comes from the generator alone, so a
mismatch means this machine draws different pixels from the ones the reported
numbers were measured on.  See docs/freeze-synthetic-mac.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from structgate import frozen  # noqa: E402

COMMITTED = ROOT / "results" / "synthetic" / "cases.csv"
TRUTH = ["gt_deco_ratio", "true_dx", "true_dy", "true_scale"]


def truth_table(splits) -> pd.DataFrame:
    rows = []
    for split, cases in splits.items():
        for c in cases:
            rows.append(dict(split=split, case_id=c.case_id, kind=c.kind, defect=c.defect,
                             deco_level=c.deco_level, gt_deco_ratio=c.deco_ratio, true_dx=c.true_dx,
                             true_dy=c.true_dy, true_scale=c.true_scale))
    return pd.DataFrame(rows)


def compare_with_committed(splits) -> bool:
    if not COMMITTED.is_file():
        print(f"  {COMMITTED.relative_to(ROOT)} 없음: 비교 생략")
        return False
    ref = pd.read_csv(COMMITTED)
    new = truth_table(splits)
    m = new.merge(ref, on=["split", "case_id"], how="outer", suffixes=("", "_ref"), indicator=True)
    missing = int((m["_merge"] != "both").sum())
    m = m[m["_merge"] == "both"]
    same = np.ones(len(m), bool)
    for col in ("kind", "defect", "deco_level"):
        same &= (m[col].astype(str) == m[f"{col}_ref"].astype(str)).values
    for col in TRUTH:
        same &= np.isclose(m[col].values, m[f"{col}_ref"].values, rtol=0, atol=1e-9)
    n_same, n = int(same.sum()), len(new)
    print(f"  정답(장식 면적, 이동, 배율)이 커밋된 결과와 같은 사례: {n_same}/{n}")
    if missing:
        print(f"  한쪽에만 있는 사례: {missing}")
    if n_same < n:
        diff = m.loc[~same, ["split", "case_id", "defect", "gt_deco_ratio", "gt_deco_ratio_ref"]].head(8)
        print("  다른 사례 예시:\n" + diff.to_string(index=False))
    return n_same == n and not missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="비교만 하고 파일은 쓰지 않음")
    ap.add_argument("--out", default=str(frozen.DATA_DIR))
    ap.add_argument("--force", action="store_true", help="이미 있는 고정 파일을 덮어씀")
    args = ap.parse_args()

    env = frozen.environment()
    print("환경: " + ", ".join(f"{k} {v}" for k, v in env.items() if v))
    print("합성 데이터 생성 중 (dev 240, test 480)…")
    splits = frozen.generate()
    for name, cases in splits.items():
        print(f"  {name}: {len(cases)}건, content sha256 {frozen.content_hash(cases)[:16]}…")

    print("커밋된 결과와 비교:")
    matches = compare_with_committed(splits)
    print("  → 이 기기의 데이터가 README 수치를 낸 데이터와 같습니다." if matches else
          "  → 이 기기의 데이터는 README 수치를 낸 데이터와 다릅니다. 고정 후 수치를 다시 내야 합니다.")

    old = frozen.read_manifest(args.out)
    if old:
        same = all(frozen.content_hash(splits[n]) == old["splits"][n]["content_sha256"] for n in splits)
        print(f"기존 고정본 ({old['made_with'].get('platform', '?')}, {old['created']}): "
              + ("내용 같음" if same else "내용 다름"))
    if args.check:
        return 0

    if frozen.npz_path(args.out).exists() and not args.force:
        print(f"\n{frozen.npz_path(args.out)} 가 이미 있습니다. 덮어쓰려면 --force")
        return 1
    manifest = frozen.save(splits, args.out)
    frozen.load(args.out, verify=True)          # read back what was written
    size = frozen.npz_path(args.out).stat().st_size / 1e6
    print(f"\n저장: {frozen.npz_path(args.out)} ({size:.1f} MB)")
    print(f"      {frozen.manifest_path(args.out)}")
    print(f"파일 sha256: {manifest['file_sha256']}")
    print("다음: python scripts/run_synthetic_benchmark.py 가 이 파일을 읽습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
