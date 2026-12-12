"""Find simulator seeds that show the presentation's demo scenarios on this machine.

    python scripts/check_demo_seeds.py            # seeds 1..20
    python scripts/check_demo_seeds.py --to 50

The simulator draws with numpy and OpenCV, so a seed checked on one machine can draw
differently on another.  Open the demo as http://127.0.0.1:7860/?seed=N with a seed
marked ALL here.  No server or network is needed; the demo app runs in-process.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from demo.server import app  # noqa: E402

HEAVY = "눈이랑 전구, 오너먼트로 화려하게 꾸며줘"
SNOW = "지붕에 눈 쌓이게 해줘"
# (label, prompt, defect, wanted (compare kind, gate primary cause))
SCENARIOS = [
    ("1 장식 많음", HEAVY, "none", ("ssim-overkill", "pass")),        # SSIM 탈락, 지표 통과
    ("2 영역 넘침", SNOW, "overflow", ("ssim-missed", "overflow")),   # SSIM 통과, 지표 탈락
    ("3 이동", SNOW, "shift", ("agree-fail", "shift")),
    ("4 배율", SNOW, "scale", ("agree-fail", "scale")),
    ("5 디테일", SNOW, "structure_loss", ("agree-fail", "structure")),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="house")
    ap.add_argument("--to", type=int, default=20)
    args = ap.parse_args()
    client = TestClient(app)
    img = client.get(f"/api/sample/{args.sample}").content
    print("seed  " + "  ".join(s[0] for s in SCENARIOS))
    good = []
    for seed in range(1, args.to + 1):
        marks = []
        for _, prompt, defect, want in SCENARIOS:
            d = client.post("/api/edit", files={"image": ("o.png", img, "image/png")},
                            data={"prompt": prompt, "engine": "sim", "defect": defect, "seed": str(seed)}).json()
            marks.append((d["compare"]["kind"], d["gate"]["primary"]) == want)
        if all(marks):
            good.append(seed)
        print(f"{seed:4d}  " + "  ".join(("O" if ok else ".").center(len(s[0])) for ok, s in zip(marks, SCENARIOS))
              + ("   ALL" if all(marks) else ""))
    print("\n모든 시나리오가 나오는 시드: " + (", ".join(map(str, good)) or "없음 (--to 를 늘려 보세요)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
