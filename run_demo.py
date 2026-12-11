#!/usr/bin/env python3
"""Start the web demo with one command, from a fresh clone.

    python run_demo.py            # sets up .venv on first run, then opens the page
    python run_demo.py --port 8000 --no-open

On the first run this creates .venv next to this file and installs
requirements-demo.txt into it (a few minutes).  Later runs start at once, and
reinstall only when the requirements files change.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQS = [ROOT / "requirements-demo.txt", ROOT / "requirements.txt"]
STAMP = VENV / ".demo-requirements"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def requirements_hash() -> str:
    h = hashlib.sha256()
    for f in REQS:
        h.update(f.read_bytes())
    return h.hexdigest()


def main() -> int:
    if sys.version_info < (3, 9):
        print("Python 3.9 이상이 필요합니다. 현재 버전: " + sys.version.split()[0])
        return 1
    py = venv_python()
    if not py.exists():
        print("처음 실행입니다. 가상 환경(.venv)을 만듭니다…")
        venv.create(VENV, with_pip=True)
    want = requirements_hash()
    if not STAMP.exists() or STAMP.read_text().strip() != want:
        print("필요한 패키지를 설치합니다. 처음에는 몇 분 걸립니다…")
        r = subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "-q",
                            "-r", str(REQS[0])], cwd=ROOT)
        if r.returncode != 0:
            print("\n패키지 설치에 실패했습니다. 위의 오류를 확인한 뒤 다시 실행해 주세요.")
            return r.returncode
        STAMP.write_text(want)
    args = sys.argv[1:]
    if "--no-open" in args:
        args.remove("--no-open")
    else:
        args.append("--open")
    try:
        return subprocess.call([str(py), "-m", "demo", *args], cwd=ROOT)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
