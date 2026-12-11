"""python -m demo [--host 127.0.0.1] [--port 7860]"""
from __future__ import annotations

import argparse
import os

import uvicorn


def main():
    ap = argparse.ArgumentParser(description="structgate web demo")
    ap.add_argument("--host", default=os.environ.get("DEMO_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = ap.parse_args()
    print(f"\n  구조 유지 검사대  →  http://{args.host}:{args.port}\n")
    uvicorn.run("demo.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
