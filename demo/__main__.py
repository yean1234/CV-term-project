"""python -m demo [--host 127.0.0.1] [--port 7860] [--open]"""
from __future__ import annotations

import argparse
import os
import socket
import threading
import webbrowser

import uvicorn


def _free_port(host: str, start: int, tries: int = 20) -> int:
    """The first port from `start` that nothing is listening on."""
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return start


def main():
    ap = argparse.ArgumentParser(description="structgate web demo")
    ap.add_argument("--host", default=os.environ.get("DEMO_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = ap.parse_args()
    port = _free_port(args.host, args.port)
    if port != args.port:
        print(f"  포트 {args.port}이(가) 사용 중이라 {port}로 엽니다.")
    url = f"http://{args.host}:{port}"
    print(f"\n  구조 유지 검사대  →  {url}\n  끝내려면 Ctrl+C\n")
    if args.open:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run("demo.server:app", host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
