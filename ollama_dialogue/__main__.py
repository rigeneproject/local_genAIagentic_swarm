"""Entry point: ``python -m ollama_dialogue [--port 8765] [--ollama URL] [--open]``."""

from __future__ import annotations

import argparse
import os
import threading
import webbrowser
from pathlib import Path

from .ollama import DEFAULT_HOST, OllamaClient
from .server import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Dialogo tra modelli Ollama locali.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ollama", default=os.environ.get("OLLAMA_HOST_URL", DEFAULT_HOST))
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path(__file__).resolve().parent / "runs",
        help="cartella dei log JSONL delle conversazioni",
    )
    parser.add_argument("--open", action="store_true", help="apre il browser all'avvio")
    args = parser.parse_args()
    if args.open:
        url = f"http://{args.host}:{args.port}"
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    serve(args.host, args.port, OllamaClient(args.ollama), args.runs)


if __name__ == "__main__":
    main()
