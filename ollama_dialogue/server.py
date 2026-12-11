"""Local web server: serves the page, runs one dialogue at a time and streams its events (SSE)."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .dialogue import DialogueConfig, Session
from .ollama import OllamaClient, OllamaError

STATIC = Path(__file__).resolve().parent / "static"


class App:
    def __init__(self, client: OllamaClient, runs_dir: Path) -> None:
        self.client = client
        self.runs_dir = runs_dir
        self.session: Session | None = None
        self.lock = threading.Lock()

    def start(self, data: dict[str, Any]) -> Session:
        config = DialogueConfig.from_json(data)
        with self.lock:
            if self.session is not None:
                self.session.stop()
            self.session = Session(config, self.client, self.runs_dir)
            self.session.start()
            return self.session


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "OllamaDialogue/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # keep the console readable: one line per request is noise here

        # --- helpers ------------------------------------------------------------------------
        def _json(self, body: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("JSON object expected")
            return data

        # --- routes -------------------------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                raw = (STATIC / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif url.path == "/api/models":
                try:
                    models = [asdict(m) for m in app.client.models()]
                    for model in models:
                        if not (model["is_embedding"] or model["is_cloud"]):
                            caps = app.client.capabilities(model["name"])
                            model["thinking"] = "thinking" in caps
                            model["tools"] = "tools" in caps
                    self._json({"models": models})
                except OllamaError as error:
                    self._json({"error": str(error)}, HTTPStatus.BAD_GATEWAY)
            elif url.path == "/api/workspace":
                self._workspace(parse_qs(url.query).get("path", [""])[0])
            elif url.path == "/api/events":
                since = int(parse_qs(url.query).get("since", ["0"])[0])
                last_id = self.headers.get("Last-Event-ID")  # automatic browser reconnection
                if last_id and last_id.isdigit():
                    since = max(since, int(last_id) + 1)
                self._events(since)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                data = self._body()
                if path == "/api/start":
                    started = app.start(data)
                    self._json({"session": started.id, "log": str(started.log_path)})
                    return
                session = app.session
                if session is None:
                    self._json({"error": "Nessuna conversazione attiva."}, HTTPStatus.CONFLICT)
                    return
                if path == "/api/stop":
                    session.stop()
                elif path == "/api/pause":
                    session.pause()
                elif path == "/api/resume":
                    session.resume()
                elif path == "/api/inject":
                    session.inject(str(data.get("text", "")))
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._json({"ok": True, "status": session.status})
            except (ValueError, KeyError, TypeError) as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def _workspace(self, path: str) -> None:
            """The tree of the current workspace, or one of its files with ?path=."""
            session = app.session
            workspace = session.workspace if session is not None else None
            if workspace is None:
                self._json({"enabled": False, "files": []})
            elif not path:
                self._json(
                    {"enabled": True, "root": str(workspace.root), "files": workspace.tree()}
                )
            else:
                try:
                    content = workspace.read_file(path)
                    self._json({"path": path, "content": content})
                except (ValueError, OSError) as error:
                    self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def _events(self, since: int) -> None:
            """Server-Sent Events of the current session; the page reconnects with ?since=."""
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            session = app.session
            seq = since
            try:
                while session is not None and session is app.session:
                    events = session.events_since(seq, timeout=15.0)
                    if not events:
                        self.wfile.write(b": keep-alive\n\n")
                    for event in events:
                        line = json.dumps(event, ensure_ascii=False)
                        self.wfile.write(f"id: {event['seq']}\ndata: {line}\n\n".encode())
                    self.wfile.flush()
                    seq += len(events)
                    if session.status not in ("running", "paused") and not events:
                        break
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def serve(host: str, port: int, client: OllamaClient, runs_dir: Path) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(App(client, runs_dir)))
    server.daemon_threads = True
    print(f"Dialogo tra modelli: http://{host}:{port}  (Ctrl+C per uscire)")
    print(f"Ollama: {client.host}   Log delle conversazioni: {runs_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
