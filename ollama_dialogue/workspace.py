"""A sandboxed folder where the agents create folders and text files through tool calls.

Safety rules: relative paths only, never outside the root (checked after resolving, so links
cannot escape), no hidden or Windows-reserved names, text files with an allowed extension only,
size and count limits, nothing is ever deleted or executed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_SUFFIXES = frozenset(
    {
        ".md",
        ".txt",
        ".py",
        ".js",
        ".ts",
        ".html",
        ".css",
        ".json",
        ".csv",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".sql",
        ".sh",
        ".ps1",
        ".xml",
        ".svg",
    }
)
MAX_FILE_BYTES = 100_000
MAX_FILES = 200
MAX_READ_CHARS = 12_000
RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.IGNORECASE)
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "Elenca file e cartelle del workspace condiviso.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Cartella relativa, '.' = radice"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Legge un file di testo del workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Percorso relativo"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Crea o sovrascrive un file di testo nel workspace (crea le cartelle "
            "mancanti). Scrivi sempre il contenuto completo del file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Percorso relativo, es. src/app.py"},
                    "content": {"type": "string", "description": "Contenuto completo del file"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "make_dir",
            "description": "Crea una cartella nel workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Percorso relativo"}},
                "required": ["path"],
            },
        },
    },
]


class WorkspaceError(ValueError):
    """A request the workspace refuses; the message is shown to the model."""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    text: str  # returned to the model
    action: str = ""  # summary for the others when something changed ("" for reads)


def safe_workspace_name(name: str) -> str:
    if not SAFE_NAME.match(name):
        raise ValueError("Nome del workspace: solo lettere, cifre, '-' e '_' (max 64).")
    return name


class Workspace:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()

    # --- paths ------------------------------------------------------------------------------
    def resolve(self, relative: str) -> Path:
        text = str(relative).strip().replace("\\", "/")
        if text in ("", ".", "./", "/"):
            return self.root
        if text.startswith("/") or ":" in text:
            raise WorkspaceError(f"Percorso non ammesso: {relative!r}. Usa percorsi relativi.")
        parts = [p for p in text.split("/") if p not in ("", ".")]
        for part in parts:
            if part == "..":
                raise WorkspaceError("Non si può uscire dal workspace ('..').")
            if part.startswith(".") or RESERVED.match(part) or part.endswith((" ", ".")):
                raise WorkspaceError(f"Nome non ammesso: {part!r}.")
        path = self.root.joinpath(*parts)
        if not path.resolve().is_relative_to(self.root):
            raise WorkspaceError("Il percorso esce dal workspace.")
        return path

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."

    def files(self) -> list[Path]:
        return sorted(p for p in self.root.rglob("*") if p.is_file())

    # --- operations -------------------------------------------------------------------------
    def list_files(self, relative: str = ".") -> str:
        base = self.resolve(relative)
        if not base.is_dir():
            raise WorkspaceError(f"Non è una cartella: {relative!r}.")
        lines = []
        for path in sorted(base.rglob("*")):
            rel = self.relative(path)
            lines.append(f"{rel}/" if path.is_dir() else f"{rel} ({path.stat().st_size} byte)")
        return "\n".join(lines[:MAX_FILES]) or "(workspace vuoto)"

    def read_file(self, relative: str) -> str:
        path = self.resolve(relative)
        if not path.is_file():
            raise WorkspaceError(f"File inesistente: {relative!r}.")
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_READ_CHARS:
            return text[:MAX_READ_CHARS] + f"\n… (troncato: {len(text)} caratteri in tutto)"
        return text

    def write_file(self, relative: str, content: str) -> int:
        path = self.resolve(relative)
        if path == self.root or path.is_dir():
            raise WorkspaceError("Serve il percorso di un file, non di una cartella.")
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            allowed = " ".join(sorted(ALLOWED_SUFFIXES))
            raise WorkspaceError(f"Estensione non ammessa ({path.suffix or 'nessuna'}): {allowed}")
        data = str(content).encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise WorkspaceError(f"File troppo grande ({len(data)} byte, max {MAX_FILE_BYTES}).")
        if not path.exists() and len(self.files()) >= MAX_FILES:
            raise WorkspaceError(f"Troppi file nel workspace (max {MAX_FILES}).")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return len(data)

    def make_dir(self, relative: str) -> None:
        path = self.resolve(relative)
        if path.exists() and not path.is_dir():
            raise WorkspaceError(f"Esiste già un file con questo nome: {relative!r}.")
        path.mkdir(parents=True, exist_ok=True)

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run one tool call; never raises for the model's mistakes, it reports them."""
        try:
            path = str(arguments.get("path", "."))
            if name == "list_files":
                return ToolResult(True, self.list_files(path))
            if name == "read_file":
                return ToolResult(True, self.read_file(path))
            if name == "write_file":
                size = self.write_file(path, str(arguments.get("content", "")))
                rel = self.relative(self.resolve(path))
                return ToolResult(
                    True, f"Scritto {rel} ({size} byte).", f"scritto {rel} ({size} byte)"
                )
            if name == "make_dir":
                self.make_dir(path)
                rel = self.relative(self.resolve(path))
                return ToolResult(True, f"Cartella {rel}/ pronta.", f"creato {rel}/")
            return ToolResult(False, f"Strumento sconosciuto: {name}.")
        except (WorkspaceError, OSError) as error:
            return ToolResult(False, f"Errore: {error}")

    # --- views ------------------------------------------------------------------------------
    def overview(self, budget: int = 2500) -> str:
        """Tree plus the beginning of the most recently changed files, within ``budget`` chars."""
        files = self.files()
        if not files:
            return "(il workspace è vuoto)"
        tree = "\n".join(f"- {self.relative(p)} ({p.stat().st_size} byte)" for p in files[:60])
        parts = [tree]
        remaining = budget
        for path in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
            if remaining <= 200:
                break
            text = path.read_text(encoding="utf-8", errors="replace")
            excerpt = text[: remaining - 100]
            more = "\n…" if len(text) > len(excerpt) else ""
            parts.append(f"--- {self.relative(path)} ---\n{excerpt}{more}")
            remaining -= len(excerpt) + 100
        return "\n\n".join(parts)

    def tree(self) -> list[dict[str, Any]]:
        return [
            {
                "path": self.relative(p),
                "dir": p.is_dir(),
                "size": p.stat().st_size if p.is_file() else 0,
            }
            for p in sorted(self.root.rglob("*"))
        ]
