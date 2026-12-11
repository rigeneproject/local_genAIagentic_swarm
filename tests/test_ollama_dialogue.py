"""The dialogue tool among local Ollama models: perspective, cleaning, ordering, a fake run."""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from ollama_dialogue.dialogue import (
    MODERATOR,
    Agent,
    DialogueConfig,
    Message,
    Session,
    clean_reply,
    cut_impersonation,
    next_speaker,
    perspective,
    stop_sequences,
)
from ollama_dialogue.ollama import ChatStats, Chunk, OllamaClient
from ollama_dialogue.workspace import Workspace

A = Agent("Qwen", "qwen3:4b", system="Sei favorevole.")
B = Agent("Gemma", "gemma3:4b")
C = Agent("Terzo", "qwen3:8b")
CONFIG = DialogueConfig(agents=(A, B, C), topic="Argomento", turns=4)


def test_each_agent_sees_its_own_messages_as_assistant() -> None:
    history = [Message(MODERATOR, "Argomento"), Message("Qwen", "Ciao"), Message("Gemma", "Salve")]
    seen_by_qwen = perspective(A, CONFIG, history)
    assert [m["role"] for m in seen_by_qwen] == ["system", "user", "assistant", "user"]
    assert seen_by_qwen[3]["content"] == "[Gemma]: Salve"
    assert "Sei favorevole." in seen_by_qwen[0]["content"]

    seen_by_terzo = perspective(C, CONFIG, history)
    # Moderator, Qwen and Gemma are all "user" for Terzo: merged into one message.
    assert [m["role"] for m in seen_by_terzo] == ["system", "user"]
    assert seen_by_terzo[1]["content"].splitlines()[::2] == [
        "[Moderatore]: Argomento",
        "[Qwen]: Ciao",
        "[Gemma]: Salve",
    ]


def test_an_agent_that_spoke_last_is_given_the_floor() -> None:
    history = [Message(MODERATOR, "Argomento"), Message("Qwen", "Ciao")]
    assert perspective(A, CONFIG, history)[-1]["role"] == "user"


def test_clean_reply_drops_the_speakers_own_name() -> None:
    assert clean_reply(A, "[Qwen]: Penso di sì.") == "Penso di sì."
    assert clean_reply(A, "**Qwen:** Penso di sì.") == "Penso di sì."
    assert clean_reply(A, "Gemma: ha ragione") == "Gemma: ha ragione"


def test_order() -> None:
    rng = random.Random(0)
    assert [next_speaker(CONFIG, t, None, rng).name for t in range(4)] == [
        "Qwen",
        "Gemma",
        "Terzo",
        "Qwen",
    ]
    random_config = DialogueConfig(agents=(A, B, C), topic="x", order="random")
    last = None
    for turn in range(50):
        speaker = next_speaker(random_config, turn, last, rng).name
        assert speaker != last
        last = speaker


def test_config_validation() -> None:
    agent = {"name": "Qwen", "model": "qwen3:4b"}
    with pytest.raises(ValueError):
        DialogueConfig.from_json({"agents": [agent], "topic": "x"})
    with pytest.raises(ValueError):
        DialogueConfig.from_json({"agents": [agent, agent], "topic": "x"})
    with pytest.raises(ValueError):
        DialogueConfig.from_json({"agents": [agent, {"name": "G", "model": "m"}], "topic": " "})
    config = DialogueConfig.from_json(
        {"agents": [agent, {"name": "G", "model": "m"}], "topic": "x", "turns": 999}
    )
    assert config.turns == 200


class FakeClient(OllamaClient):
    def __init__(self) -> None:
        super().__init__("http://fake")
        self.calls: list[list[dict[str, Any]]] = []
        self.think_flags: list[bool | None] = []

    def capabilities(self, model: str) -> frozenset[str]:
        return frozenset({"completion", "thinking"} if model.startswith("qwen") else {"completion"})

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any],
        think: bool | None,
        stats: ChatStats,
        should_stop: Callable[[], bool],
        keep_alive: str = "15m",
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[Chunk]:
        self.calls.append(messages)
        self.think_flags.append(think)
        yield Chunk("thinking", "hmm")
        yield Chunk("content", f"Risposta {len(self.calls)}")
        stats.eval_count = 3


def test_a_run_with_a_fake_client(tmp_path: Path) -> None:
    client = FakeClient()
    config = DialogueConfig(agents=(A, B), topic="Argomento", turns=3, stop_word="")
    session = Session(config, client, tmp_path)
    session.start()
    assert session._thread is not None
    session._thread.join(timeout=5)

    assert session.status == "done"
    assert [m.speaker for m in session.history] == [MODERATOR, "Qwen", "Gemma", "Qwen"]
    # think=true goes only to the model that can think; gemma gets no field at all.
    assert client.think_flags == [True, None, True]
    records = [json.loads(line) for line in session.log_path.read_text("utf-8").splitlines()]
    assert records[0]["type"] == "config" and records[-1]["status"] == "done"
    assert sum(r["type"] == "message" for r in records) == 4
    kinds = {e["type"] for e in session.events}
    assert {"turn_start", "token", "message", "status"} <= kinds


def test_formatting_copied_from_the_history_is_removed() -> None:
    # Replies of phi4-mini and llama3.2 in the run 20261211-181302.
    phi = Agent("phi4", "phi4-mini")
    assert clean_reply(phi, "[Ti namo]: Ho un forte interesse.") == "Ho un forte interesse."
    llama = Agent("llama", "llama3.2:3b")
    assert clean_reply(llama, "[Sono d'accordo con Gemma.]") == "Sono d'accordo con Gemma."
    assert clean_reply(llama, "[Spero di contribuire.] La transizione è ambiziosa.") == (
        "Spero di contribuire. La transizione è ambiziosa."
    )
    assert clean_reply(llama, "Vedi [1] e [2].") == "Vedi [1] e [2]."


def test_a_reply_is_cut_where_it_speaks_for_somebody_else() -> None:
    phi = Agent("phi4", "phi4-mini")
    config = DialogueConfig(agents=(A, B, phi, Agent("llama", "llama3.2:3b")), topic="x")
    text = (
        "Penso che le fonti contino.\n\n[llama]: Hai ragione.\n\n[Qwen]: L'IA ottimizza.\n\n"
        "[Gemma]: L'IA prevede il meteo."
    )
    assert cut_impersonation(phi, config, text) == ("Penso che le fonti contino.", "llama")
    assert cut_impersonation(phi, config, "Gemma ha ragione: vero.") == (
        "Gemma ha ragione: vero.",
        None,
    )
    stops = stop_sequences(phi, config)
    assert "[Gemma]:" in stops and "[Moderatore]:" in stops and "[phi4]:" not in stops


@pytest.mark.parametrize(
    "path",
    [
        "../fuori.txt",
        "a/../../fuori.txt",
        "/etc/passwd",
        "C:/Windows/x.txt",
        "c:x.txt",
        "file.txt:stream",
        ".nascosto/x.txt",
        "CON.txt",
        "aux",
        "dir/nul.md",
        "dir /x.txt",
    ],
)
def test_the_workspace_refuses_paths_outside_or_unsafe(tmp_path: Path, path: str) -> None:
    workspace = Workspace(tmp_path / "ws")
    result = workspace.execute("write_file", {"path": path, "content": "x"})
    assert not result.ok and result.action == ""
    assert not (tmp_path / "fuori.txt").exists()


def test_the_workspace_writes_text_files_within_limits(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws")
    ok = workspace.execute("write_file", {"path": "src\\gioco.py", "content": "print(1)\n"})
    assert ok.ok and ok.action == "scritto src/gioco.py (9 byte)"
    assert (tmp_path / "ws" / "src" / "gioco.py").read_text() == "print(1)\n"
    assert not workspace.execute("write_file", {"path": "x.exe", "content": "MZ"}).ok
    assert not workspace.execute("write_file", {"path": "big.txt", "content": "x" * 100_001}).ok
    assert not workspace.execute("write_file", {"path": "src", "content": "x"}).ok
    assert workspace.execute("make_dir", {"path": "docs/api"}).action == "creato docs/api/"
    assert "src/gioco.py (9 byte)" in workspace.execute("list_files", {}).text
    assert workspace.execute("read_file", {"path": "src/gioco.py"}).text == "print(1)\n"
    assert not workspace.execute("read_file", {"path": "manca.md"}).ok
    assert not workspace.execute("rm", {"path": "src/gioco.py"}).ok
    assert "print(1)" in workspace.overview()


class ToolClient(FakeClient):
    """qwen* can use tools: on its first call it writes a file, then it answers."""

    def capabilities(self, model: str) -> frozenset[str]:
        return frozenset({"completion", "tools"} if model.startswith("qwen") else {"completion"})

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any],
        think: bool | None,
        stats: ChatStats,
        should_stop: Callable[[], bool],
        keep_alive: str = "15m",
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[Chunk]:
        self.calls.append(messages)
        self.think_flags.append(tools is not None)
        if tools and messages[-1]["role"] != "tool":
            call = {
                "function": {
                    "name": "write_file",
                    "arguments": {"path": "README.md", "content": "# Gioco\n"},
                }
            }
            yield Chunk("tool_calls", "", (call,))
            return
        yield Chunk("content", f"Fatto {len(self.calls)}")


def test_an_agent_writes_in_the_workspace_and_the_others_see_it(tmp_path: Path) -> None:
    client = ToolClient()
    config = DialogueConfig(agents=(A, B), topic="Costruite", turns=2, workspace=True)
    session = Session(config, client, tmp_path / "runs", workspaces_dir=tmp_path / "ws")
    session.start()
    assert session._thread is not None
    session._thread.join(timeout=5)

    assert session.status == "done"
    assert (tmp_path / "ws" / session.id / "README.md").read_text() == "# Gioco\n"
    qwen = session.history[1]
    assert qwen.actions == ("scritto README.md (8 byte)",)
    # Gemma has no tools: no tools offered, but it sees the workspace and Qwen's action.
    assert client.think_flags == [True, True, False]
    gemma_view = client.calls[-1]
    assert "README.md" in gemma_view[0]["content"]
    assert "Tu non hai strumenti" in gemma_view[0]["content"]
    assert "(azioni sul workspace: scritto README.md (8 byte))" in gemma_view[-1]["content"]
    # The tool result went back to Qwen in the same turn.
    assert client.calls[1][-1] == {
        "role": "tool",
        "content": "Scritto README.md (8 byte).",
        "tool_name": "write_file",
    }
