"""Orchestration of a dialogue among several models.

Every model sees the conversation from its own seat: its own past messages as ``assistant``, the
messages of the others (and of the human moderator) as ``user``, each prefixed with the speaker's
name. Consecutive ``user`` messages are merged, because several chat templates expect the roles
to alternate.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .ollama import ChatStats, OllamaClient, OllamaError
from .workspace import TOOL_SPECS, Workspace, safe_workspace_name

MODERATOR = "Moderatore"
# Extra tokens when tools are offered: a write_file call carries the whole file in its arguments.
TOOL_BUDGET = 3072


@dataclass(frozen=True)
class Agent:
    name: str
    model: str
    system: str = ""
    temperature: float = 0.8


@dataclass(frozen=True)
class DialogueConfig:
    agents: tuple[Agent, ...]
    topic: str
    turns: int = 10
    order: str = "round_robin"  # or "random"
    max_tokens: int = 400
    # Extra tokens for the reasoning of models that think (some, like the qwen3:4b thinking
    # release, cannot be switched off: with think=false they reason inside the reply).
    think_budget: int = 4096
    num_ctx: int = 8192
    stop_word: str = ""
    language: str = "italiano"
    # Shared workspace: agents whose model has the "tools" capability create folders and text
    # files in it through tool calls (see workspace.py); the others take part in words.
    workspace: bool = False
    workspace_name: str = ""  # "" = one new workspace per conversation, named like its log
    max_tool_steps: int = 6  # tool-call rounds per turn before the agent must answer in words

    @staticmethod
    def from_json(data: dict[str, Any]) -> DialogueConfig:
        agents = tuple(
            Agent(
                name=str(a["name"]).strip() or f"Agente {i + 1}",
                model=str(a["model"]),
                system=str(a.get("system", "")),
                temperature=float(a.get("temperature", 0.8)),
            )
            for i, a in enumerate(data["agents"])
        )
        if len(agents) < 2:
            raise ValueError("Servono almeno due agenti.")
        names = [a.name for a in agents]
        if len(set(names)) != len(names) or MODERATOR in names:
            raise ValueError(
                f"I nomi degli agenti devono essere distinti e diversi da {MODERATOR}."
            )
        if not str(data.get("topic", "")).strip():
            raise ValueError("Manca l'argomento iniziale.")
        return DialogueConfig(
            agents=agents,
            topic=str(data["topic"]).strip(),
            turns=max(1, min(200, int(data.get("turns", 10)))),
            order=str(data.get("order", "round_robin")),
            max_tokens=max(32, int(data.get("max_tokens", 400))),
            think_budget=max(0, int(data.get("think_budget", 4096))),
            num_ctx=max(1024, int(data.get("num_ctx", 8192))),
            stop_word=str(data.get("stop_word", "")).strip(),
            language=str(data.get("language", "italiano")).strip() or "italiano",
            workspace=bool(data.get("workspace", False)),
            workspace_name=(
                safe_workspace_name(str(data["workspace_name"]).strip())
                if str(data.get("workspace_name", "")).strip()
                else ""
            ),
            max_tool_steps=max(1, min(12, int(data.get("max_tool_steps", 6)))),
        )


@dataclass(frozen=True)
class Message:
    speaker: str
    content: str
    actions: tuple[str, ...] = ()  # changes made to the workspace during the turn

    def text(self) -> str:
        if not self.actions:
            return self.content
        return f"{self.content}\n(azioni sul workspace: {'; '.join(self.actions)})"


def system_prompt(
    agent: Agent,
    config: DialogueConfig,
    workspace_view: str | None = None,
    tools: bool = False,
) -> str:
    others = [a.name for a in config.agents if a.name != agent.name]
    # Wording learnt from a run with four small models: "Ti chiami X" came back garbled as a
    # "[Ti namo]:" prefix, "Sii conciso" shrank qwen3 to one sentence, and without an explicit
    # request for something new gemma3 only agreed with the others.
    lines = [
        f"Il tuo nome è {agent.name}. Partecipi a una conversazione di gruppo con "
        f"{', '.join(others)}.",
        f"Un {MODERATOR} umano ha aperto la discussione e può intervenire.",
        "Nella cronologia le battute degli altri sono precedute da [Nome]: è solo un'etichetta "
        "della cronologia, tu non usarla.",
        "Scrivi soltanto la tua battuta: niente nome all'inizio, niente parentesi quadre, "
        "niente battute degli altri partecipanti.",
        "Rispondi in 2-4 frasi. Ogni volta porta qualcosa di nuovo: un'idea, un esempio, "
        "una domanda o un disaccordo motivato. Non limitarti ad approvare.",
        f"Scrivi in {config.language}.",
    ]
    if config.stop_word:
        lines.append(
            f"Se ritieni che la conversazione sia conclusa, scrivi {config.stop_word} alla fine."
        )
    if agent.system.strip():
        lines += ["", agent.system.strip()]
    if workspace_view is not None:
        if tools:
            lines += [
                "",
                "Il gruppo ha un workspace condiviso (una cartella) e tu hai degli strumenti per "
                "lavorarci: list_files, read_file, write_file, make_dir. Usali per costruire "
                "davvero ciò di cui si parla: scrivi file completi, non frammenti, e leggi un file "
                "prima di modificarlo. Solo file di testo; niente viene eseguito. Dopo aver usato "
                "gli strumenti scrivi la tua battuta: cosa hai fatto e cosa proponi.",
            ]
        else:
            lines += [
                "",
                "Il gruppo ha un workspace condiviso (una cartella) in cui gli altri scrivono "
                "file. Tu non hai strumenti: contribuisci leggendo lo stato qui sotto, proponendo "
                "modifiche precise e dicendo agli altri cosa scrivere.",
            ]
        lines += ["", "Stato attuale del workspace:", workspace_view]
    return "\n".join(lines)


def perspective(
    agent: Agent,
    config: DialogueConfig,
    history: list[Message],
    workspace_view: str | None = None,
    tools: bool = False,
) -> list[dict[str, Any]]:
    """The chat messages that ``agent`` receives, given the whole history."""
    system = system_prompt(agent, config, workspace_view, tools)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for message in history:
        if message.speaker == agent.name:
            messages.append({"role": "assistant", "content": message.text()})
            continue
        text = f"[{message.speaker}]: {message.text()}"
        if messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": "user", "content": text})
    if messages[-1]["role"] != "user":
        # The agent spoke last (it can happen in random order): give it the floor explicitly.
        messages.append({"role": "user", "content": f"[{MODERATOR}]: Continua pure."})
    return messages


def other_speakers(agent: Agent, config: DialogueConfig) -> list[str]:
    return [a.name for a in config.agents if a.name != agent.name] + [MODERATOR]


def stop_sequences(agent: Agent, config: DialogueConfig) -> list[str]:
    """Generation stops as soon as the agent starts a line of somebody else.

    A small model imitating the '[Name]: ...' history can go on to write the replies of the
    others; those invented lines would then reach the others as if they had been said.
    """
    stops: list[str] = []
    for name in other_speakers(agent, config):
        stops += [f"[{name}]:", f"\n{name}:", f"\n**{name}**:", f"\n**{name}:**"]
    return stops


def cut_impersonation(agent: Agent, config: DialogueConfig, text: str) -> tuple[str, str | None]:
    """Cut the reply where it starts a line of another speaker (when the stop sequences did not
    catch it, e.g. a different spelling). Returns the kept text and the speaker impersonated."""
    names = "|".join(re.escape(n) for n in other_speakers(agent, config))
    match = re.search(
        rf"(?:^|\n)\s*[*_]*\[?({names})\]?[*_]*\s*:", text, flags=re.IGNORECASE
    ) or re.search(rf"\[({names})\]\s*:", text, flags=re.IGNORECASE)
    if match is None:
        return text, None
    return text[: match.start()].rstrip(), match.group(1)


def clean_reply(agent: Agent, text: str) -> str:
    """Drop the formatting that small models copy from the history.

    - a leading label: the agent's own name, or any short '[...]:' (phi4-mini wrote '[Ti namo]:');
    - square brackets around the opening sentence or the whole reply (llama3.2 did both).
    """
    text = text.strip()
    own = rf"^\s*[*_]*\[?{re.escape(agent.name)}\]?[*_]*\s*:\s*[*_]*\s*"
    text = re.sub(own, "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\[[^\[\]\n]{1,30}\]\s*:\s*", "", text)
    text = re.sub(r"^\[([^\[\]]+)\](?!\s*:)", r"\1", text)
    return text.strip()


def next_speaker(config: DialogueConfig, turn: int, last: str | None, rng: random.Random) -> Agent:
    if config.order == "random":
        choices = [a for a in config.agents if a.name != last] or list(config.agents)
        return rng.choice(choices)
    return config.agents[turn % len(config.agents)]


@dataclass
class Session:
    config: DialogueConfig
    client: OllamaClient
    runs_dir: Path
    workspaces_dir: Path | None = None
    id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    history: list[Message] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "idle"

    def __post_init__(self) -> None:
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._injected: list[str] = []
        self._thread: threading.Thread | None = None
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.runs_dir / f"{self.id}.jsonl"
        self.workspace: Workspace | None = None
        if self.config.workspace:
            base = self.workspaces_dir or self.runs_dir.parent / "workspaces"
            self.workspace = Workspace(base / (self.config.workspace_name or self.id))

    # --- events -----------------------------------------------------------------------------
    def emit(self, event_type: str, **data: Any) -> None:
        with self._cond:
            event = {"seq": len(self.events), "type": event_type, "session": self.id, **data}
            self.events.append(event)
            self._cond.notify_all()

    def events_since(self, seq: int, timeout: float) -> list[dict[str, Any]]:
        with self._cond:
            if seq >= len(self.events) and self.status in ("running", "paused"):
                self._cond.wait(timeout)
            return self.events[seq:]

    def _log(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # --- controls ---------------------------------------------------------------------------
    def start(self) -> None:
        self.status = "running"
        self._thread = threading.Thread(target=self._run, name=f"dialogue-{self.id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._resume.set()

    def pause(self) -> None:
        if self.status == "running":
            self._resume.clear()
            self.status = "paused"
            self.emit("status", status="paused")

    def resume(self) -> None:
        if self.status == "paused":
            self.status = "running"
            self._resume.set()
            self.emit("status", status="running")

    def inject(self, text: str) -> None:
        """A message of the human moderator, inserted before the next turn."""
        if text.strip():
            with self._cond:
                self._injected.append(text.strip())

    def _take_injected(self) -> None:
        with self._cond:
            pending, self._injected = self._injected, []
        for text in pending:
            self._add(Message(MODERATOR, text))

    def _add(self, message: Message, **extra: Any) -> None:
        self.history.append(message)
        self.emit("message", speaker=message.speaker, content=message.content, **extra)
        self._log(
            {
                "type": "message",
                "speaker": message.speaker,
                "content": message.content,
                "time": time.time(),
                **extra,
            }
        )

    # --- loop -------------------------------------------------------------------------------
    def _run(self) -> None:
        config = self.config
        self._log(
            {"type": "config", "session": self.id, "time": time.time(), "config": asdict(config)}
        )
        self.emit("status", status="running", config=asdict(config))
        rng = random.Random()
        try:
            caps = {a.model: self.client.capabilities(a.model) for a in config.agents}
            if self.workspace is not None:
                silent = [a.name for a in config.agents if "tools" not in caps[a.model]]
                note = f" Senza strumenti (solo a parole): {', '.join(silent)}." if silent else ""
                self.emit("info", text=f"Workspace: {self.workspace.root}.{note}")
                self._log({"type": "workspace", "root": str(self.workspace.root)})
            self._add(Message(MODERATOR, config.topic))
            last: str | None = None
            for turn in range(config.turns):
                self._resume.wait()
                if self._stop.is_set():
                    break
                self._take_injected()
                agent = next_speaker(config, turn, last, rng)
                model_caps = caps[agent.model]
                reply = self._turn(
                    agent,
                    turn,
                    can_think="thinking" in model_caps,
                    can_use_tools=self.workspace is not None and "tools" in model_caps,
                )
                if self._stop.is_set():
                    break
                last = agent.name
                if config.stop_word and config.stop_word.lower() in reply.lower():
                    self.emit("info", text=f"{agent.name} ha scritto {config.stop_word}: fine.")
                    break
            self.status = "stopped" if self._stop.is_set() else "done"
        except (OllamaError, OSError, ValueError) as error:
            self.status = "error"
            self.emit("error", text=str(error))
            self._log({"type": "error", "text": str(error), "time": time.time()})
        self._log({"type": "end", "status": self.status, "time": time.time()})
        self.emit("status", status=self.status, log=str(self.log_path))

    def _turn(self, agent: Agent, turn: int, can_think: bool, can_use_tools: bool) -> str:
        """One turn: up to ``max_tool_steps`` rounds of tool calls, then a reply in words."""
        config = self.config
        self.emit("turn_start", turn=turn, speaker=agent.name, model=agent.model)
        view = self.workspace.overview() if self.workspace is not None else None
        base = perspective(agent, config, self.history, view, can_use_tools)
        extra: list[dict[str, Any]] = []  # tool calls and results of this turn
        stats = ChatStats()
        thinking: list[str] = []
        raw: list[str] = []
        said: list[str] = []
        actions: list[str] = []
        impersonated: str | None = None
        steps = config.max_tool_steps if can_use_tools else 0
        for step in range(steps + 1):
            content: list[str] = []
            calls: list[dict[str, Any]] = []
            stream = self.client.chat_stream(
                model=agent.model,
                messages=base + extra,
                options={
                    "temperature": agent.temperature,
                    "num_predict": config.max_tokens
                    + (config.think_budget if can_think else 0)
                    + (TOOL_BUDGET if step < steps else 0),
                    "num_ctx": config.num_ctx,
                    "stop": stop_sequences(agent, config),
                },
                # Models that can think always get think=true, so that their reasoning arrives in
                # its own field and never inside the reply; the others must not get the field.
                think=True if can_think else None,
                stats=stats,
                should_stop=self._stop.is_set,
                # The last round has no tools: the agent must then answer in words.
                tools=TOOL_SPECS if step < steps else None,
            )
            for chunk in stream:
                if chunk.kind == "tool_calls":
                    calls.extend(chunk.calls)
                    continue
                (content if chunk.kind == "content" else thinking).append(chunk.text)
                self.emit("token", speaker=agent.name, kind=chunk.kind, text=chunk.text)
            text = "".join(content)
            raw.append(text)
            kept, impersonated = cut_impersonation(agent, config, text)
            if kept.strip():
                said.append(kept)
            if impersonated:
                self.emit(
                    "info", text=f"{agent.name} stava scrivendo anche per {impersonated}: tagliato."
                )
                break
            if not calls or self._stop.is_set():
                break
            extra.append({"role": "assistant", "content": text, "tool_calls": calls})
            for call in calls:
                extra.append(self._tool(agent, call))
                if (action := extra[-1].get("action")) is not None:
                    actions.append(str(action))
                    del extra[-1]["action"]
        reply = clean_reply(agent, "\n\n".join(said))
        if self._stop.is_set() and not reply and not actions:
            return ""
        if not reply and thinking and not actions:
            self.emit(
                "info", text=f"{agent.name} ha esaurito i token ragionando: aumenta il budget."
            )
        joined_raw = "\n\n".join(r for r in raw if r.strip())
        self._add(
            Message(
                agent.name,
                reply or ("(ha lavorato sul workspace)" if actions else "(nessuna risposta)"),
                tuple(actions),
            ),
            turn=turn,
            model=agent.model,
            actions=actions,
            thinking="".join(thinking),
            # What the model wrote before cleaning, kept for analysis when it differs.
            raw=joined_raw if joined_raw.strip() != reply else "",
            impersonated=impersonated or "",
            tokens=stats.eval_count,
            seconds=round(stats.total_seconds, 2),
            tokens_per_second=round(stats.tokens_per_second, 1),
        )
        return reply

    def _tool(self, agent: Agent, call: dict[str, Any]) -> dict[str, Any]:
        """Run one tool call on the workspace; returns the ``tool`` message for the model (with
        an ``action`` key, removed by the caller, when the workspace changed)."""
        function = call.get("function") or {}
        name = str(function.get("name", ""))
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        assert self.workspace is not None
        result = self.workspace.execute(name, arguments)
        path = str(arguments.get("path", ""))
        self.emit(
            "tool", speaker=agent.name, name=name, path=path, ok=result.ok, text=result.text[:400]
        )
        self._log(
            {
                "type": "tool",
                "speaker": agent.name,
                "name": name,
                "arguments": arguments,
                "ok": result.ok,
                "result": result.text[:2000],
                "time": time.time(),
            }
        )
        message: dict[str, Any] = {"role": "tool", "content": result.text, "tool_name": name}
        if result.action:
            message["action"] = result.action
        return message
