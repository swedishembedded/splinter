# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for watching and correcting an
# autonomous agent while it works in its sandbox, for its clients. If your team
# needs expertise in supervising agent runs then you can procure our services by
# sending an email to info@swedishembedded.com.
"""A live attempt: the agent serves its session on a control socket the host can reach, for a person to follow and
correct while it runs (Sven's ``--control-socket``, followed with ``sven attach``).

The socket is ``/splinter/live/control.sock`` in the sandbox, a bind of a short host directory of its own
(``socket_dir``): a Unix socket's address holds about a hundred bytes, a trial's directory is often longer, and proot
binds a socket whose host path is longer than that elsewhere, where Sven cannot rename it into place. The session's id
is fixed by the worker before the agent starts: Sven names a session after the file stem of its trace, so the trace is
written to ``/logs/agent/<id>.json`` and renamed to ``trajectory.json`` when the agent ends.

``agent/live.json`` (``splinter.live/1``) records the attempt's live session from the moment the agent starts, so a
controller or workbench that restarts finds it: ``slot``, ``attempt``, when it started (``started_at``), who ran where
(``identity``: the agent, its model, the sandbox provider and image), and either ``session_id`` with ``socket`` (its
host path) or ``unavailable``, the reason there is no live view. Once the socket is there the worker connects to it
from the host as a follower would; a socket the host cannot reach (an agent running as another user) is recorded as
``unavailable`` with the reason, its session id kept. The socket's directory is removed when the agent ends.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "splinter.live/1"
LIVE_FILE = "live.json"
SOCKET_NAME = "control.sock"
SANDBOX_DIR = "/splinter/live"
TRACE_DIR = "/logs/agent"
# The longest host path of the socket's directory: Sven binds a staging name of about 30 bytes beside the socket, and
# the whole address must fit the 108 bytes of ``sun_path``.
MAX_DIR_BYTES = 70
# How long the worker waits for the agent's first line on the socket before it says the host cannot follow it.
_HELLO_TIMEOUT_SEC = 10.0
_POLL_SEC = 0.2


def new_session_id() -> str:
    """A fresh session id: an attempt's session is never confused with another's served at the same path."""
    return str(uuid.uuid4())


def socket_dir(trial: Path) -> Path:
    """The host directory of the trial's socket: short, and the same for the same trial, so a worker that resumes a
    job or reconciles it finds it again."""
    name = hashlib.sha256(str(trial.resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"splinter-live-{name}"


def too_long(directory: Path) -> str | None:
    """Why a socket cannot be served in ``directory``, or ``None``."""
    if len(str(directory).encode()) > MAX_DIR_BYTES:
        return f"the socket's directory {directory} is longer than a socket address allows ({MAX_DIR_BYTES} bytes)"
    return None


def remove_socket_dir(trial: Path) -> None:
    """Remove the trial's socket directory and whatever a killed agent left in it."""
    shutil.rmtree(socket_dir(trial), ignore_errors=True)


def record(slot: dict, attempt: int, *, socket: Path | None = None, session_id: str | None = None,
           unavailable: str | None = None, identity: dict | None = None) -> dict:
    """The ``live.json`` of an attempt: served (``session_id`` on ``socket``) or not, and why (``unavailable``)."""
    entry: dict = {"schema": SCHEMA, "slot": slot, "attempt": attempt, "identity": identity or {},
                   "started_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")}
    if session_id is not None and socket is not None:
        entry["session_id"] = session_id
        entry["socket"] = str(socket)
    if unavailable is not None:
        entry["unavailable"] = unavailable
    return entry


def write(logs_dir: Path, entry: dict) -> None:
    """Write ``entry`` as the trial's ``agent/live.json``, atomically: a reader never sees half of it."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    partial = logs_dir / f".{LIVE_FILE}.partial"
    partial.write_text(json.dumps(entry, sort_keys=True) + "\n")
    os.replace(partial, logs_dir / LIVE_FILE)


def read(logs_dir: Path) -> dict | None:
    """The trial's live record, or ``None`` when the attempt wrote none (or it is unreadable)."""
    try:
        entry = json.loads((logs_dir / LIVE_FILE).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return entry if isinstance(entry, dict) and entry.get("schema") == SCHEMA else None


def interventions(trace: Path) -> int | None:
    """How many of the trajectory's steps are a person's intervention through the socket (Sven marks each
    ``extra.sven.intervention``); ``None`` without a readable trajectory."""
    try:
        document = json.loads(trace.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    steps = document.get("steps") if isinstance(document, dict) else None
    if not isinstance(steps, list):
        return None
    return sum(1 for step in steps if isinstance(step, dict)
               and isinstance(((step.get("extra") or {}).get("sven") or {}).get("intervention"), dict))


def report_entry(trial: Path) -> dict | None:
    """The report's ``live``: what the trial's record says of its session, and how many interventions its trajectory
    records when it served one."""
    entry = read(trial / "agent")
    if entry is None:
        return None
    report = {key: entry[key] for key in ("session_id", "socket", "unavailable") if key in entry}
    if "session_id" in entry and (count := interventions(trial / "agent" / "trajectory.json")) is not None:
        report["interventions"] = count
    return report


def finish_trace(logs_dir: Path, session_id: str, trace_name: str = "trajectory.json") -> None:
    """Give the session's trace its usual name once the agent ended (also when it ended badly)."""
    written = logs_dir / f"{session_id}.json"
    if written.is_file() and not (logs_dir / trace_name).exists():
        os.replace(written, logs_dir / trace_name)
        lock = logs_dir / f"{session_id}.json.lock"  # Sven's lock beside the trace, kept as a trace's always is
        if lock.exists():
            os.replace(lock, logs_dir / f"{trace_name}.lock")


async def _hello(socket: Path) -> dict:
    """The first line the socket sends. An agent that serves another user than the connecting one closes the connection
    without a word (Sven's same-user check), which is a refusal, as the operating system's is."""
    reader, writer = await asyncio.open_unix_connection(str(socket))
    try:
        line = await asyncio.wait_for(reader.readline(), _HELLO_TIMEOUT_SEC)
    finally:
        writer.close()
    if not line:
        raise PermissionError(f"{socket} closed the connection without a word")
    return json.loads(line)


async def confirm(logs_dir: Path, entry: dict, agent_done: asyncio.Event) -> None:
    """Wait for the agent's socket and connect to it from the host; record why the host cannot follow it when it
    cannot. Ends quietly when the agent ends first (it never served one, or served it too briefly to matter)."""
    socket = Path(entry["socket"])
    while not socket.exists():
        if agent_done.is_set():
            return
        await asyncio.sleep(_POLL_SEC)
    try:
        hello = await _hello(socket)
        ids = [s.get("id") for s in hello.get("sessions", [])] if hello.get("type") == "session_list" else []
        if entry["session_id"] in ids:
            return
        reason = f"the socket serves another session ({', '.join(map(str, ids)) or 'none'})"
    except PermissionError:
        reason = "the agent's socket refuses the worker's user (the sandbox runs the agent as another user)"
    except (OSError, ValueError, asyncio.TimeoutError) as exc:
        if agent_done.is_set():
            return
        reason = f"the agent's socket does not answer: {type(exc).__name__}: {exc}"
    write(logs_dir, {**entry, "unavailable": reason})
