# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for watching and correcting an
# autonomous agent while it works in its sandbox, for its clients. If your team
# needs expertise in supervising agent runs then you can procure our services by
# sending an email to info@swedishembedded.com.
"""A live attempt whose agent runs as another user than the worker (a container whose image sets a user): the socket
is there but the host cannot connect, which is recorded as ``unavailable`` with the reason, the session id kept, and is
never a failure of the attempt. The decision is exercised on the socket the way each refusal shows: a connection the
agent closes without a word (Sven's same-user check) and one the operating system refuses. A Docker daemon is not
needed for this, nor used."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket as sockets
import threading
from pathlib import Path

import pytest

from splinter_harbor_worker import live

SESSION = "6f1d1c52-7a1e-4a53-9f43-3c6cf5f2d4aa"


def recorded(logs: Path, socket: Path) -> dict:
    entry = live.record({"pass": "local", "task": "t", "slot": 0}, 0, socket=socket, session_id=SESSION,
                        identity={"agent": "sven", "sandbox": "docker"})
    live.write(logs, entry)
    return entry


@contextlib.contextmanager
def silent_socket(path: Path):
    """A control socket that closes every connection without a word, as an agent serving another user does."""
    server = sockets.socket(sockets.AF_UNIX)
    server.bind(str(path))
    server.listen()

    def refuse():
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            connection.close()

    thread = threading.Thread(target=refuse, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.close()
        thread.join(timeout=5)


def confirm(logs: Path, entry: dict, *, agent_done: bool = False) -> None:
    async def run() -> None:
        done = asyncio.Event()
        if agent_done:
            done.set()
        await asyncio.wait_for(live.confirm(logs, entry, done), timeout=30)

    asyncio.run(run())


def assert_unavailable(logs: Path, entry: dict) -> None:
    after = live.read(logs)
    assert after is not None
    assert "refuses the worker's user" in after["unavailable"], after
    assert after["session_id"] == SESSION and after["socket"] == entry["socket"], "the session is kept"
    assert live.report_entry(logs.parent)["unavailable"] == after["unavailable"]


def test_a_socket_the_agent_closes_without_a_word_is_recorded_unavailable_and_never_a_failure(tmp_path):
    logs, socket = tmp_path / "agent", tmp_path / "control.sock"
    entry = recorded(logs, socket)
    with silent_socket(socket):
        confirm(logs, entry)
    assert_unavailable(logs, entry)


def test_a_socket_the_system_refuses_is_recorded_unavailable_and_never_a_failure(tmp_path, monkeypatch):
    logs, socket = tmp_path / "agent", tmp_path / "control.sock"
    entry = recorded(logs, socket)
    socket.touch()

    async def refused(path: Path) -> dict:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(live, "_hello", refused)
    confirm(logs, entry)
    assert_unavailable(logs, entry)


def test_an_agent_that_ends_before_its_socket_appears_leaves_the_record_as_it_was(tmp_path):
    logs = tmp_path / "agent"
    entry = recorded(logs, tmp_path / "control.sock")
    confirm(logs, entry, agent_done=True)
    assert live.read(logs) == json.loads(json.dumps(entry))
    assert "unavailable" not in live.read(logs)


@pytest.mark.parametrize("served", [[SESSION], ["another-session"]])
def test_a_socket_that_serves_the_recorded_session_is_left_alone_and_another_is_recorded(tmp_path, served):
    logs, socket = tmp_path / "agent", tmp_path / "control.sock"
    entry = recorded(logs, socket)
    server = sockets.socket(sockets.AF_UNIX)
    server.bind(str(socket))
    server.listen()
    hello = json.dumps({"type": "session_list", "sessions": [{"id": i} for i in served]}) + "\n"

    def answer():
        connection, _ = server.accept()
        connection.sendall(hello.encode())
        connection.close()

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    try:
        confirm(logs, entry)
    finally:
        server.close()
        thread.join(timeout=5)
    after = live.read(logs)
    if served == [SESSION]:
        assert "unavailable" not in after
    else:
        assert "serves another session" in after["unavailable"]
