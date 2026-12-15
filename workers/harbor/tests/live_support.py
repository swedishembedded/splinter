# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for watching and correcting an
# autonomous agent while it works in its sandbox, for its clients. If your team
# needs expertise in supervising agent runs then you can procure our services by
# sending an email to info@swedishembedded.com.
"""What the live-attempt tests share: the task whose answer only a correction brings, sven's mock model that follows
it, and the helpers that start the worker on a specification, wait for the attempt's live session and attach to it."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from conftest import make_spec, make_task, write_specs

from splinter_harbor_worker.cli import main

TASK = "train/010-live"
CORRECTION = "correction: write the answer now"
# Sven's mock model, matched against the last user message: the task makes it wait in a command, the correction makes
# it write the answer, so only a corrected attempt passes the verifier.
MOCK = """\
responses:
  - match_type: starts_with
    pattern: "correction:"
    tool_calls:
      - id: tc-fix
        tool: shell
        args:
          shell_command: "echo expected > /app/answer.txt"
    after_tool_reply: "Corrected."
  - match_type: contains
    pattern: "expected"
    tool_calls:
      - id: tc-wait
        tool: shell
        args:
          shell_command: "sleep 4"
    after_tool_reply: "Waited."
  - match_type: default
    reply: "Nothing to do."
"""
MOCK_PATH = "agents/mock.yaml"


def live_sven() -> Path:
    found = shutil.which("sven")
    assert found, "this test runs the real sven: put a build with `sven attach` on PATH"
    assert "--control-socket" in subprocess.run([found, "--help"], capture_output=True, text=True, check=False).stdout, \
        f"{found} has no `--control-socket`: put a build with the control socket on PATH"
    return Path(found)


def mock_spec(live: bool = True) -> dict:
    digest = "sha256:" + hashlib.sha256(MOCK.encode()).hexdigest()
    spec = make_spec(TASK, agent="sven", args=["--model", "mock"], files=[{"path": MOCK_PATH, "digest": digest}],
                     env={"SVEN_MOCK_RESPONSES": {"literal": f"/splinter/files/{MOCK_PATH}"}})
    if not live:
        spec["agent"]["live"] = False
    return spec


def start(tmp_path: Path, spec: dict, tools: dict[str, Path], *, prepare: Callable[[Path, str], object] = make_task,
          extra: tuple[str, ...] = ()) -> tuple[threading.Thread, list[int], Path]:
    """The worker on ``spec`` in a thread: its exit codes and its output directory. ``prepare`` writes the task below
    ``tmp_path``; ``extra`` is more of the worker's command line."""
    prepare(tmp_path, TASK)
    (tmp_path / MOCK_PATH).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / MOCK_PATH).write_text(MOCK)
    specs = write_specs(tmp_path / "specs.jsonl", [spec])
    out = tmp_path / "out"
    named = [argument for flag, path in tools.items() for argument in (f"--{flag}-bin", str(path))]
    codes: list[int] = []
    worker = threading.Thread(target=lambda: codes.append(main(
        ["run", "--specs", str(specs), "--tasks", str(tmp_path), "--out", str(out), "--image-cache",
         str(tmp_path / "cache"), *named, *extra])))
    worker.start()
    return worker, codes, out


def wait_for(predicate, what: str, seconds: float = 60.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if (value := predicate()) is not None:
            return value
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


def attach(sven: Path, socket: Path, *args: str, **kwargs) -> subprocess.Popen:
    return subprocess.Popen([str(sven), "attach", str(socket), *args], **kwargs)


def load_report(out: Path) -> dict:
    (path,) = (out / "attempts").rglob("*.json")
    return json.loads(path.read_text())
