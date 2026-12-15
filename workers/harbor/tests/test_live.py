# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for watching and correcting an
# autonomous agent while it works in its sandbox, for its clients. If your team
# needs expertise in supervising agent runs then you can procure our services by
# sending an email to info@swedishembedded.com.
"""Live attempts: Sven serves its session on a control socket the host reaches, recorded with the attempt before the
agent works, so a person follows it and corrects it through ``sven attach`` while it runs; the correction is in the
trajectory as the person's intervention. An attempt that cannot serve one says why, and an agent killed mid-attempt
leaves a report that says so (its exit code), never a success. Sven runs on its mock model."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path

from live_support import CORRECTION, TASK, attach, live_sven, load_report, mock_spec, start, wait_for


def test_a_person_follows_and_corrects_a_live_attempt_and_the_correction_is_in_its_trajectory(
        tmp_path, local_images):
    sven = live_sven()
    worker, codes, out = start(tmp_path, mock_spec(), {"sven": sven})
    try:
        # The live session is recorded with the attempt before the agent works, then served where the host reaches it.
        def served():
            for record in (out / "harbor").rglob("agent/live.json"):
                entry = json.loads(record.read_text())
                if "socket" in entry and Path(entry["socket"]).exists():
                    return entry, Path(entry["socket"])
            return None
        entry, socket = wait_for(served, "the attempt's live session")
        assert entry["slot"] == {"pass": "local", "task": TASK, "slot": 0} and entry["attempt"] == 0
        assert entry["identity"] == {"agent": "sven", "model": None, "sandbox": "proot", "image": None}
        assert entry["started_at"].endswith("Z")
        assert socket.name == "control.sock" and "unavailable" not in entry, entry
        assert len(entry["session_id"]) == 36

        follower = attach(sven, socket, "--events", stdout=subprocess.PIPE, text=True)
        hello = json.loads(follower.stdout.readline())
        assert hello["type"] == "session_list" and hello["sessions"][0]["id"] == entry["session_id"]

        person = attach(sven, socket, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        person.communicate(f"{CORRECTION}\n", timeout=30)
        assert person.returncode == 0, "detaching is a clean end"
        events = follower.stdout.read().splitlines()
        assert follower.wait(timeout=60) == 0
        assert any('"Steered"' in line and CORRECTION in line for line in events), events
        assert any('"completed"' in line for line in events)
    finally:
        worker.join(timeout=120)
    assert codes == [0]

    report = load_report(out)
    trial = out / report["native_dir"]
    assert report["live"] == {"session_id": entry["session_id"], "socket": str(socket), "interventions": 1}
    assert report["evidence"]["result"]["verifier_result"]["rewards"]["reward"] == 1, "the correction solved it"
    trajectory = json.loads((trial / "agent" / "trajectory.json").read_text())
    assert trajectory["session_id"] == entry["session_id"]
    (step,) = [s for s in trajectory["steps"] if s.get("message") == CORRECTION]
    assert step["source"] == "user" and step["extra"]["sven"]["origin"] == "human"
    assert step["extra"]["sven"]["intervention"]["source"] == "control-socket"
    assert not socket.parent.exists(), "the socket and its directory go with the trial"
    assert not list(trial.glob("agent/*-*-*-*-*.json")), "the trace has its usual name"


# A sven without a control socket: says its version, takes `attach` for a prompt as a build without the command does
# (its help, without the flag, and success), records its arguments and solves the task.
OLD_SVEN = r"""#!/bin/bash
if [ "$1" = "--version" ]; then echo "sven 0.0.0"; exit 0; fi
if [ "$1" = "--help" ] || [ "$2" = "--help" ]; then echo "Usage: sven [OPTIONS] [PROMPT]"; exit 0; fi
printf '%s\n' "$@" > /logs/agent/argv.txt
echo expected > /app/answer.txt
"""


def test_an_attempt_that_cannot_serve_a_live_session_says_why_and_runs_as_before(tmp_path, local_images):
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.write_text(OLD_SVEN)
    binary.chmod(0o755)
    worker, codes, out = start(tmp_path, mock_spec(), {"sven": binary})
    worker.join(timeout=120)
    assert codes == [0]
    report = load_report(out)
    assert "no `--control-socket`" in report["live"]["unavailable"] and "socket" not in report["live"], report["live"]
    argv = (out / report["native_dir"] / "agent" / "argv.txt").read_text().splitlines()
    assert "--control-socket" not in argv
    assert argv[argv.index("--output-trace") + 1] == "/logs/agent/trajectory.json"


def test_a_confined_attempt_without_an_open_network_runs_its_agent_without_a_live_session_and_says_why(
        tmp_path, local_images, confine):
    # The confined sandbox's socket filter refuses the agent every Unix socket, so a control socket would end the run
    # before it started: the agent runs without one, and the attempt says why.
    sven = live_sven()
    spec = mock_spec()
    spec["sandbox"] = {"provider": "confined", "network": "none"}
    worker, codes, out = start(tmp_path, spec, {"sven": sven, "confine": confine})
    worker.join(timeout=120)
    assert codes == [0]
    report = load_report(out)
    assert "socket" not in report["live"] and "confined" in report["live"]["unavailable"], report["live"]
    trajectory = json.loads((out / report["native_dir"] / "agent" / "trajectory.json").read_text())
    assert "startup_error" not in json.dumps(trajectory.get("final_metrics", {})), trajectory
    assert any(step.get("tool_calls") for step in trajectory["steps"]), "the agent worked"


def test_a_specification_that_turns_live_off_serves_no_session(tmp_path, local_images):
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.write_text(OLD_SVEN)
    binary.chmod(0o755)
    worker, codes, out = start(tmp_path, mock_spec(live=False), {"sven": binary})
    worker.join(timeout=120)
    assert codes == [0]
    report = load_report(out)
    assert report["live"] == {"unavailable": "the specification turned it off"}
    argv = (out / report["native_dir"] / "agent" / "argv.txt").read_text().splitlines()
    assert "--control-socket" not in argv


def descendants(root: int) -> set[int]:
    """The processes below `root` (this test's own), by their parents in /proc."""
    parents: dict[int, int] = {}
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                parents[int(proc.name)] = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
    found: set[int] = set()
    frontier = {root}
    while frontier:
        frontier = {pid for pid, parent in parents.items() if parent in frontier and pid not in found}
        found |= frontier
    return found


def own_agents() -> list[int]:
    """This test's agents serving a live session: sven started with a control socket, not a client attached to one."""
    agents = []
    for pid in descendants(os.getpid()):
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        sven = any(a.endswith(b"/sven") or a == b"sven" for a in argv)
        if sven and b"--control-socket" in argv and b"attach" not in argv:
            agents.append(pid)
    return agents


def test_an_agent_killed_mid_attempt_is_a_failed_attempt_with_why_never_a_success(tmp_path, local_images):
    sven = live_sven()
    worker, codes, out = start(tmp_path, mock_spec(), {"sven": sven})
    try:
        def serving():
            for record in (out / "harbor").rglob("agent/live.json"):
                entry = json.loads(record.read_text())
                if "socket" in entry and Path(entry["socket"]).exists() and (agents := own_agents()):
                    return entry, agents
            return None
        entry, agents = wait_for(serving, "the attempt's agent serving its session")
        for pid in agents:
            os.kill(pid, signal.SIGKILL)
    finally:
        worker.join(timeout=120)
    assert codes == [0], "the killed attempt still has its report"
    report = load_report(out)
    evidence = report["evidence"]
    assert evidence["agent_exit_code"] == 128 + signal.SIGKILL, "why the agent ended is reported"
    assert evidence["result"]["verifier_result"]["rewards"]["reward"] != 1, "never a success"
    assert report["live"]["session_id"] == entry["session_id"], "the attempt it served is the one reported"
