# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for testing counterfactual agent
# runs where a recorded tool call fails as a person chose, for its clients. If
# your team needs expertise in turning agent failures into verified training
# data then you can procure our services by sending an email to
# info@swedishembedded.com.
"""An injected fault with the real Sven: a kept tool call is pinned, so Sven does not run it, the model reads the fault
as the call's own result, and the trajectory marks the result as pinned. Sven runs on its mock model."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from conftest import make_spec, make_task, write_specs

from splinter_harbor_worker.cli import main

TASK = "train/011-pinned"
# Whatever the model is asked, it answers in words.
MOCK = """\
responses:
  - match_type: default
    reply: "Recovered."
"""
MOCK_PATH = "agents/mock.yaml"
FAULT = "permission denied"


def sven_with_pins() -> Path:
    found = shutil.which("sven")
    assert found, "this test runs the real sven: put a build with `--pinned-results` on PATH"
    helped = subprocess.run([found, "--help"], capture_output=True, text=True, check=False).stdout
    assert "--pinned-results" in helped, f"{found} has no `--pinned-results`: put a newer build on PATH"
    return Path(found)


def kept_conversation() -> str:
    """A request and an action whose one call, which would touch a marker file, has its recorded result."""
    call = {"tool_call_id": "c1", "function_name": "shell", "arguments": {"shell_command": "touch /app/ran"}}
    return json.dumps({
        "schema_version": "ATIF-v1.7", "session_id": "kept", "agent": {"name": "sven", "version": "0"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Write the word expected into /app/answer.txt."},
            {"step_id": 2, "source": "agent", "message": "I will mark the file first.", "tool_calls": [call],
             "observation": {"results": [{"source_call_id": "c1", "content": "Exit: 0 | Duration: 0.0s"}]}},
        ]})


def test_a_pinned_call_is_not_run_the_model_reads_the_fault_and_the_trajectory_marks_it(
        tmp_path, local_images):
    sven = sven_with_pins()
    make_task(tmp_path, TASK)
    (tmp_path / MOCK_PATH).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / MOCK_PATH).write_text(MOCK)
    kept = kept_conversation()
    (tmp_path / "forks").mkdir()
    (tmp_path / "forks" / "t.json").write_text(kept)
    digest = lambda text: "sha256:" + hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
    spec = make_spec(
        TASK, agent="sven", args=["--model", "mock"], files=[{"path": MOCK_PATH, "digest": digest(MOCK)}],
        env={"SVEN_MOCK_RESPONSES": {"literal": f"/splinter/files/{MOCK_PATH}"}},
        agent_continuation={"trace": {"path": "forks/t.json", "digest": digest(kept)}, "prompt": "",
                            "pinned": [{"call_id": "c1", "content": FAULT, "is_error": True}]})
    spec["agent"]["live"] = False
    specs = write_specs(tmp_path / "specs.jsonl", [spec])
    code = main(["run", "--specs", str(specs), "--tasks", str(tmp_path), "--out", str(tmp_path / "out"),
                 "--image-cache", str(tmp_path / "cache"), "--sven-bin", str(sven)])
    assert code == 0
    (report_path,) = (tmp_path / "out" / "attempts").rglob("*.json")
    report = json.loads(report_path.read_text())
    trial = tmp_path / "out" / report["native_dir"]
    steps = json.loads((trial / "agent" / "trajectory.json").read_text())["steps"]
    (entry,) = [r for s in steps for r in (s.get("observation") or {}).get("results", [])
                if r.get("source_call_id") == "c1"]
    assert f"error: {FAULT}" in json.dumps(entry["content"])
    assert entry["extra"]["sven"]["pinned"] is True
    # The model went on from the fault and answered.
    assert (trial / "agent" / "stdout.txt").read_text().strip() == "Recovered."
