# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for testing agent execution
# backends against stub models and tiny tasks with no network, for its
# clients. If your team needs expertise in hermetic agent test harnesses then
# you can procure our services by sending an email to info@swedishembedded.com.
"""The model path end to end: a real agent (Sven) and a scripted one (a fake ``claude``) in the proot sandbox talk to a
stub model through the worker's gateway, and what the gateway logged reaches ``evidence.requests``. No secret of the
worker's reaches a file."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml
from conftest import make_spec, make_task, write_specs

from splinter_harbor_worker.agents.sven import SvenAgent
from splinter_harbor_worker.cli import main

TASK = "train/002-ask-model"
SECRET = "sk-test-upstream-credential"

# A stand-in for the claude executable: posts one Anthropic message to ANTHROPIC_BASE_URL with ANTHROPIC_API_KEY over a
# bash TCP socket (the image has no curl), writes what it was started with, and exits 0.
FAKE_CLAUDE = r"""#!/bin/bash
printf '%s\n' "$@" > /logs/agent/argv.txt
printf '%s' "$HOME" > /logs/agent/home.txt
env > /logs/agent/env.txt
for f in /splinter/files/*/*; do cat "$f" > /logs/agent/file.txt; done 2>/dev/null
host=${ANTHROPIC_BASE_URL#http://}; port=${host##*:}; host=${host%%:*}
body='{"model":"x","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
exec 3<>/dev/tcp/$host/$port
printf 'POST /v1/messages HTTP/1.1\r\nHost: %s\r\nx-api-key: %s\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: %s\r\n\r\n%s' \
  "$host" "$ANTHROPIC_API_KEY" "${#body}" "$body" >&3
cat <&3 > /logs/agent/reply.txt
echo expected > /app/answer.txt
"""


def run_one(tmp_path: Path, spec: dict, monkeypatch, local_images, env: dict[str, str] | None = None,
            files: dict[str, str] | None = None, tools: dict[str, Path] | None = None) -> tuple[int, Path]:
    """``tools`` names the agent executables the worker is told of (``--sven-bin`` and so on), by flag name."""
    make_task(tmp_path, TASK)
    for relative, text in (files or {}).items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(text)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    specs = write_specs(tmp_path / "specs.jsonl", [spec])
    named = [argument for flag, path in (tools or {}).items() for argument in (f"--{flag}-bin", str(path))]
    code = main(["run", "--specs", str(specs), "--tasks", str(tmp_path), "--out", str(tmp_path / "out"),
                 "--image-cache", str(tmp_path / "cache"), *named])
    return code, tmp_path / "out"


def key_file(tmp_path: Path, key: str = SECRET) -> Path:
    """The file holding an upstream credential, as Splinter writes one: private to its owner."""
    path = tmp_path / "keys" / "upstream.key"
    path.parent.mkdir(exist_ok=True)
    path.write_text(key + "\n")
    path.chmod(0o600)
    return path


def load_report(out: Path) -> dict:
    (path,) = (out / "attempts").rglob("*.json")
    return json.loads(path.read_text())


def fake_claude(tmp_path: Path) -> Path:
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE_CLAUDE)
    path.chmod(0o755)
    return path


def model(stub, token_file: Path | None, **fields) -> dict:
    return {"connection": "stub", "model": "stub-model", "protocol": "anthropic", "url": stub.base_url,
            **({"token_file": str(token_file)} if token_file else {}), **fields}


def test_claude_requests_reach_evidence_through_the_gateway(tmp_path, monkeypatch, local_images, stub_model, validator):
    binary = fake_claude(tmp_path)
    spec = make_spec(TASK, agent="claude-code", args=["--verbose"], model=model(stub_model, key_file(tmp_path)))
    code, out = run_one(tmp_path, spec, monkeypatch, local_images,
                        tools={"claude": binary})
    assert code == 0
    report = load_report(out)
    validator.validate(report)
    assert report["evidence"]["requests"] == [
        {"status": 200, "error": None, "prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}]
    assert report["usage"] == {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4, "cost_usd": None}
    assert report["evidence"]["result"]["verifier_result"]["rewards"] == {"reward": 1.0}
    (post,) = stub_model.posts()
    # the upstream saw the upstream credential and the real model; the agent never held either
    assert post.headers["x-api-key"] == SECRET and post.body["model"] == "stub-model"
    assert post.headers["accept-encoding"] == "identity"
    trial = out / report["native_dir"].removeprefix("")
    assert SECRET not in "".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())
    assert (trial / "agent" / "argv.txt").read_text().splitlines()[:3] == [
        "--verbose", "-p", "Write the word expected into /app/answer.txt."]
    assert (trial / "agent" / "home.txt").read_text() == "/tmp/splinter-agent-home"


def test_an_upstream_500_is_recorded_with_a_printable_error(tmp_path, monkeypatch, local_images, stub_model):
    stub_model.fail_with = 500
    binary = fake_claude(tmp_path)
    spec = make_spec(TASK, agent="claude-code", model=model(stub_model, key_file(tmp_path)))
    code, out = run_one(tmp_path, spec, monkeypatch, local_images,
                        tools={"claude": binary})
    assert code == 0  # a model error is still a report
    (request,) = load_report(out)["evidence"]["requests"]
    assert request["status"] == 500
    assert request["error"] == "overloaded [31m retry later"
    assert request["error"].isprintable()


def test_a_key_protected_endpoint_is_reached_with_the_credential_file_and_no_environment_variable(
        tmp_path, monkeypatch, local_images, stub_model, validator):
    stub_model.require_key = SECRET  # an endpoint started with an API key file
    binary = fake_claude(tmp_path)
    spec = make_spec(TASK, agent="claude-code", model=model(stub_model, key_file(tmp_path)))
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"claude": binary})
    assert code == 0
    report = load_report(out)
    validator.validate(report)
    assert [r["status"] for r in report["evidence"]["requests"]] == [200]
    (post,) = stub_model.posts()
    assert post.headers["x-api-key"] == SECRET
    assert SECRET not in "".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())


def test_a_model_named_without_a_credential_is_asked_without_one(tmp_path, monkeypatch, local_images, stub_model):
    stub_model.require_key = SECRET
    binary = fake_claude(tmp_path)
    spec = make_spec(TASK, agent="claude-code", model=model(stub_model, None))
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"claude": binary})
    assert code == 0  # a refused request is still a report
    assert [r["status"] for r in load_report(out)["evidence"]["requests"]] == [401]


def test_sven_runs_headless_against_a_stub_model_and_its_trace_is_read(tmp_path, monkeypatch, local_images, stub_model,
                                                                        validator):
    assert shutil.which("sven"), "this test runs the real sven: put it on PATH (or pass --sven-bin)"
    spec = make_spec(TASK, agent="sven", model=model(stub_model, key_file(tmp_path), protocol="openai"))
    code, out = run_one(tmp_path, spec, monkeypatch, local_images)
    assert code == 0
    report = load_report(out)
    validator.validate(report)
    statuses = [r["status"] for r in report["evidence"]["requests"]]
    assert statuses and set(statuses) == {200}, report["evidence"]["requests"]
    assert report["agent_version"]
    trial = out / report["native_dir"]
    assert (trial / "agent" / "trajectory.json").is_file(), (trial / "agent" / "stderr.txt").read_text()
    assert report["trace"] == report["native_dir"] + "/agent/trajectory.json"
    # The captured trace is ATIF by Harbor's own validator, not only by Splinter's reading of it.
    from harbor.utils.trajectory_validator import TrajectoryValidator
    atif = TrajectoryValidator()
    assert atif.validate(trial / "agent" / "trajectory.json"), atif.get_errors()
    assert report["evidence"]["turns"] >= 1
    assert all(p.headers.get("authorization") == f"Bearer {SECRET}" for p in stub_model.posts())


def test_arguments_files_prompt_and_environment_reach_the_agent_as_the_spec_says(tmp_path, monkeypatch, local_images,
                                                                              stub_model):
    binary = fake_claude(tmp_path)
    config = "model: tiny\n"
    digest = "sha256:" + hashlib.sha256(config.encode()).hexdigest()
    prompt = {"path": "prompts/p.md", "digest": "sha256:" + hashlib.sha256(b"Be brief.\n").hexdigest()}
    spec = make_spec(
        TASK, agent="claude-code", model=model(stub_model, key_file(tmp_path)),
        args=["--settings", "agents/a.yaml", "--flag=with space", "$(touch /app/pwned)"],
        files=[{"path": "agents/a.yaml", "digest": digest}], system_prompt=prompt,
        env={"PLAIN": {"literal": "literal-value"}, "FROM_WORKER": {"from_env": "WORKER_ONLY_VALUE"}})
    code, out = run_one(tmp_path, spec, monkeypatch, local_images,
                        env={"WORKER_ONLY_VALUE": "value-from-the-worker-environment"}, tools={"claude": binary},
                        files={"agents/a.yaml": config, "prompts/p.md": "Be brief.\n"})
    assert code == 0
    report = load_report(out)
    trial = out / report["native_dir"]
    argv = (trial / "agent" / "argv.txt").read_text().splitlines()
    assert argv[:4] == ["--settings", "/splinter/files/agents/a.yaml", "--flag=with space", "$(touch /app/pwned)"]
    assert argv[4:7] == ["--append-system-prompt", "Be brief.", ""]  # the prompt text, newline kept, as one argument
    assert (trial / "agent" / "file.txt").read_text() == config
    environment = dict(line.split("=", 1) for line in (trial / "agent" / "env.txt").read_text().splitlines() if "=" in line)
    assert environment["PLAIN"] == "literal-value" and environment["FROM_WORKER"] == "value-from-the-worker-environment"
    assert "WORKER_ONLY_VALUE" not in environment and SECRET not in environment.values()  # nothing else of the worker's
    assert not (tmp_path / "pwned").exists()
    # a from_env value is resolved when the trial starts and never written to a file the worker keeps
    written = [p for p in (out / "harbor").rglob("*.json") if p.is_file()]
    assert all("value-from-the-worker-environment" not in p.read_text() for p in written)


# A stand-in for the sven executable run as a harness: says its version, writes what it was started with and the
# harness file it was handed, and solves the task, as a harness run that completed would.
FAKE_SVEN = r"""#!/bin/bash
if [ "$1" = "--version" ]; then echo "sven 0.0.0"; exit 0; fi
printf '%s\n' "$@" > /logs/agent/argv.txt
cat "$3" > /logs/agent/harness.txt
echo expected > /app/answer.txt
"""


def test_a_harness_runs_in_place_of_the_agents_conversation_given_the_task(tmp_path, monkeypatch, local_images,
                                                                            stub_model):
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.write_text(FAKE_SVEN)
    binary.chmod(0o755)
    harness = "api_version: '2'\nname: attempt\n"
    ref = {"path": "harnesses/a.yaml", "digest": "sha256:" + hashlib.sha256(harness.encode()).hexdigest()}
    spec = make_spec(TASK, agent="sven", model=model(stub_model, key_file(tmp_path), protocol="openai"), agent_harness=ref)
    code, out = run_one(tmp_path, spec, monkeypatch, local_images,
                        tools={"sven": binary},
                        files={"harnesses/a.yaml": harness})
    assert code == 0
    trial = out / load_report(out)["native_dir"]
    argv = (trial / "agent" / "argv.txt").read_text().splitlines()
    assert argv[:3] == ["harness", "run", "/splinter/files/harnesses/a.yaml"]
    assert (trial / "agent" / "harness.txt").read_text() == harness
    options = dict(zip(argv[3::2], argv[4::2]))
    assert json.loads(options["--input"]) == {"task": (tmp_path / "tasks" / TASK / "instruction.md").read_text()}
    assert options["--model"] == "openai/stub-model"
    assert options["--model-endpoint"].endswith("/v1")
    assert options["--approvals"] == "auto"
    assert options["--trajectory"] == "/logs/agent/trajectory.json"
    assert options["--api-key-file"] == "/tmp/splinter-agent-home/gateway-token"
    assert SECRET not in "\n".join(argv)


# A stand-in for sven continuing a conversation: says its version, writes what it was started with and the
# conversation it was handed, and solves the task.
FAKE_SVEN_FORK = r"""#!/bin/bash
if [ "$1" = "--version" ]; then echo "sven 0.0.0"; exit 0; fi
printf '%s\n' "$@" > /logs/agent/argv.txt
while [ $# -gt 0 ]; do [ "$1" = "--load-trace" ] && cat "$2" > /logs/agent/continued.json; [ "$1" = "--pinned-results" ] && cat "$2" > /logs/agent/pinned.json; shift; done
echo expected > /app/answer.txt
"""

# The same, and it leaves the trajectory given as WHOLE: the conversation it was handed and what it added.
FAKE_SVEN_FORK_TRACE = r"""#!/bin/bash
if [ "$1" = "--version" ]; then echo "sven 0.0.0"; exit 0; fi
while [ $# -gt 0 ]; do [ "$1" = "--output-trace" ] && out=$2; shift; done
cat > "$out" <<'WHOLE_EOF'
WHOLE
WHOLE_EOF
echo expected > /app/answer.txt
"""


def test_a_continued_conversation_is_loaded_its_calls_rerun_and_the_guidance_is_the_prompt(
        tmp_path, monkeypatch, local_images, stub_model):
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.write_text(FAKE_SVEN_FORK)
    binary.chmod(0o755)
    kept = '{"schema_version": "ATIF-v1.4", "steps": []}'
    trace = {"path": "forks/t.json", "digest": "sha256:" + hashlib.sha256(kept.encode()).hexdigest()}
    spec = make_spec(TASK, agent="sven", model=model(stub_model, key_file(tmp_path), protocol="openai"),
                     agent_continuation={"trace": trace, "prompt": "Check the file before you finish."})
    code, out = run_one(tmp_path, spec, monkeypatch, local_images,
                        tools={"sven": binary},
                        files={"forks/t.json": kept})
    assert code == 0
    trial = out / load_report(out)["native_dir"]
    argv = (trial / "agent" / "argv.txt").read_text().splitlines()
    at = argv.index("--load-trace")
    assert argv[at + 1] == "/splinter/files/forks/t.json" and argv[at + 2] == "--rerun-toolcalls"
    assert argv[-1] == "Check the file before you finish."
    instruction = (tmp_path / "tasks" / TASK / "instruction.md").read_text()
    assert instruction.strip() not in "\n".join(argv), "a continuation is not given the task afresh"
    assert (trial / "agent" / "continued.json").read_text() == kept


def test_a_continuation_that_pins_results_stages_them_and_names_the_file_to_sven(
        tmp_path, monkeypatch, local_images, stub_model):
    """An injected fault is the result of a kept call, not a turn the agent is told of: the worker writes the pins the
    continuation names where the agent reads them and passes the file with ``--pinned-results``, after the flag that
    makes the kept calls run again."""
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.write_text(FAKE_SVEN_FORK)
    binary.chmod(0o755)
    kept = '{"schema_version": "ATIF-v1.4", "steps": []}'
    trace = {"path": "forks/t.json", "digest": "sha256:" + hashlib.sha256(kept.encode()).hexdigest()}
    pins = [{"call_id": "c1", "content": "permission denied", "is_error": True}]
    spec = make_spec(TASK, agent="sven", model=model(stub_model, key_file(tmp_path), protocol="openai"),
                     agent_continuation={"trace": trace, "prompt": "", "pinned": pins})
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"sven": binary}, files={"forks/t.json": kept})
    assert code == 0
    trial = out / load_report(out)["native_dir"]
    argv = (trial / "agent" / "argv.txt").read_text().splitlines()
    assert argv.index("--pinned-results") > argv.index("--rerun-toolcalls")
    assert json.loads((trial / "agent" / "pinned.json").read_text()) == pins
    assert SECRET not in "\n".join(argv)


def test_a_continuation_without_pins_passes_no_pinned_results_flag(tmp_path, monkeypatch, local_images, stub_model):
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.write_text(FAKE_SVEN_FORK)
    binary.chmod(0o755)
    kept = '{"schema_version": "ATIF-v1.4", "steps": []}'
    trace = {"path": "forks/t.json", "digest": "sha256:" + hashlib.sha256(kept.encode()).hexdigest()}
    spec = make_spec(TASK, agent="sven", model=model(stub_model, key_file(tmp_path), protocol="openai"),
                     agent_continuation={"trace": trace, "prompt": "Check the file."})
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"sven": binary}, files={"forks/t.json": kept})
    assert code == 0
    argv = (out / load_report(out)["native_dir"] / "agent" / "argv.txt").read_text().splitlines()
    assert "--pinned-results" not in argv


def test_the_steps_a_continuation_was_handed_are_marked_as_copied_context(tmp_path, monkeypatch, local_images, stub_model):
    """Sven writes a continued conversation back whole, the steps it was handed like its own. They were answered in another
    trial, so the worker marks them (ATIF ``is_copied_context``): a projection then reads them as context, never as actions
    of this trial, whose request log holds no request they answered."""
    binary = tmp_path / "bin" / "sven"
    binary.parent.mkdir()
    binary.touch(mode=0o755)
    call = {"tool_call_id": "c1", "function_name": "shell", "arguments": {"shell_command": "false"}}
    handed = [{"step_id": 1, "source": "user", "message": "Do it."},
              {"step_id": 2, "source": "agent", "message": "", "tool_calls": [call],
               "observation": {"results": [{"source_call_id": "c1", "content": "Exit: 1 | Duration: 0.0s"}]}}]
    kept = json.dumps({"schema_version": "ATIF-v1.7", "steps": handed})
    # The calls ran again, so an observation may differ; what the model said and called does not.
    rerun = [handed[0], {**handed[1], "observation": {"results": [{"source_call_id": "c1", "content": "Exit: 1 | Duration: 0.1s"}]}}]
    whole = {"schema_version": "ATIF-v1.7", "steps": [
        *rerun, {"step_id": 3, "source": "user", "message": "Check the file before you finish."},
        {"step_id": 4, "source": "agent", "message": "Done."}]}
    binary.write_text(FAKE_SVEN_FORK_TRACE.replace("WHOLE", json.dumps(whole)))
    trace = {"path": "forks/t.json", "digest": "sha256:" + hashlib.sha256(kept.encode()).hexdigest()}
    spec = make_spec(TASK, agent="sven", model=model(stub_model, key_file(tmp_path), protocol="openai"),
                     agent_continuation={"trace": trace, "prompt": "Check the file before you finish."})
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"sven": binary}, files={"forks/t.json": kept})
    assert code == 0
    steps = json.loads((out / load_report(out)["native_dir"] / "agent" / "trajectory.json").read_text())["steps"]
    assert [step.get("is_copied_context") for step in steps] == [None, True, None, None]


# A stand-in for the codex executable: reads the provider its configuration names (CODEX_HOME/config.toml) and posts
# one Responses request to it with the key the provider's env_key names, then exits 0.
FAKE_CODEX = r"""#!/bin/bash
[ "$1" = --version ] && { echo "codex-cli 0.0.1"; exit 0; }
printf '%s\n' "$@" > /logs/agent/argv.txt
cp "$CODEX_HOME/config.toml" /logs/agent/config.toml
cp "$CODEX_HOME/AGENTS.md" /logs/agent/agents.md 2>/dev/null
while IFS= read -r line; do  # the image has no sed
  case $line in base_url\ =\ *) base=${line#*\"}; base=${base%\"};; env_key\ =\ *) key_var=${line#*\"}; key_var=${key_var%\"};; esac
done < "$CODEX_HOME/config.toml"
host=${base#http://}; host=${host%%/*}; port=${host##*:}; host=${host%%:*}
body='{"model":"x","input":"hi"}'
exec 3<>/dev/tcp/$host/$port
printf 'POST /v1/responses HTTP/1.1\r\nHost: %s\r\nauthorization: Bearer %s\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: %s\r\n\r\n%s' \
  "$host" "${!key_var}" "${#body}" "$body" >&3
cat <&3 > /logs/agent/reply.txt
echo expected > /app/answer.txt
"""


def test_codex_speaks_the_responses_protocol_through_the_gateway(tmp_path, monkeypatch, local_images, stub_model,
                                                                 validator):
    path = tmp_path / "bin" / "codex"
    path.parent.mkdir()
    path.write_text(FAKE_CODEX)
    path.chmod(0o755)
    prompt = {"path": "prompts/p.md", "digest": "sha256:" + hashlib.sha256(b"Be brief.\n").hexdigest()}
    spec = make_spec(TASK, agent="codex", args=["--ephemeral"], system_prompt=prompt,
                     model=model(stub_model, key_file(tmp_path), protocol="openai"))
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"codex": path},
                        files={"prompts/p.md": "Be brief.\n"})
    assert code == 0
    report = load_report(out)
    validator.validate(report)
    assert report["agent_version"] == "0.0.1"
    assert report["evidence"]["requests"] == [
        {"status": 200, "error": None, "prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}]
    assert report["evidence"]["result"]["verifier_result"]["rewards"] == {"reward": 1.0}
    (post,) = stub_model.posts()
    assert post.path.endswith("/responses")
    assert post.headers["authorization"] == f"Bearer {SECRET}" and post.body["model"] == "stub-model"
    assert SECRET not in "".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())
    agent = out / report["native_dir"] / "agent"
    argv = (agent / "argv.txt").read_text().rstrip("\n").splitlines()  # the instruction ends in a newline
    assert argv[0] == "exec" and argv[-1] == "Write the word expected into /app/answer.txt."
    assert {"--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--ephemeral"} <= set(argv)
    config = (agent / "config.toml").read_text()
    assert 'wire_api = "responses"' in config and 'model = "stub-model"' in config
    assert (agent / "agents.md").read_text() == "Be brief.\n"


# The stand-in claude, which also tries the model server directly, past the gateway, and reads a file of the host
# outside the sandbox (a credential in the invoking user's home): the confinement must stop both.
FAKE_CLAUDE_BYPASS = FAKE_CLAUDE.replace(
    "echo expected > /app/answer.txt",
    "direct=${DIRECT#http://}; direct=${direct%%/*}\n"
    "if (exec 4<>/dev/tcp/${direct%%:*}/${direct##*:}) 2>/dev/null; then echo reached > /logs/agent/direct.txt;"
    " else echo refused > /logs/agent/direct.txt; fi\n"
    "secret=refused\n"
    "for path in \"$HOST_FILE\" \"/proc/1/root$HOST_FILE\" \"/proc/$PPID/root$HOST_FILE\"; do\n"
    "  if (exec 5<\"$path\") 2>/dev/null; then secret=\"read $path\"; fi\n"
    "done\n"
    "echo \"$secret\" > /logs/agent/secret.txt\n"
    "echo expected > /app/answer.txt",
)


def test_a_confined_agent_reaches_its_model_only_through_the_gateway(tmp_path, monkeypatch, local_images, stub_model,
                                                                     validator, confine):
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE_CLAUDE_BYPASS)
    path.chmod(0o755)
    secret = tmp_path / "home" / ".config" / "sven" / "remote.yaml"
    secret.parent.mkdir(parents=True)
    secret.write_text("token: host-only-secret\n")
    spec = make_spec(TASK, agent="claude-code", provider="confined", network="model-gateway-only",
                     model=model(stub_model, key_file(tmp_path)), env={"DIRECT": {"literal": stub_model.base_url},
                                                   "HOST_FILE": {"literal": str(secret)}})
    code, out = run_one(tmp_path, spec, monkeypatch, local_images,
                        tools={"claude": path, "confine": confine})
    assert code == 0
    report = load_report(out)
    validator.validate(report)
    from splinter_harbor_worker.sandbox.confined import GUARANTEES
    assert report["sandbox"] == {"provider": "confined", "guarantees": list(GUARANTEES)}
    assert "filesystem-reads" in GUARANTEES
    assert [r["status"] for r in report["evidence"]["requests"]] == [200], "the gateway is reachable"
    assert report["evidence"]["result"]["verifier_result"]["rewards"] == {"reward": 1.0}
    agent = out / report["native_dir"] / "agent"
    assert (agent / "direct.txt").read_text().strip() == "refused", "the model server is not, past the gateway"
    assert (agent / "secret.txt").read_text().strip() == "refused", "nor a file of the host outside the sandbox"


def test_auto_runs_a_trial_on_the_strongest_sandbox_a_daemonless_host_has_and_records_it(
        tmp_path, monkeypatch, local_images, validator, confine):
    from splinter_harbor_worker.host import HostTools
    from splinter_harbor_worker.sandbox import choice
    from splinter_harbor_worker.spec import SandboxSpec

    # The toy image is in the local image cache, not in a Docker daemon: this is a host without one.
    host = HostTools(confine=confine)
    available = {**choice.probe(host), "docker": "no reachable Docker daemon"}
    monkeypatch.setattr(choice, "probe", lambda _host: available)
    spec = make_spec(TASK, provider="auto", network="none")
    expected = choice.choose(SandboxSpec(provider="auto", network="none"), tools=host)
    assert expected in ("userns", "confined"), expected
    code, out = run_one(tmp_path, spec, monkeypatch, local_images, tools={"confine": confine})
    assert code == 0
    report = load_report(out)
    validator.validate(report)
    assert report["sandbox"] == {"provider": expected, "guarantees": list(choice.GUARANTEES[expected])}
    assert report["evidence"]["result"]["verifier_result"]["rewards"] == {"reward": 1.0}


def test_specifications_kept_in_the_output_directory_are_run_and_run_again(tmp_path, monkeypatch, local_images,
                                                                           confine):
    # The factory writes its specifications into the job's own output directory, where the worker keeps its copy,
    # resolved: the copy of a rerun is the resolution of the same input.
    from splinter_harbor_worker.host import HostTools
    from splinter_harbor_worker.sandbox import choice

    available = {**choice.probe(HostTools(confine=confine)), "docker": "no reachable Docker daemon"}
    monkeypatch.setattr(choice, "probe", lambda _host: available)
    make_task(tmp_path, TASK)
    out = tmp_path / "out"
    out.mkdir()
    specs = write_specs(out / "specs.jsonl", [make_spec(TASK, provider="auto", network="none")])
    argv = ["run", "--specs", str(specs), "--tasks", str(tmp_path), "--out", str(out),
            "--image-cache", str(tmp_path / "cache"), "--confine-bin", str(confine)]
    assert main(argv) == 0
    assert main(argv) == 0, "a rerun of the kept, resolved specifications"


def test_a_model_bound_with_a_driver_is_reached_through_that_driver() -> None:
    # A brain server is reached through sven's brain driver, which honours a request's seed and reads the policy trace
    # an online run trains on; any other model through its protocol's driver.
    agent = SvenAgent.__new__(SvenAgent)
    agent._settings = {"gateway_url": "http://127.0.0.1:1", "protocol": "openai", "driver": "brain", "model": "m",
                       "timeout_sec": 300}
    config = yaml.safe_load(agent.home_files()[".config/sven/config.yaml"])
    assert config["providers"]["gateway"]["name"] == "brain"
    agent._settings["driver"] = None
    config = yaml.safe_load(agent.home_files()[".config/sven/config.yaml"])
    assert config["providers"]["gateway"]["name"] == "openai"
