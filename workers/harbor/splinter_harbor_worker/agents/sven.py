# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for running a coding agent over
# many tasks with every model request accounted for, for its clients. If your
# team needs expertise in agent evaluation and training-data collection then
# you can procure our services by sending an email to info@swedishembedded.com.
"""Harbor adapter for Sven: the build under test runs headless inside the task sandbox.

The Sven binary is staged by the worker at ``/splinter/bin/sven`` (see ``agents.base``). Sven runs from the task
workspace with an isolated HOME holding the configuration that points it at the worker's gateway, the trial's gateway
token as its API key file, and the spec's own arguments. Its trace (ATIF ``trajectory.json``) and its own request log
(``requests.jsonl``) land in ``/logs/agent``, where the worker's evidence reads them. Unless the specification turns it
off, a headless conversation serves its session live on a control socket (``live.py``).
"""

from __future__ import annotations

import json

import yaml

from splinter_harbor_worker import live
from splinter_harbor_worker.agents.base import FILES_DIR, HOME, TOKEN_FILE, SplinterAgent, sandbox_args

TRACE = "/logs/agent/trajectory.json"
# Every model request as sent, so a fault can be replayed (`sven replay`).
REQUEST_LOG = "/logs/agent/requests.jsonl"
# Where a continuation's pinned results are staged, below HOME, for `--pinned-results`.
PINNED_FILE = ".splinter/pinned-results.json"


class SvenAgent(SplinterAgent):
    SUPPORTS_ATIF: bool = True
    BINARY = "sven"
    TRACE_PATH = TRACE

    @staticmethod
    def name() -> str:
        return "sven"

    def live_probe(self) -> str | None:
        # A build can serve a live session when its help names the control socket. `attach --help` does not tell:
        # a build without the command takes `attach` for the prompt and answers the help with success.
        return "--help 2>&1 | grep -q -- --control-socket"

    def live_unavailable(self) -> str | None:
        if self._settings.get("harness"):
            return "a harness run serves no live session"
        if self._human_guided:
            return "a played session is on a person's terminal already"
        if not self._live_supported:
            return "this sven cannot serve a live session (it has no `--control-socket`)"
        return None

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().removeprefix("sven ").strip()

    def home_files(self) -> dict[str, str]:
        settings = self._settings
        files = self._configuration_files()
        if settings.get("fork_pinned"):
            files[PINNED_FILE] = json.dumps(settings["fork_pinned"])
        return files

    def _configuration_files(self) -> dict[str, str]:
        settings = self._settings
        if not settings.get("gateway_url"):
            return {}  # the agent's own provider configuration, from its arguments
        # `agent.stream_idle_timeout_secs` stays inside the run's time budget: a local model can stay silent through
        # the prefill of a long prompt for longer than Sven's default, so only a stuck run should trip it.
        config = {
            "providers": {"gateway": {"name": settings.get("driver") or settings["protocol"], "base_url": f"{settings['gateway_url'].rstrip('/')}/v1",
                                      "api_key_file": TOKEN_FILE}},
            "model": {"provider": "gateway", "name": settings["model"]},
            "agent": {"stream_idle_timeout_secs": max(60, int(settings["timeout_sec"]) - 60)},
        }
        return {".config/sven/config.yaml": yaml.safe_dump(config, sort_keys=False)}

    def argv(self, instruction: str, run_timeout_sec: int) -> list[str]:
        settings = self._settings
        if settings.get("harness"):
            return self.harness_argv(instruction, run_timeout_sec)
        # A live run writes its trace under its session id, which Sven names the session after (``live.py``).
        trace = TRACE if self._live_session is None else f"{live.TRACE_DIR}/{self._live_session}.json"
        parts = [*self._command.split(), "--headless", "--output-format", "compact",
                 "--run-timeout", str(run_timeout_sec), "--output-trace", trace, "--record-requests", REQUEST_LOG]
        if self._live_session is not None:
            parts += ["--control-socket", f"{live.SANDBOX_DIR}/{live.SOCKET_NAME}"]
        if settings.get("system_prompt"):
            parts += ["--append-system-prompt", settings["system_prompt"]]
        parts += sandbox_args(settings.get("args", []), settings.get("files", []))
        if settings.get("fork_trace"):
            # A fork: the earlier conversation's tool calls run again in this sandbox, then the model goes on from
            # it, after the guidance turn when there is one (with none, sven adds an empty user turn itself).
            parts += ["--load-trace", f"{FILES_DIR}/{settings['fork_trace']}", "--rerun-toolcalls"]
            if settings.get("fork_pinned"):
                # An injected fault: the kept calls named here are not run, the fault is their result.
                parts += ["--pinned-results", f"{HOME}/{PINNED_FILE}"]
            if settings.get("fork_prompt"):
                parts.append(settings["fork_prompt"])
            return parts
        parts.append(instruction)
        return parts

    def harness_argv(self, instruction: str, run_timeout_sec: int) -> list[str]:
        """``sven harness run``: the spec's harness in place of the conversation, given the instruction as its ``task``
        input, on the trial's workspace, its model reached through the gateway with the trial's token file (the
        harness reads no sven configuration), suspended by its own timeout before the task's. Its ATIF trajectory
        lands where the conversation's would; it records no model requests of its own."""
        settings = self._settings
        parts = [*self._command.split(), "harness", "run", f"{FILES_DIR}/{settings['harness']}",
                 "--input", json.dumps({"task": instruction}), "--workspace", ".", "--approvals", "auto",
                 "--timeout", str(run_timeout_sec), "--trajectory", TRACE]
        if settings.get("gateway_url"):
            parts += ["--model", f"{settings['protocol']}/{settings['model']}",
                      "--model-endpoint", f"{settings['gateway_url'].rstrip('/')}/v1", "--api-key-file", TOKEN_FILE]
        parts += sandbox_args(settings.get("args", []), settings.get("files", []))
        parts.append("--json")
        return parts

    def interactive_argv(self, instruction: str | None, run_timeout_sec: int, continuing: bool) -> list[str]:
        """Sven's own terminal UI (``--interactive``): the instruction is the first message and the person types the
        rest; the turns they type are marked ``extra.sven.origin: human`` in the trace. Continuing a trial gives Sven
        its earlier trajectory as the trace to load and extend (``--trace``, the one persistence flag of the TUI), and
        sends no instruction: the conversation so far already holds it."""
        settings = self._settings
        parts = [*self._command.split(), "--interactive", "--run-timeout", str(run_timeout_sec),
                 *(["--trace", TRACE] if continuing else ["--output-trace", TRACE]), "--record-requests", REQUEST_LOG]
        if settings.get("system_prompt"):
            parts += ["--append-system-prompt", settings["system_prompt"]]
        parts += sandbox_args(settings.get("args", []), settings.get("files", []))
        if instruction is not None:
            parts.append(instruction)
        return parts
