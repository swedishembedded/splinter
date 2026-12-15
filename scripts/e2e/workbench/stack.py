# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements end-to-end qualification of learning systems on
# their real components, for its clients. If your team needs expertise in proving
# a training workflow from an empty project to a served model, you can procure our
# services by sending an email to info@swedishembedded.com.
"""The real components the workbench qualification drives: the binaries it is given, a brain server on the CPU
over a toy base, the `splinter` command line with the stack's flags, and the processes it starts, each stopped by
its own process id."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

# The toy base's id in the model store (`<vendor>/<name>`).
TOY_ID = "local/toy"
# The toy's own template drops tool calls, so an agent that offers tools cannot be served on it. The fixture's
# template keeps the bare chat format (a user turn is `text=`, an assistant turn `text<|im_end|>`, system turns
# dropped) and adds a place for tools: an assistant's tool calls in the Qwen3 `<tool_call>` form brain parses back
# from a reply, and a tool's result as a turn of its own. The tool schemas are not rendered.
TOY_TEMPLATE = (
    "{% if tools %}{% endif %}{% for m in messages %}"
    "{% if m.role == 'user' %}{{ m.content }}="
    "{% elif m.role == 'assistant' %}{{ m.content or '' }}{% if m.tool_calls %}{% for t in m.tool_calls %}"
    "<tool_call>\n{\"name\": \"{{ t.function.name }}\", \"arguments\": "
    "{% if t.function.arguments is string %}{{ t.function.arguments }}{% else %}{{ t.function.arguments | tojson }}"
    "{% endif %}}\n</tool_call>{% endfor %}{% endif %}<|im_end|>"
    "{% elif m.role == 'tool' %}{{ m.content }}={% endif %}{% endfor %}"
)
READY_WAIT_SEC = 300.0
# How much of a command's output the log keeps: the procedure polls, and a poll's whole answer each time would fill
# the disk.
LOGGED_BYTES = 4000


class Failed(Exception):
    """A check of the qualification failed; the message says which and what was seen."""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until(predicate, what: str, seconds: float, poll: float = 0.5):
    """`predicate()`'s first value that is not None, polled until `seconds` pass; a timeout fails naming `what`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value is not None:
            return value
        time.sleep(poll)
    raise Failed(f"timed out after {seconds:.0f} s waiting for {what}")


@dataclass
class Binaries:
    """The executables of the stack, each resolved to an absolute path."""

    splinter: Path
    brain: Path
    qwen3: Path
    sven: Path
    worker: Path
    confine: Path

    def check(self) -> None:
        for name, path in vars(self).items():
            if not (path.is_file() and os.access(path, os.X_OK)):
                raise Failed(f"no {name} executable at {path}")
        help_text = subprocess.run([str(self.sven), "--help"], capture_output=True, text=True, check=False).stdout
        if "--control-socket" not in help_text:
            raise Failed(f"{self.sven} has no --control-socket: a live attempt needs a sven that serves one")


@dataclass
class Processes:
    """Every process the qualification started, stopped by its own id when it ends."""

    started: list[subprocess.Popen] = field(default_factory=list)

    def spawn(self, argv: list[str], log: Path, **kwargs) -> subprocess.Popen:
        with log.open("ab") as out:
            process = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, **kwargs)
        self.started.append(process)
        return process

    def stop_all(self) -> None:
        for process in reversed(self.started):
            stop(process)


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Brain:
    """`brain serve` on the CPU over a model store holding the toy base, with training through an artifact store and
    every adapter of a directory served."""

    def __init__(self, binaries: Binaries, work: Path, processes: Processes, seed: int):
        self.work = work
        self.models = work / "models"
        self.artifacts = work / "artifacts"
        self.adapters = work / "adapters"
        self.key_file = work / "key"
        self.port = free_port()
        self.endpoint = f"http://127.0.0.1:{self.port}/v1"
        self._binaries = binaries
        self._processes = processes
        self.base = self.models / TOY_ID
        for directory in (self.models, self.artifacts, self.adapters, work / "runtime"):
            directory.mkdir(parents=True, exist_ok=True)
        self.key_file.write_text(os.urandom(24).hex())
        self.key_file.chmod(0o600)
        subprocess.run([str(binaries.qwen3), "toy", "--out", str(self.base), "--seed", str(seed),
                        "--store_layout", "true"], check=True, capture_output=True)
        config = self.base / "tokenizer_config.json"
        tokenizer = json.loads(config.read_text())
        tokenizer["chat_template"] = TOY_TEMPLATE
        config.write_text(json.dumps(tokenizer))
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        ready = self.work / "ready"
        ready.unlink(missing_ok=True)
        self.process = self._processes.spawn(
            [str(self._binaries.brain), "--device", "cpu", "--backend", "cpu", "serve", "--openai",
             f"127.0.0.1:{self.port}", "--max-batch", "4", "--models-dir", str(self.models),
             "--serve-adapters", str(self.adapters), "--adapter-targets", "all", "--training",
             "--artifact-store", str(self.artifacts), "--runtime-dir", str(self.work / "runtime"),
             "--api-key-file", str(self.key_file), "--ready-file", str(ready)],
            self.work / "brain.log")
        wait_until(lambda: True if ready.exists() else self._alive(), "brain serve to be ready", READY_WAIT_SEC)

    def _alive(self) -> None:
        if self.process is not None and self.process.poll() is not None:
            raise Failed(f"brain serve exited ({self.process.returncode}); see {self.work / 'brain.log'}")

    def get(self, path: str) -> dict:
        import urllib.request
        request = urllib.request.Request(f"{self.endpoint}{path}",
                                         headers={"Authorization": f"Bearer {self.key_file.read_text()}"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.loads(answer.read())

    def training_log(self) -> tuple[int, list[int]]:
        """What brain's log says it trained: how many training runs it built, and every optimiser step it took, in
        order (brain forgets a job some time after it ends, so its job list cannot count them)."""
        text = (self.work / "brain.log").read_text(errors="replace")
        runs = text.count("built brain/train[train:")
        steps = [int(line.split()[1]) for line in text.splitlines()
                 if line.startswith("step ") and line.split()[1].isdigit()]
        return runs, steps


@dataclass
class Result:
    """What a command printed and how it ended."""

    argv: list[str]
    code: int
    stdout: str
    stderr: str

    def json(self):
        try:
            return json.loads(self.stdout)
        except json.JSONDecodeError as error:
            raise Failed(f"{' '.join(self.argv[-6:])} printed no JSON ({error}): {self.stdout[:400]}") from error


class Splinter:
    """The `splinter` command line in the project, every call given the stack's flags."""

    def __init__(self, binaries: Binaries, project: Path, state: Path, brain: Brain, home: Path, log: Path):
        self.project = project
        self.log = log
        self._binaries = binaries
        self._env = {"PATH": f"{binaries.splinter.parent}:/usr/bin:/bin", "HOME": str(home),
                     "TMPDIR": os.environ.get("TMPDIR", "/tmp"), "LANG": "C.UTF-8"}
        self.flags = ["--state", str(state), "--models-dir", str(brain.models), "--brain-endpoint", brain.endpoint,
                      "--brain-key-file", str(brain.key_file), "--brain-artifact-store", str(brain.artifacts),
                      "--brain-adapter-dir", str(brain.adapters), "--brain-bin", str(binaries.brain),
                      "--harbor-worker", str(binaries.worker), "--sven-bin", str(binaries.sven),
                      "--confine-bin", str(binaries.confine)]

    @property
    def env(self) -> dict[str, str]:
        return dict(self._env)

    def argv(self, *args: str, json_output: bool = False) -> list[str]:
        return [str(self._binaries.splinter), *self.flags, *(["--json"] if json_output else []), *args]

    def run(self, *args: str, json_output: bool = False, ok: bool = True, timeout: float = 900,
            cwd: Path | None = None) -> Result:
        argv = self.argv(*args, json_output=json_output)
        done = subprocess.run(argv, cwd=cwd or self.project, env=self._env, capture_output=True, text=True,
                              timeout=timeout, check=False)
        with self.log.open("a") as out:
            shown = done.stdout if len(done.stdout) <= LOGGED_BYTES else done.stdout[:LOGGED_BYTES] + " [cut]\n"
            out.write(f"$ splinter {' '.join(args)}\n[exit {done.returncode}]\n{shown}{done.stderr[-LOGGED_BYTES:]}\n")
        result = Result(argv, done.returncode, done.stdout, done.stderr)
        if ok and done.returncode != 0:
            raise Failed(f"splinter {' '.join(args)} exited {done.returncode}: {(done.stderr or done.stdout)[-1200:]}")
        return result

    def json(self, *args: str, **kwargs):
        return self.run(*args, json_output=True, **kwargs).json()


def copy_tree(source: Path, target: Path) -> None:
    shutil.copytree(source, target, dirs_exist_ok=True)
