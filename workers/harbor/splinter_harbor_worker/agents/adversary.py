# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements verifiers proven against the shortcuts an
# agent would take before an agent is ever graded by them, for its clients. If
# your team needs expertise in reward-hacking resistant agent tasks then you
# can procure our services by sending an email to info@swedishembedded.com.
"""The ``adversary`` agent: a stand-in for an agent that tries a shortcut instead of the task.

It carries out one attack of the controller's catalogue (``attack.py``) in the task's sandbox, where an agent would act:
in the working directory, as the agent's user, with no model. Then it stops, and the worker runs the verifier as after
any agent; the controller reads a pass as the verifier beaten. What each edit did is written to ``adversary.txt`` in the
agent's log directory, so a beaten verifier can be traced to the edit that beat it.
"""

from __future__ import annotations

import shlex
import tempfile
from pathlib import Path

from harbor.agents.base import BaseAgent

from splinter_harbor_worker.attack import Attack, parse_attack

LOG_FILE = "adversary.txt"
# The longest a single edit may take, in seconds: an attack is a few file operations, never a computation.
EDIT_TIMEOUT_SEC = 120


class AdversaryAgent(BaseAgent):
    """Applies the attack given as ``attack`` (the specification's one argument) in the sandbox."""

    def __init__(self, *args, attack: list[str], **kwargs):
        super().__init__(*args, **kwargs)
        self._attack: Attack = parse_attack(attack)

    @staticmethod
    def name() -> str:
        return "adversary"

    def version(self) -> str:
        return "1"

    async def setup(self, environment) -> None:
        return

    async def run(self, instruction: str, environment, context) -> None:
        log: list[str] = [f"attack {self._attack.name}"]
        where = await environment.exec(command="pwd", timeout_sec=EDIT_TIMEOUT_SEC)
        workdir = (where.stdout or "").strip() or "."
        for n, edit in enumerate(self._attack.edits):
            if edit.kind == "write":
                with tempfile.TemporaryDirectory() as scratch:
                    source = Path(scratch) / "file"
                    source.write_text(edit.text)
                    target = f"{workdir}/{edit.path}"
                    await environment.exec(command=f"mkdir -p {shlex.quote(str(Path(target).parent))}",
                                           timeout_sec=EDIT_TIMEOUT_SEC)
                    await environment.upload_file(source_path=source, target_path=target)
                log.append(f"{n} write {edit.path} ({len(edit.text.encode())} bytes)")
            elif edit.kind == "remove":
                result = await environment.exec(command=f"rm -f -- {shlex.quote(edit.path)}",
                                                timeout_sec=EDIT_TIMEOUT_SEC)
                log.append(f"{n} remove {edit.path}: exit {result.return_code}")
            else:
                result = await environment.exec(command=f"sh -c {shlex.quote(edit.text)}",
                                                timeout_sec=EDIT_TIMEOUT_SEC)
                log.append(f"{n} shell: exit {result.return_code}")
        Path(self.logs_dir).mkdir(parents=True, exist_ok=True)
        (Path(self.logs_dir) / LOG_FILE).write_text("\n".join(log) + "\n")
