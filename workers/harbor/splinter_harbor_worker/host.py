# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for running coding agents over many
# tasks in reproducible sandboxes for its clients. If your team needs expertise
# in agent execution infrastructure then you can procure our services by
# sending an email to info@swedishembedded.com.
"""What the worker is told about the machine it runs on, by its command line: where the agents' executables and the
confining launcher are, and the host the model gateway is reached at. Nothing here is read from the environment; a
program not named is looked up on ``PATH``, which is how a shell finds any program."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from splinter_harbor_worker.errors import UsageError

DEFAULT_GATEWAY_HOST = "127.0.0.1"
CONFINE_PROGRAM = "splinter-confine"


@dataclass(frozen=True)
class HostTools:
    """The executables and the gateway host named on the command line (``--sven-bin``, ``--claude-bin``,
    ``--codex-bin``, ``--confine-bin``, ``--gateway-host``); ``None`` is not named."""

    sven: Path | None = None
    claude: Path | None = None
    codex: Path | None = None
    confine: Path | None = None
    gateway_host: str | None = None

    @property
    def gateway(self) -> str:
        """The host the model gateway listens on and the sandboxes reach it at."""
        return self.gateway_host or DEFAULT_GATEWAY_HOST

    def confine_binary(self) -> str | None:
        """The ``splinter-confine`` the worker runs: the one named, else the one on ``PATH``."""
        return str(self.confine) if self.confine else shutil.which(CONFINE_PROGRAM)

    def agent_binary(self, agent: str, program: str) -> Path:
        """The executable ``agent`` runs, ``program``: the one ``--<program>-bin`` names, else the first on ``PATH``."""
        named: Path | None = getattr(self, program)
        found = str(named) if named else shutil.which(program)
        if not found or not Path(found).is_file():
            raise UsageError(f"agent {agent!r} needs the {program} executable: put it on PATH or pass --{program}-bin")
        return Path(found).resolve()
