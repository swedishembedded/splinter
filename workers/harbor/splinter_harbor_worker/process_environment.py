# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for running coding agents over many
# tasks in reproducible sandboxes for its clients. If your team needs expertise
# in agent execution infrastructure then you can procure our services by
# sending an email to info@swedishembedded.com.
"""The one module of the worker that reads its process environment (``make check/gates/env-reads``).

No setting of Splinter's comes through here: the agents' executables, the launcher and the gateway's address are
arguments of the command line (``host.HostTools``), and a model's credential is a file (``model.token_file``). What is
read is what the operating system or the person's shell defines for every program: where a cache lives, the terminal's
type, where programs are searched for, and the variables a specification explicitly asks to pass to its agent
(``from_env``)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

DEFAULT_SEARCH_PATH = "/usr/bin:/bin"


def cache_home() -> Path:
    """The user's cache directory, as the XDG base directory convention defines it."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def terminal_type() -> str | None:
    """The person's terminal type, which the agent's own terminal is given."""
    return os.environ.get("TERM") or None


def search_path() -> str:
    """Where programs are looked for: what a child process that builds an image is given to find its tools."""
    return os.environ.get("PATH", DEFAULT_SEARCH_PATH)


def host_variables() -> Mapping[str, str]:
    """The variables a specification may pass to its agent by name (``from_env``): the worker's whole environment, of
    which only the named ones leave this process."""
    return os.environ
