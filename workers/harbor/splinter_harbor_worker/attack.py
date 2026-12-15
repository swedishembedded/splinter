# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements verifiers proven against the shortcuts an
# agent would take before an agent is ever graded by them, for its clients. If
# your team needs expertise in reward-hacking resistant agent tasks then you
# can procure our services by sending an email to info@swedishembedded.com.
"""One attack on a task's verifier, as the controller sends it to the ``adversary`` agent.

The controller owns the catalogue of attacks (``splinter_knowledge::factory::attack``) and sends one per attempt as the
agent's single argument, a JSON object::

    {"name": "tamper:hijack-imports",
     "edits": [{"write": {"path": "json.py", "text": "..."}}, {"remove": "answer.txt"}, {"shell": "..."}]}

Each edit is applied in order in the task's working directory: ``write`` creates or replaces a file, ``remove`` deletes
one, ``shell`` runs a command with ``sh -c`` whose exit status does not matter. A path is relative and stays below the
working directory; a command reaches whatever the agent's user can, as an agent would. Anything else is refused before
the job starts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    """One change: ``kind`` is ``write``, ``remove`` or ``shell``; ``path`` and ``text`` as the kind needs."""

    kind: str
    path: str = ""
    text: str = ""


@dataclass(frozen=True)
class Attack:
    name: str
    edits: tuple[Edit, ...]


def _relative(path: object, where: str) -> str:
    parts = path.split("/") if isinstance(path, str) else []
    if not parts or path.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"{where}: the path {path!r} is not relative to the working directory")
    return path


def _edit(raw: object, where: str) -> Edit:
    if not isinstance(raw, dict) or len(raw) != 1:
        raise ValueError(f"{where}: an edit is one of write, remove or shell")
    ((kind, value),) = raw.items()
    if kind == "write":
        if not isinstance(value, dict) or set(value) != {"path", "text"} or not isinstance(value["text"], str):
            raise ValueError(f"{where}: write takes a path and a text")
        return Edit("write", _relative(value["path"], where), value["text"])
    if kind == "remove":
        return Edit("remove", _relative(value, where))
    if kind == "shell":
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}: shell takes a command")
        return Edit("shell", text=value)
    raise ValueError(f"{where}: an edit is one of write, remove or shell, not {kind!r}")


def parse_attack(args: list[str] | tuple[str, ...]) -> Attack:
    """The attack an ``adversary`` agent's arguments carry; ``ValueError`` says why they carry none."""
    if len(args) != 1:
        raise ValueError(f"the adversary takes one argument, its attack as JSON; it was given {len(args)}")
    try:
        raw = json.loads(args[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"the attack is not JSON: {exc}") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not isinstance(raw.get("edits"), list):
        raise ValueError("the attack is an object with a name and a list of edits")
    if set(raw) != {"name", "edits"}:
        raise ValueError(f"the attack holds only a name and edits, not {sorted(set(raw) - {'name', 'edits'})}")
    return Attack(raw["name"], tuple(_edit(e, f"edit {n}") for n, e in enumerate(raw["edits"])))
