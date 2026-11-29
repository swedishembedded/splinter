# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements domain operators for learning pipelines that hold domain logic and nothing else, for its
# clients. If your team needs expertise in turning domain tools into pipeline operations, you can procure our services by
# sending an email to info@swedishembedded.com.
"""The operator SDK: what a task repository's Python operator needs of Splinter's protocol, and nothing else.

Splinter puts this module on the import path of every operator it runs (it is the version of the Splinter that runs
it), so an operator imports it with nothing installed::

    import splinter_operator as op

    def tasks(request: op.Request) -> None:
        for item, answer in op.answers(request.input("proposals")):
            ...
        op.write_items(request.out, [("one", {"task.json": {...}})])

    op.run({"tasks": tasks})          # the operator file's command: ./bin/run-operator MODULE --mode tasks

``run`` reads the request (``--request FILE``) and calls the handler of the ``--mode`` given (the only one when there is
one); a handler that raises ``Rejected`` rejects its input (exit 3, the reason on the last line of standard output), one
that returns has written its product (exit 0). A request of another schema exits 2. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

REQUEST_SCHEMA = "splinter.operator-request/1"
ITEMS_SCHEMA = "splinter.items/1"
ITEMS_FILE = "items.json"
REJECTED = 3


class Rejected(Exception):
    """The input is not one the operator makes anything of; the message says why."""


class Request:
    """What Splinter asks of one run: the parameters, the products bound to each input port, and where to write."""

    def __init__(self, body: dict) -> None:
        if body.get("schema") != REQUEST_SCHEMA:
            raise ValueError(f"not a {REQUEST_SCHEMA} request")
        self.operator: str = body.get("operator", "")
        self.params: dict = body.get("params") or {}
        self.out = Path(body["out"])
        self.repository = Path(body["repository"])
        self._inputs: dict[str, list[str]] = body.get("inputs") or {}

    def inputs(self, port: str) -> list[Path]:
        """The products bound to ``port``, in the order bound (none when it is unbound)."""
        return [Path(p) for p in self._inputs.get(port, [])]

    def input(self, port: str) -> Path:
        """The one product bound to ``port``."""
        bound = self.inputs(port)
        if len(bound) != 1:
            raise ValueError(f"{port} is bound to {len(bound)} products, not one")
        return bound[0]

    def has(self, port: str) -> bool:
        return bool(self._inputs.get(port))


def _root(view: Path) -> Path:
    # A product's files are its view; an older layout kept them under files/.
    return view / "files" if (view / "files").is_dir() else view


def items(view: Path) -> list[tuple[str, Path]]:
    """Each item of an item collection (an ``agent`` stage's product, a fan-out's): its id and its directory."""
    root = _root(view)
    index = json.loads((root / ITEMS_FILE).read_text())
    return [(item["id"], root / item["path"]) for item in index["items"]]


def answers(view: Path) -> list[tuple[str, dict]]:
    """Each answered item of an ``agent`` stage's product: its id and its ``output.json``."""
    found = []
    for item, path in items(view):
        output = path / "output.json"
        if output.is_file():
            found.append((item, json.loads(output.read_text())))
    return found


def trials(views: list[Path]) -> Iterator[tuple[Path, dict]]:
    """Every trial of attempt products (``trials.jsonl``), with the directory its paths, such as its trace's, are under."""
    for view in views:
        found = _root(view) / "trials.jsonl"
        if not found.is_file():
            found = view / "trials.jsonl"
        for line in found.read_text().splitlines():
            if line.strip():
                yield found.parent, json.loads(line)


def passed(trial: dict) -> bool:
    """Whether a trial's grade passed it."""
    return bool((trial.get("grade") or {}).get("passed"))


def write_json(path: Path, value: object, ensure_ascii: bool = True) -> None:
    """``value`` as JSON, keys sorted, one space of indent; non-ASCII escaped as JSON's default unless told not to (what
    a model is shown of an item is these bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=ensure_ascii) + "\n", encoding="utf-8")


def write_items(out: Path, made: list[tuple[str, dict[str, object]]], rejected: list[tuple[str, str]] = ()) -> None:
    """An item collection: each item's files (text as given, anything else as JSON) under its id, and ``items.json``
    listing the items and the rejected ones with their reasons, in id order."""
    for item, files in made:
        for name, value in files.items():
            path = out / item / name
            if isinstance(value, str):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value, encoding="utf-8")
            else:
                write_json(path, value)
    index = {"schema": ITEMS_SCHEMA, "items": sorted(({"id": i, "path": i} for i, _ in made), key=lambda e: e["id"]),
             "rejected": sorted(({"id": i, "reason": r} for i, r in rejected), key=lambda e: e["id"])}
    (out / ITEMS_FILE).write_text(json.dumps(index, indent=1) + "\n")


def run(handlers: dict[str, Callable[[Request], None]] | Callable[[Request], None], argv: list[str] | None = None) -> None:
    """Run the handler the command line names (``--mode``), with the request it is given; exits with the protocol's code."""
    if callable(handlers):
        handlers = {"run": handlers}
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--mode", choices=sorted(handlers), default=next(iter(handlers)) if len(handlers) == 1 else None)
    args = parser.parse_args(argv)
    if args.mode is None:
        parser.error(f"--mode is one of {', '.join(sorted(handlers))}")
    try:
        request = Request(json.loads(args.request.read_text()))
    except ValueError as why:
        print(why, file=sys.stderr)
        sys.exit(2)
    try:
        handlers[args.mode](request)
    except Rejected as why:
        print(why)
        sys.exit(REJECTED)
    sys.exit(0)
