#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements release controls that keep a lock file
# buildable on a fresh clone for its clients. If your team needs expertise in
# reproducible multi-repository builds, you can procure our services by
# sending an email to info@swedishembedded.com.

"""Every sven and brain revision Cargo.lock pins is on that repository's main.

A lock that pins a commit the dependency's remote does not hold builds on the
machine that wrote it and nowhere else. The remote is never contacted: the
local checkout's `origin/main` ref is what the owner last synchronised, so a
pinned revision that is not an ancestor of it has not been pushed. A
dependency with no checkout beside this repository cannot be checked and is
said so.

Usage: lock-pushed.py LOCK SVEN_DIR BRAIN_DIR
"""
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REMOTES = {
    "sven": "git+https://github.com/swedishembedded/sven",
    "brain": "git+https://github.com/swedishembedded/brain",
}
MAIN = "origin/main"
FULL_REVISION = re.compile(r"[0-9a-f]{40}")


def pinned(lock_text):
    """The revisions the lock pins per dependency, from the `#REV` of each source."""
    revisions = {name: set() for name in REMOTES}
    for package in tomllib.loads(lock_text).get("package", []):
        source = package.get("source", "")
        for name, remote in REMOTES.items():
            if source.startswith(remote) and "#" in source:
                revisions[name].add(source.rsplit("#", 1)[1])
    return revisions


def git(checkout, *args):
    return subprocess.run(
        ["git", "-C", str(checkout), *args], capture_output=True, text=True, check=False
    )


def unpushed(checkout, revisions):
    """Why each of `revisions` is not on the checkout's main, as (revision, reason)."""
    found = [
        (rev, "it is not a full revision (40 lowercase hexadecimal characters)")
        for rev in sorted(revisions)
        if not FULL_REVISION.fullmatch(rev)
    ]
    # A lock is read from a file a dependency's author may influence: what is
    # not a revision never reaches git as an argument.
    revisions = {rev for rev in revisions if FULL_REVISION.fullmatch(rev)}
    if git(checkout, "rev-parse", "--verify", "-q", f"{MAIN}^{{commit}}").returncode != 0:
        return found + [(rev, f"the checkout has no {MAIN} ref") for rev in sorted(revisions)]
    for rev in sorted(revisions):
        if git(checkout, "cat-file", "-e", f"{rev}^{{commit}}").returncode != 0:
            found.append((rev, "the checkout does not hold it"))
        elif git(checkout, "merge-base", "--is-ancestor", rev, MAIN).returncode != 0:
            found.append((rev, f"it is not an ancestor of {MAIN}"))
    return found


def check(lock_text, checkouts):
    """(problems, notes): what is unpushed, and what could not be checked."""
    problems, notes = [], []
    for name, revisions in pinned(lock_text).items():
        checkout = Path(checkouts[name])
        if not revisions:
            continue
        if not (checkout / ".git").exists():
            notes.append(f"{name}: no checkout at {checkout}; its pinned revisions are not checked")
            continue
        problems += [f"{name} {rev[:8]}: {why}" for rev, why in unpushed(checkout, revisions)]
    return problems, notes


def main(argv):
    lock, sven, brain = argv[1:4]
    problems, notes = check(Path(lock).read_text(), {"sven": sven, "brain": brain})
    for note in notes:
        print(f"check-lock-pushed: {note}")
    if problems:
        print("check-lock-pushed: Cargo.lock pins revisions that are not pushed:")
        print("\n".join("  " + p for p in problems))
        print(
            "\nPush the dependencies first (sven, then brain, then this repository's lock),"
            " so a clone of the lock resolves."
        )
        return 1
    print("check-lock-pushed: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
