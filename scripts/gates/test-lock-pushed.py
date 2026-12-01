#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements release controls that keep a lock file
# buildable on a fresh clone for its clients. If your team needs expertise in
# reproducible multi-repository builds, you can procure our services by
# sending an email to info@swedishembedded.com.

"""Specification of the lock-pushed gate, on throwaway repositories.

A repository's `origin/main` ref is made locally (`update-ref`), never by a
fetch, so the specification reads what the gate reads and touches no network.

Usage: python3 scripts/gates/test-lock-pushed.py
"""
import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lock_pushed", HERE / "lock-pushed.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def git(directory, *args):
    return subprocess.run(
        ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def repository(root, name):
    directory = Path(root) / name
    directory.mkdir()
    git(directory, "init", "-q", "-b", "main")
    return directory


def commit(directory, text):
    (directory / "file").write_text(text)
    git(directory, "add", "file")
    git(directory, "commit", "-q", "-m", text)
    return git(directory, "rev-parse", "HEAD")


def lock(sven=(), brain=()):
    def entries(name, revisions):
        return "".join(
            f'[[package]]\nname = "{name}-{i}"\nversion = "1.0.0"\n'
            f'source = "{gate.REMOTES[name]}#{rev}"\n\n'
            for i, rev in enumerate(revisions)
        )
    return entries("sven", sven) + entries("brain", brain)


class Pushed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sven = repository(self.tmp.name, "sven")
        self.brain = repository(self.tmp.name, "brain")
        self.checkouts = {"sven": self.sven, "brain": self.brain}

    def tearDown(self):
        self.tmp.cleanup()

    def synchronise(self, directory):
        git(directory, "update-ref", "refs/remotes/origin/main", "HEAD")

    def test_a_pin_on_the_dependencys_main_passes(self):
        pushed = commit(self.sven, "one")
        self.synchronise(self.sven)
        brain = commit(self.brain, "one")
        self.synchronise(self.brain)
        problems, notes = gate.check(lock([pushed], [brain]), self.checkouts)
        self.assertEqual((problems, notes), ([], []))

    def test_a_pin_ahead_of_the_dependencys_main_is_reported(self):
        commit(self.sven, "one")
        self.synchronise(self.sven)
        ahead = commit(self.sven, "two")
        problems, _ = gate.check(lock([ahead]), self.checkouts)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn(ahead[:8], problems[0])
        self.assertIn("not an ancestor", problems[0])

    def test_a_pin_the_checkout_does_not_hold_is_reported(self):
        commit(self.sven, "one")
        self.synchronise(self.sven)
        problems, _ = gate.check(lock(["0" * 40]), self.checkouts)
        self.assertIn("does not hold", problems[0])

    def test_a_pin_that_is_not_a_full_revision_is_reported_and_never_given_to_git(self):
        commit(self.sven, "one")
        self.synchronise(self.sven)
        for malformed in ["--output=/tmp/x", "abc123", "G" * 40, "a" * 41]:
            problems, _ = gate.check(lock([malformed]), self.checkouts)
            self.assertEqual(len(problems), 1, (malformed, problems))
            self.assertIn("40", problems[0])

    def test_a_checkout_that_never_synchronised_has_nothing_pushed(self):
        pinned = commit(self.sven, "one")
        problems, _ = gate.check(lock([pinned]), self.checkouts)
        self.assertIn("no origin/main", problems[0])

    def test_a_missing_checkout_is_said_not_passed_silently(self):
        problems, notes = gate.check(lock(["a" * 40]), {"sven": Path(self.tmp.name) / "none", "brain": self.brain})
        self.assertEqual(problems, [])
        self.assertIn("not checked", notes[0])


if __name__ == "__main__":
    unittest.main()
