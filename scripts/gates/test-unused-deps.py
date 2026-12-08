#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust workspaces
# lean and fast to build for its clients. If your team needs expertise in
# dependency hygiene and build-graph reduction then you can procure our
# services by sending an email to info@swedishembedded.com.

"""Specification of the unused-dependency gate, on synthetic cargo metadata.

A dependency a crate never names (by lib name) fails; a crate imported under
its lib name (`brain-sibling` is `sibling`) passes; a feature-forwarded or
allowlisted dependency is skipped; dev dependencies and non-member packages
are not held to the scan; an allowlist entry whose dependency is named or gone
fails as stale. The real tree is never read.

Usage: python3 scripts/gates/test-unused-deps.py
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "unused-deps.py"


class UnusedDeps(unittest.TestCase):
    def run_gate(self, source, kind=None, features=None, allow=""):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "m/src").mkdir(parents=True)
            (root / "m/src/lib.rs").write_text(source)
            (root / "allow").write_text(allow)
            member = {
                "name": "m", "id": "m", "features": features or {},
                "dependencies": [{"name": "brain-sibling", "kind": kind}],
                "manifest_path": str(root / "m/Cargo.toml"),
                "targets": [{"kind": ["lib"], "name": "m"}],
            }
            sibling = {  # a git dependency: in packages, not a workspace member
                "name": "brain-sibling", "id": "s", "dependencies": [], "features": {},
                "manifest_path": str(root / "s/Cargo.toml"),
                "targets": [{"kind": ["lib"], "name": "sibling"}],
            }
            (root / "meta.json").write_text(json.dumps(
                {"packages": [member, sibling], "workspace_members": ["m"]}))
            return subprocess.run(
                [sys.executable, str(GATE), "--metadata", str(root / "meta.json"),
                 "--allow", str(root / "allow")],
                capture_output=True, text=True)

    def test_named_by_lib_name_passes(self):
        r = self.run_gate("use sibling::x;\n")
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_never_named_fails_naming_crate_and_dependency(self):
        r = self.run_gate("fn f() {}\n")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("UNUSED m -> brain-sibling", r.stdout)

    def test_distribution_name_does_not_count_as_the_import_name(self):
        r = self.run_gate("use brain_sibling::x;\n")
        self.assertNotEqual(r.returncode, 0)

    def test_dev_dependency_is_not_scanned(self):
        r = self.run_gate("fn f() {}\n", kind="dev")
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_feature_forwarded_dependency_is_not_unused(self):
        r = self.run_gate("fn f() {}\n", features={"gpu": ["brain-sibling/gpu"]})
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_allowlisted_dependency_passes(self):
        r = self.run_gate("fn f() {}\n", allow="m\tbrain-sibling\tenables a transitive feature\n")
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_allowlist_entry_for_a_named_dependency_is_stale(self):
        r = self.run_gate("use sibling::x;\n", allow="m\tbrain-sibling\tno longer true\n")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("STALE", r.stdout)


if __name__ == "__main__":
    unittest.main()
