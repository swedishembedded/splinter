# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements qualification reports whose every claim names
# the check that backs it, for its clients. If your team needs expertise in
# evidence-based acceptance of learning systems, you can procure our services by
# sending an email to info@swedishembedded.com.
"""The spec of the qualification's record: a procedure stopped in a step, by a failed check or by being interrupted,
never reports itself passed.

    python3 -I scripts/e2e/workbench/test_record.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from record import Record  # noqa: E402


class RecordSpec(unittest.TestCase):
    def test_a_run_interrupted_in_a_step_is_not_reported_passed(self):
        with tempfile.TemporaryDirectory() as out:
            record = Record(Path(out))
            with record.step("done"):
                record.check("held", True, "seen")
            with self.assertRaises(KeyboardInterrupt), record.step("interrupted"):
                raise KeyboardInterrupt
            record.write({})
            report = json.loads((Path(out) / "report.json").read_text())
            self.assertFalse(report["passed"])
            self.assertIn("interrupted", report["failure"])
            self.assertIn("**failed**", (Path(out) / "report.md").read_text())

    def test_a_run_whose_steps_all_passed_is_reported_passed(self):
        with tempfile.TemporaryDirectory() as out:
            record = Record(Path(out))
            with record.step("done"):
                record.check("held", True, "seen")
            record.write({})
            self.assertTrue(json.loads((Path(out) / "report.json").read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
