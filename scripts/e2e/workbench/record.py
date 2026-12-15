# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements qualification reports whose every claim names
# the check that backs it, for its clients. If your team needs expertise in
# evidence-based acceptance of learning systems, you can procure our services by
# sending an email to info@swedishembedded.com.
"""The qualification's record: each step with its mandatory checks (passed, failed with what was seen), the product
measurements (a measurement not taken is absent, with why, never 0), and the report written from them."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from stack import Failed


@dataclass
class Check:
    step: str
    name: str
    passed: bool
    evidence: str


@dataclass
class Record:
    """Steps, checks and measurements, in the order they happened."""

    out: Path
    checks: list[Check] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    measurements: dict[str, dict] = field(default_factory=dict)
    failure: str | None = None
    current: str = ""

    @contextmanager
    def step(self, name: str):
        self.current = name
        started = time.monotonic()
        entry = {"step": name, "status": "running"}
        self.steps.append(entry)
        print(f"== {name}", flush=True)
        try:
            yield
        except Failed:
            entry["status"] = "failed"
            raise
        finally:
            entry["seconds"] = round(time.monotonic() - started, 1)
        entry["status"] = "passed"

    def check(self, name: str, passed: bool, evidence: str) -> None:
        """A mandatory check: recorded, and a failure stops the procedure."""
        self.checks.append(Check(self.current, name, bool(passed), evidence))
        print(f"   {'ok  ' if passed else 'FAIL'} {name}: {evidence}", flush=True)
        if not passed:
            raise Failed(f"{self.current}: {name}: {evidence}")

    def measure(self, name: str, value, unit: str, how: str) -> None:
        self.measurements[name] = {"value": value, "unit": unit, "how": how}

    def unmeasured(self, name: str, why: str) -> None:
        self.measurements[name] = {"value": None, "why": why}

    def passed(self) -> bool:
        """Every step finished and every check held: a step left running (the procedure interrupted in it) is no
        pass."""
        return (self.failure is None and all(c.passed for c in self.checks)
                and all(s["status"] == "passed" for s in self.steps))

    def write(self, extra: dict) -> None:
        unfinished = next((s["step"] for s in self.steps if s["status"] == "running"), None)
        if self.failure is None and unfinished is not None:
            self.failure = f"interrupted in step {unfinished}"
        report = {"passed": self.passed(), "failure": self.failure,
                  "steps": self.steps, "checks": [vars(c) for c in self.checks],
                  "measurements": self.measurements, **extra}
        (self.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        lines = ["# Workbench qualification", "",
                 f"Result: **{'passed' if report['passed'] else 'failed'}**", ""]
        if self.failure:
            lines += [f"Stopped at: {self.failure}", ""]
        lines += ["## Steps", "", "| Step | Status | Seconds |", "|---|---|---|"]
        lines += [f"| {s['step']} | {s['status']} | {s.get('seconds', '')} |" for s in self.steps]
        lines += ["", "## Mandatory checks", "", "| Step | Check | Result | Evidence |", "|---|---|---|---|"]
        lines += [f"| {c.step} | {c.name} | {'pass' if c.passed else 'FAIL'} | {c.evidence.replace('|', '/')} |"
                  for c in self.checks]
        lines += ["", "## Product measurements", "", "| Measurement | Value | How |", "|---|---|---|"]
        for name, m in self.measurements.items():
            value = f"{m['value']} {m.get('unit', '')}".strip() if m.get("value") is not None else "not measured"
            lines.append(f"| {name} | {value} | {m.get('how') or m.get('why', '')} |")
        for title, text in extra.get("notes", {}).items():
            lines += ["", f"## {title}", "", text]
        (self.out / "report.md").write_text("\n".join(lines) + "\n")
