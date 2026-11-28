#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements training pipelines whose every reported number is regenerated from published evidence,
# for its clients. If your team needs expertise in measuring what a model learned across generations, you can procure
# our services by sending an email to info@swedishembedded.com.

"""The hygiene of the paper's sources: no host paths, no wall-clock dates or times."""

import re
import unittest
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent


# Sources a reader sees (the paper, its figures and its data copy). The preregistrations are excluded: they are the
# registered record, written before the runs, and are not edited afterwards. The examiner's verdicts are signed, so their
# timestamps cannot be removed without invalidating the signature.
EXCLUDED = {"prereg", "rsi5-groups-G.json", "rsi5-groups-G-thinking.json"}
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b|\b[0-2]?\d:[0-5]\d\b")


def sources():
    for p in sorted(PAPER.rglob("*")):
        if p.is_file() and p.suffix in {".tex", ".json", ".csv", ".md", ".txt", ".py"} and \
                not EXCLUDED & set(p.relative_to(PAPER).parts) and p.name != Path(__file__).name:
            yield p


class Hygiene(unittest.TestCase):
    def test_no_host_paths_or_wall_clock_dates_and_times(self):
        found = [f"{p.relative_to(PAPER)}:{i}: {m.group(0)}" for p in sources()
                 for i, line in enumerate(p.read_text().splitlines(), 1)
                 for m in [DATE.search(line) or re.search(r"/scratch/", line)] if m]
        self.assertEqual(found, [], "\n" + "\n".join(found))


if __name__ == "__main__":
    unittest.main()
