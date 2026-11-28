#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements training pipelines whose every reported number is regenerated from published evidence,
# for its clients. If your team needs expertise in measuring what a model learned across generations, you can procure
# our services by sending an email to info@swedishembedded.com.

"""The paper's generated figure data and the hygiene of its sources (no host paths, no wall-clock dates or times)."""

import re
import sys
import unittest
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER / "scripts"))
import paper_data  # noqa: E402


def exam(stage, against, base, cand, p, unpaired=0):
    return {"stage": stage, "purpose": "exam", "p_one_sided": p, "unpaired_slots": unpaired,
            "baseline": {"model": against, "trials": 400, "passed": base[0], "counted": base[1]},
            "candidate": {"passed": cand[0], "counted": cand[1]}}


def rerun(base_uncounted=3):
    return {"generations": [
        {"generation": 1, "run": "s-g1", "promoted": True, "evaluations": [
            exam("eval-exam", "brain:Qwen/Qwen3-4B", (0, 400 - base_uncounted), (11, 400), 0.0005, base_uncounted)]},
        {"generation": 2, "run": "s-g2", "promoted": False, "evaluations": [
            exam("eval-exam-g2", "champion:s-g1", (12, 400), (11, 400), 0.67)]},
        {"generation": 3, "run": "s-g3", "promoted": True, "evaluations": [
            exam("eval-exam-g3", "champion:s-g1", (12, 400), (13, 400), 0.03)]},
    ]}


def replicates():
    def seed(n, run, k):
        return {"seed": n, "run": run, "evaluations": {"exam": {"baseline": [12, 400], "candidate": [k, 400]}}}
    return {"steps": [
        {"size": "4B", "generation": 2, "unfinished": [], "seeds": [seed(1, "s-g2", 11), seed(2, "s-g2-r2", 13)]},
        {"size": "4B", "generation": 3, "unfinished": [3], "seeds": [seed(1, "s-g3", 13), seed(2, "s-g3-r2", 16),
                                                                    seed(3, "s-g3-r3", 40)]},
        {"size": "8B", "generation": 2, "unfinished": [], "seeds": [seed(2, "o-g2-r2", 27)]},
    ]}


class VimGenerations(unittest.TestCase):
    def setUp(self):
        self.rows = paper_data.vim_generations("4B", rerun(), replicates())

    def lineage(self):
        return [(r["generation"], r["passes"], r["attempts"], r["promoted"]) for r in self.rows if r["kind"] == "lineage"]

    def test_the_lineage_runs_from_the_paired_base_through_every_generation_own_measurement(self):
        self.assertEqual(self.lineage(), [(0, 0, 397, 1), (1, 11, 400, 1), (2, 11, 400, 0), (3, 13, 400, 1)])

    def test_seeds_are_the_other_training_seeds_of_the_same_size_without_unfinished_ones(self):
        seeds = sorted((r["generation"], r["passes"]) for r in self.rows if r["kind"] == "seed")
        self.assertEqual(seeds, [(2, 13), (3, 16)])

    def test_rates_are_percent_of_counted_attempts(self):
        g3 = next(r for r in self.rows if r["kind"] == "lineage" and r["generation"] == 3)
        self.assertAlmostEqual(g3["pct"], 3.25)


class VimSteps(unittest.TestCase):
    def test_each_generation_is_compared_with_the_champion_it_faced(self):
        self.assertEqual([r["label"] for r in paper_data.vim_steps(rerun())], ["1 vs base", "2 vs 1", "3 vs 1"])

    def test_holm_over_the_generations_of_a_size_decides_which_comparisons_hold(self):
        # 0.03 alone would pass at 0.05, but is the second smallest of three: it must clear 0.05 / 2
        self.assertEqual([r["holds"] for r in paper_data.vim_steps(rerun())], [1, 0, 0])

    def test_a_comparison_above_the_uncounted_bound_is_excluded_and_never_holds(self):
        first = paper_data.vim_steps(rerun(base_uncounted=9))[0]
        self.assertEqual((first["excluded"], first["holds"]), (1, 0))

    def test_the_interval_is_in_percentage_points_and_contains_the_difference(self):
        first = paper_data.vim_steps(rerun())[0]
        self.assertAlmostEqual(first["diff"], 2.75)
        self.assertLess(first["lo"], first["diff"])
        self.assertGreater(first["hi"], first["diff"])
        self.assertGreater(first["lo"], 0)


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
