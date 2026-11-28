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
import paper_evidence  # noqa: E402
import paper_stats  # noqa: E402


def exam(stage, against, base, cand, wins, losses, unpaired=0):
    return {"stage": stage, "purpose": "exam", "decision": "inconclusive", "wins": wins, "losses": losses,
            "p_one_sided": paper_stats.sign_p(wins, losses), "unpaired_slots": unpaired,
            "difference": cand[0] / cand[1] - base[0] / base[1],
            "baseline": {"model": against, "trials": 400, "passed": base[0], "counted": base[1]},
            "candidate": {"model": "candidate", "trials": 400, "passed": cand[0], "counted": cand[1]}}


def rerun(base_uncounted=3, first_passes=11):
    return {"test": "exact one-sided paired sign test over tasks", "generations": [
        {"generation": 1, "run": "s-g1", "promoted": True, "evaluations": [
            exam("eval-exam", "brain:Qwen/Qwen3-4B", (0, 400 - base_uncounted), (first_passes, 400), first_passes, 0,
                 base_uncounted)]},
        {"generation": 2, "run": "s-g2", "promoted": False, "evaluations": [
            exam("eval-exam-g2", "champion:s-g1", (12, 400), (11, 400), 10, 11)]},
        {"generation": 3, "run": "s-g3", "promoted": True, "evaluations": [
            exam("eval-exam-g3", "champion:s-g1", (12, 400), (13, 400), 11, 10)]},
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

    def test_a_test_over_attempt_slots_holds_only_when_the_test_over_exams_must(self):
        # 11 passing attempts may be 3 exams (p 0.125 over exams): the recorded slot-level p of 0.0005 decides nothing;
        # 60 passing attempts are at least 15 exams, significant with Holm over the three generations
        self.assertEqual([(r["holds"], r["decidable"]) for r in paper_data.vim_steps(rerun())], [(0, 0), (0, 0), (0, 0)])
        self.assertEqual([r["holds"] for r in paper_data.vim_steps(rerun(first_passes=60))], [1, 0, 0])

    def test_a_comparison_above_the_uncounted_bound_is_excluded_and_never_holds(self):
        first = paper_data.vim_steps(rerun(base_uncounted=9, first_passes=60))[0]
        self.assertEqual((first["excluded"], first["holds"]), (1, 0))

    def test_the_interval_is_in_percentage_points_and_contains_the_difference(self):
        first = paper_data.vim_steps(rerun())[0]
        self.assertAlmostEqual(first["diff"], 2.75)
        self.assertLess(first["lo"], first["diff"])
        self.assertGreater(first["hi"], first["diff"])
        self.assertGreater(first["lo"], 0)


def evaluation(stage, purpose, against, base, cand, wins, losses, unpaired=0, trials=400):
    return {"stage": stage, "purpose": purpose, "decision": "inconclusive", "wins": wins, "losses": losses,
            "p_one_sided": paper_stats.sign_p(wins, losses), "unpaired_slots": unpaired,
            "difference": cand[0] / cand[1] - base[0] / base[1],
            "baseline": {"model": against, "trials": trials, "passed": base[0], "counted": base[1]},
            "candidate": {"model": "candidate", "trials": trials, "passed": cand[0], "counted": cand[1]}}


def iterative_run(base_uncounted=3):
    """Three generations of one size as an iterative run records them: generation 2 is not promoted, so generation 3 is
    measured against generation 1 again."""
    base, champion = "brain:Qwen/Qwen3-4B", "champion:s-g1"
    return {"test": "exact one-sided paired sign test over tasks", "generations": [
        {"generation": 1, "run": "s-g1", "promoted": True, "evaluations": [
            evaluation("eval-unseen", "target", base, (6, 200), (60, 200), 56, 2, trials=200),
            evaluation("eval-exam", "exam", base, (0, 400 - base_uncounted), (11, 400), 11, 0, base_uncounted)]},
        {"generation": 2, "run": "s-g2", "promoted": False, "evaluations": [
            evaluation("eval-unseen-g2", "target", champion, (31, 200), (35, 200), 17, 13, trials=200),
            evaluation("eval-exam-g2", "exam", champion, (12, 400), (11, 400), 10, 11)]},
        {"generation": 3, "run": "s-g3", "promoted": True, "evaluations": [
            evaluation("eval-unseen-g3", "target", champion, (27, 200), (41, 200), 24, 10, trials=200),
            evaluation("eval-exam-g3", "exam", champion, (12, 400), (13, 400), 11, 10)]},
    ]}


class IterativeFigures(unittest.TestCase):
    """The figure data of the iterative protocol (paper_data.iterative_figures)."""

    def figures(self, comparisons):
        return {name: [dict(zip(header, row)) for row in rows]
                for name, (header, rows) in paper_data.iterative_figures(comparisons).items()}

    def test_each_generation_is_shown_beside_the_reference_of_its_own_stage_with_its_marker(self):
        arms = self.figures(paper_evidence.finish(paper_evidence.protocol_b(iterative_run(base_uncounted=9), "4B")))["iterative-arms.csv"]
        exam = {(r["generation"], r["side"]): r for r in arms if r["kind"] == "exam"}
        self.assertEqual((exam[1, "baseline"]["passes"], exam[1, "baseline"]["attempts"]), (0, 391))
        self.assertAlmostEqual(exam[3, "candidate"]["pct"], 3.25)
        # above the uncounted bound: both arms drawn as excluded; a rejected candidate is marked, an accepted one too
        self.assertEqual({exam[1, side]["marker"] for side in ("baseline", "candidate")}, {"excluded"})
        self.assertEqual([exam[g, "candidate"]["marker"] for g in (2, 3)], ["unpromoted", "accepted"])
        self.assertEqual(exam[2, "baseline"]["marker"], "reference")
        for r in arms:
            self.assertLessEqual(r["lo"], r["pct"])
            self.assertGreaterEqual(r["hi"], r["pct"])

    def test_the_seeds_of_a_step_are_differences_from_the_one_champion_measurement_they_share(self):
        seeds = self.figures(paper_evidence.load(str(PAPER / "data"))["comparisons"])["replication-seeds.csv"]
        steps = {}
        for r in seeds:
            self.assertAlmostEqual(r["diff"], r["pct"] - r["champion_pct"])
            steps.setdefault((r["size"], r["generation"], r["kind"]), []).append(r)
        self.assertEqual(sorted({(size, generation) for size, generation, _ in steps}),
                         [("4B", 2), ("4B", 3), ("8B", 2), ("8B", 3)])
        for rows in steps.values():
            self.assertEqual(len({r["champion_pct"] for r in rows}), 1)
            self.assertEqual(len({r["seed"] for r in rows}), len(rows))
            self.assertEqual(len({r["x"] for r in rows}), len(rows))

    def test_retention_rows_are_later_candidates_on_earlier_tasks_with_an_interval_around_the_difference(self):
        rows = self.figures(paper_evidence.load(str(PAPER / "data"))["comparisons"])["retention-steps.csv"]
        self.assertEqual(sorted(r["label"] for r in rows if r["size"] == "8B"),
                         ["gen. 2 on gen. 1 tasks", "gen. 3 on gen. 1 tasks", "gen. 3 on gen. 2 tasks"])
        for r in rows:
            self.assertLess(r["lo"], r["diff"])
            self.assertGreater(r["hi"], r["diff"])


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
