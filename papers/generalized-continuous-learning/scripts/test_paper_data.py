#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements training pipelines whose every reported number is regenerated from published evidence,
# for its clients. If your team needs expertise in measuring what a model learned across generations, you can procure
# our services by sending an email to info@swedishembedded.com.

"""The paper's generated figure data and the hygiene of its sources: no host paths, no wall-clock dates or times, no
name of the private task project, and no wording of work in progress."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER / "scripts"))
import paper_data  # noqa: E402
import paper_evidence  # noqa: E402
import paper_stats  # noqa: E402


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
# contents cannot be changed without invalidating the signature.
EXCLUDED = {"prereg", "rsi5-groups-G.json", "rsi5-groups-G-thinking.json", "__pycache__"}
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b|\b[0-2]?\d:[0-5]\d\b")
# The private project the task environments and authoring recipes came from: the paper names the public reproduction
# materials instead (the \Materials* macros of paper.tex).
PRIVATE = re.compile(r"\b" + "be" + r"nch\b", re.IGNORECASE)
# Wording of work in progress: the paper presents finished work only.
IN_PROGRESS = re.compile(r"\b(?:is|are|still) running\b|\bbeing authored\b|\bpending\b|\blease\b|\bnot yet\b|"
                         r"\buntil they are\b", re.IGNORECASE)
# Registered studies whose results this paper does not report: their registrations are kept elsewhere in the
# repository, and nothing in the paper's directory names them.
UNREPORTED = re.compile(r"\brsi[67]\b", re.IGNORECASE)


def sources(root=PAPER, suffixes=(".tex", ".json", ".csv", ".md", ".txt", ".py", ".bib", ".sh"), names=("Makefile",)):
    for p in sorted(root.rglob("*")):
        if p.is_file() and (p.suffix in suffixes or p.name in names) and \
                not EXCLUDED & set(p.relative_to(root).parts) and p.name != Path(__file__).name:
            yield p


def found(pattern, paths, root):
    return [f"{p.relative_to(root)}:{i}: {m.group(0)}" for p in paths
            for i, line in enumerate(p.read_text().splitlines(), 1) for m in [pattern.search(line)] if m]


class Hygiene(unittest.TestCase):
    def test_no_host_paths_or_wall_clock_dates_and_times(self):
        hits = found(DATE, sources(), PAPER) + found(re.compile(r"/scratch/"), sources(), PAPER)
        self.assertEqual(hits, [], "\n" + "\n".join(hits))

    def test_the_private_task_project_is_named_nowhere_in_the_sources_or_in_what_is_generated(self):
        with tempfile.TemporaryDirectory() as out:
            paper_data.main(str(PAPER / "data"), out)
            paper_data.write_evidence(str(PAPER / "data"), out)
            generated = sorted(p for p in Path(out).iterdir() if p.is_file())
            hits = found(PRIVATE, sources(), PAPER) + found(PRIVATE, generated, Path(out))
        self.assertEqual(hits, [], "\n" + "\n".join(hits))

    def test_the_manuscript_presents_finished_work_only(self):
        read = [p for p in sources() if p.suffix in (".tex", ".csv")]
        hits = found(IN_PROGRESS, read, PAPER)
        self.assertEqual(hits, [], "\n" + "\n".join(hits))

    def test_the_directory_holds_the_registrations_of_the_reported_experiments_only(self):
        every = [p for p in PAPER.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != Path(__file__).name]
        hits = [str(p.relative_to(PAPER)) for p in every if UNREPORTED.search(p.name)]
        hits += found(UNREPORTED, [p for p in every if p.suffix in (".tex", ".md", ".py", ".csv", ".json", ".sh")
                                   or p.name == "Makefile"], PAPER)
        self.assertEqual(hits, [], "\n" + "\n".join(hits))


class Final(unittest.TestCase):
    """A final paper holds only measured outcomes (.agents/rules/papers.md): every claim's status is computed from the
    evidence, none awaits a result."""

    MEASURED = {"improvement supported", "retention supported", "regression supported", "inconclusive", "excluded",
                "exercised"}

    def test_a_final_paper_has_no_claim_awaiting_a_result(self):
        if (PAPER / "status.txt").read_text().strip() != "final":
            self.skipTest("draft paper")
        claims = json.loads((PAPER / "data" / "claims.json").read_text())["claims"]
        pending = [c["id"] for c in claims if c["status"] not in self.MEASURED]
        self.assertEqual(pending, [])


if __name__ == "__main__":
    unittest.main()
