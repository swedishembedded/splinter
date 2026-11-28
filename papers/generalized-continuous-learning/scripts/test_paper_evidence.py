#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements evaluation pipelines in which every test is run over its declared unit of analysis and
# every published claim is computed from the evidence, for its clients. If your team needs expertise in auditing what a
# model evaluation actually shows, you can procure our services by sending an email to info@swedishembedded.com.

"""The paper's statistics layer, evidence invariants, claim registry and compute accounting, against the committed data."""

import copy
import itertools
import json
import re
import sys
import unittest
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER / "scripts"))
import paper_claims  # noqa: E402
import paper_compute  # noqa: E402
import paper_evidence  # noqa: E402
import paper_stats  # noqa: E402

DATA = str(PAPER / "data")


def brute_force_task_tests(tasks, attempts, wins, losses):
    """Every (task wins, task losses) a split of the paired slot wins and losses over the tasks can give."""
    cells = [(w, l) for w in range(attempts + 1) for l in range(attempts + 1 - w)]
    seen = set()
    for split in itertools.product(cells, repeat=tasks):
        if sum(w for w, _ in split) == wins and sum(l for _, l in split) == losses:
            seen.add((sum(w > l for w, l in split), sum(l > w for w, l in split)))
    return seen


class TaskLevelBounds(unittest.TestCase):
    def test_the_bounds_are_the_extremes_over_every_split_of_the_slot_counts_over_tasks(self):
        for tasks, attempts, wins, losses in ((3, 2, 3, 1), (3, 3, 4, 2), (4, 2, 2, 2), (2, 4, 5, 1), (3, 4, 0, 3)):
            ps = [paper_stats.sign_p(w, l) for w, l in brute_force_task_tests(tasks, attempts, wins, losses)]
            b = paper_stats.task_sign_bounds(tasks, attempts, wins, losses)
            self.assertAlmostEqual(b["p_low"], min(ps), msg=(tasks, attempts, wins, losses))
            self.assertAlmostEqual(b["p_high"], max(ps), msg=(tasks, attempts, wins, losses))

    def test_a_large_slot_level_gain_is_significant_over_tasks_however_the_slots_fall(self):
        # 79 slot wins fill at least 20 of the 56 tasks; the 3 losses are at most 3 losing tasks
        b = paper_stats.task_sign_bounds(56, 4, 79, 3)
        self.assertAlmostEqual(b["p_high"], paper_stats.sign_p(20, 3))
        self.assertLess(b["p_high"], 0.001)

    def test_eleven_passing_attempts_may_be_three_exams_so_the_task_level_test_is_undetermined(self):
        b = paper_stats.task_sign_bounds(100, 4, 11, 0)
        self.assertAlmostEqual(b["p_low"], 2 ** -11)
        self.assertAlmostEqual(b["p_high"], 0.125)


class Outcomes(unittest.TestCase):
    def test_an_improvement_is_supported_only_when_the_whole_range_of_the_task_level_p_clears_alpha(self):
        f = paper_stats.improvement_outcome
        self.assertEqual(f(p_low=1e-9, p_high=1e-4, reverse_p_high=1.0, alpha=0.05, excluded=False), "improvement supported")
        self.assertEqual(f(p_low=1e-9, p_high=0.125, reverse_p_high=1.0, alpha=0.05, excluded=False), "inconclusive")
        self.assertEqual(f(p_low=0.9, p_high=1.0, reverse_p_high=0.01, alpha=0.05, excluded=False), "regression supported")
        self.assertEqual(f(p_low=1e-9, p_high=1e-9, reverse_p_high=1.0, alpha=0.05, excluded=True), "excluded")

    def test_retention_is_non_inferiority_against_the_margin_not_the_absence_of_a_significant_loss(self):
        f = paper_stats.retention_outcome
        self.assertEqual(f(interval=(-0.015, 0.12), margin=0.05, excluded=False), "retention supported")
        self.assertEqual(f(interval=(-0.08, 0.03), margin=0.05, excluded=False), "inconclusive")
        self.assertEqual(f(interval=(-0.12, -0.01), margin=0.05, excluded=False), "regression supported")
        self.assertEqual(f(interval=None, margin=0.05, excluded=False), "inconclusive")
        self.assertEqual(f(interval=(0.1, 0.2), margin=0.05, excluded=True), "excluded")


class UnitAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = paper_evidence.load(DATA)
        cls.c = {c["id"]: c for c in cls.ev["comparisons"]}

    def test_the_revised_protocol_tests_are_over_attempt_slots_and_the_initial_protocol_and_arms_over_tasks(self):
        self.assertEqual(self.c["B/8B/g1/target"]["unit"], "attempt slot")
        self.assertEqual(self.c["B-R/4B/g3/s2/exam"]["unit"], "attempt slot")
        self.assertEqual(self.c["A/4B/g1/exam"]["unit"], "task")
        self.assertEqual(self.c["arms/g/exam"]["unit"], "task")
        self.assertEqual(self.c["lua/step1"]["unit"], "program family and lineage")

    def test_the_task_level_test_of_a_slot_level_record_is_a_bound_never_the_recorded_p(self):
        target, exam = self.c["B/8B/g1/target"], self.c["B/4B/g1/exam"]
        self.assertEqual((target["tasks"], target["wins"] + target["losses"]), (56, 82))
        self.assertIsNone(target["task_p"])
        self.assertLess(target["task_p_high"], 0.05)
        self.assertEqual(target["outcome"], "improvement supported")
        self.assertGreater(exam["task_p_high"], 0.05)
        self.assertEqual(exam["outcome"], "inconclusive")

    def test_an_evaluation_above_the_uncounted_bound_is_excluded(self):
        self.assertEqual(self.c["B/8B/g1/exam"]["outcome"], "excluded")
        self.assertEqual(self.c["A/8B/g1/exam"]["outcome"], "excluded")

    def test_seed_pooled_counts_are_not_a_test_and_share_one_champion_measurement(self):
        pooled = self.c["B-R/8B/g2/pooled/target"]
        self.assertEqual(pooled["unit"], "attempt slot, summed over training seeds")
        self.assertGreater(pooled["wins"] + pooled["losses"], pooled["tasks"])
        self.assertTrue(pooled["shared_baseline"])
        self.assertIsNone(pooled["task_p"])
        self.assertEqual(pooled["outcome"], "inconclusive")
        self.assertEqual((pooled["seeds"], pooled["seeds_positive"]), (4, 4))

    def test_revised_protocol_retention_passed_its_gate_but_non_inferiority_is_not_computable(self):
        r = self.c["B/8B/g3/retention-g2"]
        self.assertTrue(r["gate_passed"])
        self.assertEqual(r["outcome"], "inconclusive")
        self.assertEqual(self.c["A/4B/g2/retention-g1"]["outcome"], "retention supported")


class Invariants(unittest.TestCase):
    def setUp(self):
        self.ev = paper_evidence.load(DATA)

    def broken(self, cid, **changes):
        cs = copy.deepcopy(self.ev["comparisons"])
        target = next(c for c in cs if c["id"] == cid)
        for k, v in changes.items():
            if isinstance(v, dict):
                target[k].update(v)
            else:
                target[k] = v
        return cs

    def test_the_committed_evidence_meets_every_invariant(self):
        paper_evidence.check_invariants(self.ev["comparisons"])

    def test_a_task_level_test_with_more_discordant_units_than_tasks_fails_the_build(self):
        with self.assertRaisesRegex(paper_evidence.EvidenceError, "paired units"):
            paper_evidence.check_invariants(self.broken("B/8B/g1/target", unit="task"))

    def test_counts_out_of_order_an_irreproducible_p_and_an_interval_missing_its_estimate_fail(self):
        for cid, changes, message in (
                ("B/8B/g2/exam", {"candidate": {"passed": 401}}, "passed <= counted <= scheduled"),
                ("A/4B/g2/exam", {"p_recorded": 0.01}, "p-value"),
                ("A/4B/g2/exam", {"interval": (0.01, 0.02)}, "interval"),
                ("B/8B/g1/exam", {"outcome": "improvement supported"}, "excluded"),
                ("B/4B/g2/target", {"promoted": True}, "promotion")):
            with self.assertRaisesRegex(paper_evidence.EvidenceError, message, msg=cid):
                paper_evidence.check_invariants(self.broken(cid, **changes))


class Claims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = paper_evidence.load(DATA)
        cls.registry = json.loads((PAPER / "data" / "claims.json").read_text())
        cls.claims = {c["id"]: c for c in cls.registry["claims"]}

    def test_every_committed_status_is_the_one_computed_from_the_evidence(self):
        self.assertEqual(paper_claims.evaluate(self.registry, self.ev), self.registry)

    def test_every_claim_states_its_question_protocol_unit_comparison_and_evidence(self):
        for c in self.registry["claims"]:
            for field in ("id", "question", "protocol", "analysis_unit", "comparison", "evidence", "status", "registered",
                          "eligible_for_abstract"):
                self.assertIn(field, c, c.get("id"))
            self.assertIn(c["status"], paper_stats.OUTCOMES + paper_claims.ENGINEERING)
            for path in c["evidence"]:
                self.assertTrue((PAPER / path).is_file(), f"{c['id']}: {path}")

    def test_the_statuses_the_audit_decides(self):
        status = {k: v["status"] for k, v in self.claims.items()}
        self.assertEqual(status["vim-transfer-arms"], "improvement supported")
        self.assertEqual(status["lua-total-gain"], "improvement supported")
        self.assertEqual(status["vim-b-exam-8b-g1"], "excluded")
        self.assertEqual(status["vim-b-exam-steps"], "inconclusive")
        self.assertEqual(status["vim-b-heldout-steps-8b"], "inconclusive")
        self.assertEqual(status["vim-br-exam"], "inconclusive")
        self.assertEqual(status["learning-efficiency"], "inconclusive")

    def test_nothing_excluded_or_inconclusive_is_eligible_for_the_abstract_as_a_confirmed_result(self):
        for c in self.registry["claims"]:
            if c["eligible_for_abstract"] == "as confirmed":
                self.assertIn(c["status"], ("improvement supported", "retention supported", "regression supported",
                                            "exercised"), c["id"])
            if c["protocol"] == "A":  # the earlier runs are an integrity record, not a result of the paper
                self.assertEqual((c["eligible_for_abstract"], c["placement"]), ("no", "appendix (integrity record)"), c["id"])

    def test_a_claim_resting_on_an_excluded_comparison_cannot_be_supported(self):
        registry = {"claims": [{"id": "x", "rule": "all improvement", "comparisons": ["A/4B/g1/exam", "B/8B/g1/exam"]}],
                    "ledger": []}
        self.assertEqual(paper_claims.evaluate(registry, self.ev)["claims"][0]["status"], "excluded")

    def test_the_achievement_ledger_rows_are_backed_by_claims_and_agree_with_them(self):
        rows = {r["capability"]: r for r in self.registry["ledger"]}
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(r["status"] == "exercised" for r in rows.values()), 1)
        for r in rows.values():
            for claim in r["claims"]:
                self.assertIn(claim, self.claims, r["capability"])
            # one vocabulary: a mechanism that ran is exercised, never worded as an effect, and an effect is supported
            # only when every claim behind the row is
            engineering = [self.claims[c]["rule"] == "exercised" for c in r["claims"]]
            self.assertEqual(r["status"] == "exercised", all(engineering), r["capability"])
            if r["status"].startswith("supported"):
                self.assertTrue(all(self.claims[c]["status"] in ("improvement supported", "retention supported")
                                    for c in r["claims"]), r["capability"])
            self.assertNotIn("demonstrated", r["status"])
        self.assertEqual(rows["Continue improving on the independent examination"]["status"], "not established")
        later = rows["Continue improving on held-out generated tasks"]
        self.assertEqual(later["claims"], ["vim-b-heldout-steps-8b", "vim-b-heldout-steps-4b"])
        self.assertEqual(later["status"], "observed higher; not established")
        self.assertEqual(rows["Acquire transferable Vim capabilities"]["status"], "supported, under the tested conditions")
        self.assertEqual(rows["Improve efficiency of acquiring new skills"]["status"], "not established")
        self.assertEqual(rows["Retain earlier capabilities across generations"]["status"],
                         "release rule satisfied; not established")
        self.assertEqual(rows["Transfer to hand-written course exercises"]["status"], "supported (exploratory)")

    def test_a_ledger_row_over_several_claims_takes_the_weakest_of_them(self):
        registry = {"claims": [c for c in self.registry["claims"] if c["id"] in ("lua-early-steps", "lua-late-steps")],
                    "ledger": [{"capability": "x", "claims": ["lua-early-steps", "lua-late-steps"],
                                "when_supported": "supported", "when_observed": "observed"},
                               {"capability": "y", "claims": ["lua-early-steps"], "when_supported": "supported"}]}
        self.assertEqual([r["status"] for r in paper_claims.evaluate(registry, self.ev)["ledger"]], ["observed", "supported"])


class Differences(unittest.TestCase):
    """A difference the paper prints beside two pass rates is the difference of those two rates."""

    @classmethod
    def setUpClass(cls):
        cls.by = {c["id"]: c for c in paper_evidence.load(DATA)["comparisons"]}

    def test_an_iterative_step_s_difference_is_computed_from_the_rates_shown_not_from_the_paired_slots(self):
        exam = self.by["B/8B/g1/exam"]
        self.assertEqual((exam["candidate"]["passed"], exam["candidate"]["counted"]), (25, 400))
        self.assertEqual((exam["baseline"]["passed"], exam["baseline"]["counted"]), (0, 391))
        self.assertAlmostEqual(exam["diff"], 25 / 400)
        # the evaluation stage recorded the difference over the 391 slots both models have: kept, and never printed
        self.assertAlmostEqual(exam["diff_recorded"], 25 / 391)
        for c in self.by.values():
            if c["protocol"] in ("B", "B-R"):
                a, b = c["candidate"], c["baseline"]
                self.assertAlmostEqual(c["diff"], a["passed"] / a["counted"] - b["passed"] / b["counted"], msg=c["id"])

    def test_the_release_rule_is_checked_with_the_difference_the_run_recorded(self):
        r = self.by["B/8B/g3/retention-g2"]
        self.assertTrue(paper_evidence.retention_gate(r))
        self.assertFalse(paper_evidence.retention_gate({**r, "diff_recorded": -0.06}))
        self.assertTrue(paper_evidence.retention_gate({**r, "diff": -0.06}))


class Resolution(unittest.TestCase):
    """What a paired comparison of a given size can detect (paper_stats.paired_detectable, pairs_needed)."""

    def test_the_detectable_difference_follows_the_discordant_share_and_the_number_of_pairs(self):
        # 34 discordant of 400 pairs: standard error sqrt(34)/400 = 1.46 points; one-sided 5%, power 80%: 2.49 of them
        self.assertAlmostEqual(paper_stats.paired_detectable(34 / 400, 400), 0.03625, places=4)
        self.assertAlmostEqual(paper_stats.paired_detectable(34 / 400, 1600), 0.03625 / 2, places=4)

    def test_the_pairs_needed_are_those_at_which_the_difference_becomes_detectable(self):
        for share, difference in ((0.085, 0.012), (0.0525, 0.0055), (0.2, 0.05)):
            n = paper_stats.pairs_needed(share, difference)
            self.assertLessEqual(paper_stats.paired_detectable(share, n), difference)
            self.assertGreater(paper_stats.paired_detectable(share, n - 1), difference)


class TransferProjection(unittest.TestCase):
    """The post hoc projection of later examination gains from the first generation's ratio of examination gain to
    held-out gain (paper_evidence.projection)."""

    @classmethod
    def setUpClass(cls):
        cls.ev = paper_evidence.load(DATA)
        cls.by = {c["id"]: c for c in cls.ev["comparisons"]}
        cls.proj = paper_evidence.projection(cls.ev["comparisons"])

    def test_a_ratio_is_the_quotient_of_the_two_differences_of_the_rates_shown(self):
        self.assertAlmostEqual(self.proj["ratios"]["8B"]["ratio"], (25 / 400) / (85 / 224 - 9 / 224))
        self.assertAlmostEqual(self.proj["ratios"]["4B"]["ratio"], (11 / 400) / (64 / 224 - 6 / 222))
        g = self.proj["material"]["g"]
        self.assertAlmostEqual(g["ratio"], (42 / 1200) / (127 / 612 - 22 / 612))
        self.assertTrue(g["supported"])

    def test_a_ratio_taken_from_an_excluded_evaluation_is_marked_and_never_a_yardstick(self):
        self.assertTrue(self.by["B/8B/g1/exam"]["excluded"])
        self.assertEqual({m: r["excluded"] for m, r in self.proj["ratios"].items()}, {"8B": True, "4B": False})
        low, high = self.proj["yardstick"]
        self.assertAlmostEqual(low, self.proj["ratios"]["4B"]["ratio"])
        self.assertAlmostEqual(high, self.proj["material"]["g"]["ratio"])
        # the excluded ratio is reported as a sensitivity check and changes nothing: it lies inside the eligible range
        self.assertLess(low, self.proj["ratios"]["8B"]["ratio"])
        self.assertLess(self.proj["ratios"]["8B"]["ratio"], high)

    def test_the_predicted_gain_is_the_range_of_eligible_ratios_times_the_later_held_out_gain(self):
        low, high = self.proj["yardstick"]
        step = next(s for s in self.proj["steps"] if (s["model"], s["generation"]) == ("4B", 3))
        self.assertAlmostEqual(step["heldout_gain"], self.by["B-R/4B/g3/pooled/target"]["diff"])
        self.assertAlmostEqual(step["predicted_low"], low * step["heldout_gain"])
        self.assertAlmostEqual(step["predicted_high"], high * step["heldout_gain"])
        self.assertAlmostEqual(step["observed"], self.by["B-R/4B/g3/pooled/exam"]["diff"])
        self.assertEqual(len(self.proj["steps"]), 4)

    def test_every_later_step_predicts_a_gain_the_examination_does_not_resolve(self):
        repeat = max(abs(r["diff"]) for r in self.proj["repeats"])
        for s in self.proj["steps"]:
            self.assertLess(s["predicted_high"], 0.015, s)
            self.assertLess(s["interval"][0], s["predicted_low"], s)
            self.assertLess(s["predicted_high"], s["interval"][1], s)
            self.assertLessEqual(s["predicted_high"], repeat, s)
            self.assertLessEqual(s["seed_low"], s["observed"])
            self.assertLessEqual(s["observed"], s["seed_high"])
            # the comparison as run detects no less than twice the largest predicted gain, and would need several
            # times its hundred tasks to detect it
            self.assertGreater(s["detectable"], 2 * s["predicted_high"], s)
            self.assertGreater(s["tasks_needed_high"], 5 * paper_evidence.EXAMS, s)
            self.assertGreaterEqual(s["tasks_needed_low"], s["tasks_needed_high"], s)

    def test_the_printed_range_of_predicted_gains_holds_every_step_s_prediction(self):
        f = paper_evidence.projection_facts(self.proj)
        low, high = float(f["projection/predicted-min-pp"]), float(f["projection/predicted-max-pp"])
        for s in self.proj["steps"]:
            self.assertLessEqual(low, 100 * s["predicted_low"])
            self.assertGreaterEqual(high, 100 * s["predicted_high"])
        self.assertEqual((f["projection/predicted-min-pp"], f["projection/predicted-max-pp"]), ("0.1", "1.3"))

    def test_the_detectable_difference_of_a_step_uses_the_discordant_slots_its_stage_recorded(self):
        step = next(s for s in self.proj["steps"] if (s["model"], s["generation"]) == ("8B", 2))
        single = self.by["B/8B/g2/exam"]
        self.assertEqual((single["wins"], single["losses"]), (17, 17))
        self.assertAlmostEqual(step["detectable"], paper_stats.paired_detectable(34 / 400, 400))

    def test_an_adapter_measured_in_two_stages_gives_two_readings(self):
        first = next(r for r in self.proj["repeats"] if (r["model"], r["generation"]) == ("8B", 1))
        self.assertEqual((first["first"], first["second"]), (25, 30))
        self.assertAlmostEqual(first["diff"], 5 / 400)
        # a candidate that was not accepted is never a later reference, and a reference kept for two stages is one reading
        self.assertEqual([(r["model"], r["generation"], r["stage"]) for r in self.proj["repeats"]],
                         [("8B", 1, 2), ("8B", 2, 3), ("4B", 1, 2)])


class PracticeTasks(unittest.TestCase):
    """The hand-written course exercises: the recorded task-level test read as transfer, per evaluation."""

    @classmethod
    def setUpClass(cls):
        cls.ev = paper_evidence.load(DATA)
        cls.by = {c["id"]: c for c in cls.ev["comparisons"]}
        cls.registry = json.loads((PAPER / "data" / "claims.json").read_text())
        cls.claims = {c["id"]: c for c in cls.registry["claims"]}

    def test_the_gain_is_decided_by_the_recorded_test_over_tasks(self):
        c = self.by["practice-transfer/g-s3"]
        self.assertEqual((c["unit"], c["tasks"], c["wins"], c["losses"]), (paper_evidence.TASK, 228, 120, 16))
        self.assertEqual(c["outcome"], "improvement supported")
        self.assertFalse(c["registered"])

    def test_an_evaluation_above_the_bound_is_excluded_and_its_neighbours_are_not(self):
        outcomes = {s: self.by[f"practice-transfer/8b-s{s}"]["outcome"] for s in (1, 2, 3)}
        self.assertEqual(outcomes, {1: "excluded", 2: "improvement supported", 3: "improvement supported"})
        self.assertEqual(self.claims["vim-practice-transfer-8b"]["status"], "improvement supported")
        self.assertIn("practice-transfer/8b-s1: excluded", self.claims["vim-practice-transfer-8b"]["basis"])
        self.assertEqual(self.claims["vim-practice-transfer-4b"]["status"], "improvement supported")

    def test_a_claim_over_eligible_evaluations_is_excluded_when_none_is_eligible(self):
        registry = {"claims": [{"id": "x", "rule": "eligible improvement", "comparisons": ["B/8B/g1/exam"]},
                               {"id": "y", "rule": "eligible improvement",
                                "comparisons": ["practice-transfer/8b-s1", "B/4B/g2/target"]}], "ledger": []}
        status = [c["status"] for c in paper_claims.evaluate(registry, self.ev)["claims"]]
        self.assertEqual(status, ["excluded", "inconclusive"])


class SeedsAndStrata(unittest.TestCase):
    """What the paper says about which training seed was measured further, and about the two sets of Lua families."""

    @classmethod
    def setUpClass(cls):
        cls.ev = paper_evidence.load(DATA)
        cls.facts = paper_evidence.facts(cls.ev, paper_compute.accounting(DATA, cls.ev))
        cls.by = {c["id"]: c for c in cls.ev["comparisons"]}

    def test_the_seed_with_the_lowest_validation_loss_and_the_one_with_most_examination_passes_are_read_per_condition(self):
        f = self.facts
        self.assertEqual({a: f[f"seeds/{a}/lowest-validation-loss"] for a in "cdg"}, {"c": "1", "d": "3", "g": "3"})
        self.assertEqual({a: f[f"seeds/{a}/most-exam-passes"] for a in "cdg"}, {"c": "1", "d": "1", "g": "3"})

    def test_a_tie_between_seeds_names_every_tied_seed(self):
        rows = [{"arm": "x", "seed": s, "training": {"validation_loss": [2.0, 0.5], "selected_step": 100 * s},
                 "eval-exam": {"candidate": {"passed": 3}}} for s in (1, 2)]
        f = paper_evidence.seed_facts(rows)
        self.assertEqual((f["seeds/x/lowest-validation-loss"], f["seeds/x/most-exam-passes"]), ("1/2", "1/2"))
        self.assertNotIn("material/x/selected-step", f)  # stated only when every seed selected the same checkpoint

    def test_the_selected_checkpoint_of_a_condition_is_stated_when_its_seeds_agree(self):
        self.assertEqual((self.facts["material/g/selected-step"], self.facts["material/b/selected-step"]), (520, 800))

    def test_the_two_sets_of_lua_families_partition_the_examination_and_reproduce_its_rates(self):
        whole, new, old = (self.by[f"lua/gen4-over-base{k}"] for k in ("", "/new-families", "/old-families"))
        self.assertEqual(new["items"] + old["items"], whole["items"])
        self.assertEqual(new["families"] + old["families"], whole["families"])
        for share in ("before_share", "after_share"):
            mixed = (new[share] * new["items"] + old[share] * old["items"]) / whole["items"]
            self.assertAlmostEqual(mixed, whole[share], places=9)
        self.assertEqual(old["outcome"], "improvement supported")


class Compute(unittest.TestCase):
    def setUp(self):
        self.acc = paper_compute.accounting(DATA, paper_evidence.load(DATA))

    def test_accelerator_time_is_reported_only_where_the_evidence_names_the_devices(self):
        for row in self.acc["rows"]:
            if row["gpu_hours"] is not None:
                self.assertEqual(row["devices"], 1, row["stage"])
        self.assertTrue(any(r["gpu_hours"] is not None for r in self.acc["rows"]))

    def test_what_cannot_be_reconstructed_is_listed_and_never_given_a_number(self):
        missing = {m["quantity"] for m in self.acc["missing"]}
        for needed in ("evaluation accelerator time", "iterative-protocol training time", "rollout tokens",
                       "authoring tokens"):
            self.assertIn(needed, missing)
        self.assertGreaterEqual(len(self.acc["missing"]), 8)


class Macros(unittest.TestCase):
    def test_every_evidence_key_and_claim_the_sources_cite_is_generated(self):
        ev = paper_evidence.load(DATA)
        keys = set(paper_evidence.facts(ev, paper_compute.accounting(DATA, ev)))
        registry = json.loads((PAPER / "data" / "claims.json").read_text())
        claims = {c["id"] for c in registry["claims"]}
        sources = "\n".join(p.read_text() for p in sorted(PAPER.rglob("*.tex")))
        self.assertEqual(sorted(set(re.findall(r"\\ev\{([^}]*)\}", sources)) - keys), [])
        self.assertEqual(sorted(set(re.findall(r"\\claim(?:status)?\{([^}]*)\}", sources)) - claims), [])
        for k in ("B/8B/g2/target/wins", "arms/g/exam/task-p", "lua/gen4-over-base/diff-pp", "compute/arms/b/train-gpu-hours",
                  "B-R/4B/g3/pooled/exam/seeds-positive", "practice/g-s3/all/wins"):
            self.assertIn(k, keys)


if __name__ == "__main__":
    unittest.main()
