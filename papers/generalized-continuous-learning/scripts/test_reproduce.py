#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproduction procedures that stay runnable because they are scripts under test, not
# prose, for its clients. If your team needs expertise in keeping a published experiment repeatable, you can procure
# our services by sending an email to info@swedishembedded.com.

"""The reproduction scripts of the paper (reproduce/): they parse, they pin full revisions, and the recipe generator
writes the training-material conditions as the registration defines them."""

import os
import re
import subprocess
import unittest
from pathlib import Path

REPRODUCE = Path(__file__).resolve().parent.parent / "reproduce"


def recipe(*args, **env) -> str:
    done = subprocess.run([str(REPRODUCE / "gen-recipe.sh"), *args], env={"PATH": os.environ["PATH"], **env},
                          capture_output=True, text=True, check=True)
    return done.stdout


def stage(text: str, name: str) -> str:
    """The text of one stage of a recipe."""
    return re.search(rf"^- id: {name}\n(.*?)(?=^- id: |\Z)", text, re.S | re.M).group(1)


class Scripts(unittest.TestCase):
    def test_every_script_parses(self):
        scripts = sorted(REPRODUCE.glob("*.sh"))
        self.assertGreaterEqual(len(scripts), 10)
        for script in scripts:
            done = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, f"{script.name}: {done.stderr}")

    def test_code_and_data_are_pinned_by_full_revisions(self):
        env = (REPRODUCE / "env.sh").read_text()
        pinned = dict(re.findall(r"^([A-Z]+_REV)=(\S+)$", env, re.M))
        self.assertEqual(sorted(pinned), ["ADAPTERS_REV", "BRAIN_REV", "COURSE_REV", "EVIDENCE_REV", "SPLINTER_REV",
                                          "SVEN_REV", "TASKS_REV", "TRAJECTORIES_REV"])
        for name, revision in pinned.items():
            self.assertRegex(revision, r"^[0-9a-f]{40}$", name)
        # no data script names a revision of its own
        self.assertNotRegex((REPRODUCE / "03-data.sh").read_text(), r"\b[0-9a-f]{40}\b")


class Recipes(unittest.TestCase):
    def test_a_condition_differs_from_all_verified_only_in_its_training_set(self):
        options = {"b": [], "c": ["per_task: 1", "prefer: fewest-actions"], "d": ["supervise: productive"],
                   "f": ["control: shuffled-requests"]}
        every = [o for os_ in options.values() for o in os_]
        texts = {arm: recipe("forward", arm, "2") for arm in options}
        for arm, wanted in options.items():
            dataset = stage(texts[arm], "sft")
            for option in every:
                self.assertEqual(option in dataset, option in wanted, f"condition {arm}: {option}")
            # everything outside the training set and the recipe's name is the text of all verified
            rest = texts[arm].replace(dataset, "").replace(f"-{arm}-s2", "")
            self.assertEqual(rest, texts["b"].replace(stage(texts["b"], "sft"), "").replace("-b-s2", ""), arm)

    def test_a_condition_trains_one_adapter_from_the_base_and_evaluates_it_against_the_base(self):
        text = recipe("backward", "g", "3")
        self.assertIn("seed: 3", stage(text, "lora"))
        self.assertIn("base: student", stage(text, "lora"))
        self.assertIn("steps: 800", stage(text, "lora"))
        for evaluation in ("eval-exam", "eval-unseen"):
            self.assertIn("baseline: student", stage(text, evaluation))
        self.assertIn("attempts: 8", stage(text, "student-attempts"))
        self.assertIn("attempts: 4", stage(text, "teacher-attempts"))
        # the held-out generated tasks are the same tenth in the training set's tasks and in the evaluation
        self.assertIn("percent: 10, seed: 41, side: kept", stage(text, "practice"))
        self.assertIn("percent: 10, seed: 41, side: held", stage(text, "unseen"))

    def test_the_recorded_training_set_is_imported_not_rebuilt(self):
        text = recipe("forward", "b", "1", DATA="published")
        self.assertIn("uses: dataset.import", stage(text, "sft"))
        self.assertNotIn("dataset.project", text)
        self.assertIn("path: datasets/arm-b", text)

    def test_the_smoke_shrinks_the_counts_and_keeps_the_stages(self):
        full, smoke = recipe("forward", "b", "1"), recipe("forward", "b", "1", SMOKE="1")
        self.assertEqual(re.findall(r"^- id: (\S+)", full, re.M), re.findall(r"^- id: (\S+)", smoke, re.M))
        self.assertIn("steps: 4,", stage(smoke, "lora"))
        self.assertIn("attempts: 2", stage(smoke, "student-attempts"))


if __name__ == "__main__":
    unittest.main()
