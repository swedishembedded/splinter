#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproduction procedures that stay runnable because they are scripts under test, not
# prose, for its clients. If your team needs expertise in keeping a published experiment repeatable, you can procure
# our services by sending an email to info@swedishembedded.com.

"""The reproduction scripts of the paper (reproduce/): they parse, they pin full revisions, the recipe generator writes
the training-material conditions as the registration defines them, and the scripts of the iterative protocol and of a
Lua lineage call the published programs with the registered settings and orchestrate nothing themselves."""

import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
REPRODUCE = PAPER / "reproduce"
LINEAGE_SOURCES = PAPER.parent.parent / "samples" / "campaign-lua" / "src"


def recorder(path: Path, log: Path) -> None:
    """A stand-in for a program a script calls: it appends its arguments, one call per line, to `log`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{log}"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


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
        self.assertGreaterEqual(len(scripts), 13)
        for script in scripts:
            done = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, f"{script.name}: {done.stderr}")

    def test_code_and_data_are_pinned_by_full_revisions(self):
        env = (REPRODUCE / "env.sh").read_text()
        pinned = dict(re.findall(r"^([A-Z]+_REV)=(\S+)$", env, re.M))
        self.assertEqual(sorted(pinned), ["ADAPTERS_REV", "BRAIN_REV", "COURSE_REV", "EVIDENCE_REV", "LINEAGE_REV",
                                          "MATERIALS_REV", "SPLINTER_REV", "SVEN_REV", "TASKS_REV", "TRAJECTORIES_REV"])
        for name, revision in pinned.items():
            self.assertRegex(revision, r"^[0-9a-f]{40}$", name)
        # no data script names a revision of its own
        self.assertNotRegex((REPRODUCE / "03-data.sh").read_text(), r"\b[0-9a-f]{40}\b")


class Materials(unittest.TestCase):
    """The scripts that run the reproduction materials' recipes and the Lua learning cycle."""

    def test_the_materials_are_pinned_at_the_commit_the_paper_cites(self):
        env, paper = (REPRODUCE / "env.sh").read_text(), (PAPER / "paper.tex").read_text()
        cited = dict(re.findall(r"\\newcommand\{\\(Materials\w+)\}\{([^}]*)\}", paper))
        self.assertIn(f"MATERIALS_REV={cited['MaterialsCommit']}\n", env)
        self.assertIn(f"MATERIALS_GIT=${{MATERIALS_GIT:-{cited['MaterialsRepo']}.git}}\n", env)

    def test_the_iterative_protocol_is_the_materials_three_recipes_in_order_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as repro:
            log = Path(repro) / "calls"
            recorder(Path(repro) / "materials" / "scripts" / "run-recipe.sh", log)
            env = {"PATH": os.environ["PATH"], "HOME": repro, "REPRO": repro}
            subprocess.run([str(REPRODUCE / "12-iterative.sh")], env=env, check=True, capture_output=True)
            recipe = "recipes/vim-manual/loop/vim-manual-loop-g{0}.yaml"
            self.assertEqual(log.read_text().splitlines(), [f"loop-g{g} {recipe.format(g)}" for g in (1, 2, 3)])
            log.unlink()
            subprocess.run([str(REPRODUCE / "12-iterative.sh")], env={**env, "FROM": "3"}, check=True, capture_output=True)
            self.assertEqual(log.read_text().splitlines(), [f"loop-g3 {recipe.format(3)}"])
        # the script starts no run of its own: Splinter is called by the materials' script only
        self.assertNotRegex((REPRODUCE / "12-iterative.sh").read_text(), r"^\s*splinter\b|\bfactory\b")

    def test_a_lua_lineage_runs_four_generations_with_the_registered_pool_and_training_settings(self):
        with tempfile.TemporaryDirectory() as repro:
            log = Path(repro) / "calls"
            recorder(Path(repro) / "lineage", log)
            env = {"PATH": os.environ["PATH"], "HOME": repro, "REPRO": repro, "LINEAGE": str(Path(repro) / "lineage"),
                   "LUA51": "/lua", "LUA_MANUAL_PAGES": "a.html b.html c.html"}
            subprocess.run([str(REPRODUCE / "13-lua-lineage.sh"), "g0", "11", "12"], env=env, check=True,
                           capture_output=True)
            calls = [dict(re.findall(r"--([a-z-]+) (\S+)", line)) for line in log.read_text().splitlines()]
            refused = subprocess.run([str(REPRODUCE / "13-lua-lineage.sh"), "g0"], env=env, capture_output=True)
        self.assertEqual(refused.returncode, 2)
        # the pool doubles: 1000, 2000, 4000 and 8000 records, with ten proposal requests allowed per program wanted
        self.assertEqual([c["frontier-target"] for c in calls], ["1000", "1000", "2000", "4000"])
        self.assertEqual([c["frontier-request-cap"] for c in calls], ["10000", "10000", "20000", "40000"])
        for c in calls:
            self.assertEqual((c["seed"], c["generator-seed"], c["lineage"]), ("11", "12", "g0"))
            self.assertEqual((c["frontier-samples"], c["frontier-temperature"]), ("4", "1.0"))
            self.assertEqual((c["train-from"], c["cumulative-epochs"], c["replay-share"]), ("base-cumulative", "2", "0"))
            self.assertEqual((c["lr"], c["rank"], c["records-per-step"]), ("1e-4", "16", "8"))
            self.assertEqual(c["run-generations"], "1")
        self.assertEqual(calls[0]["splinter-commit"], re.search(r"^LINEAGE_REV=(\S+)$", (REPRODUCE / "env.sh").read_text(),
                                                                re.M).group(1))

    def test_every_option_the_lua_script_passes_is_one_the_lineage_program_declares(self):
        declared = "\n".join(p.read_text() for p in sorted(LINEAGE_SOURCES.glob("*.rs")))
        script = (REPRODUCE / "13-lua-lineage.sh").read_text()
        options = set(re.findall(r"(?<![\w-])--([a-z][a-z-]+)", script.split('"$LINEAGE" \\\n', 1)[1]))
        self.assertGreater(len(options), 40)
        for option in sorted(options):
            field = option.replace("-", "_")
            self.assertRegex(declared, re.compile(rf'long = "{option}"|^\s+(?:pub )?{field}: ', re.M), option)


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
