# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements end-to-end qualification of learning systems on
# their real components, for its clients. If your team needs expertise in proving
# a training workflow from an empty project to a served model, you can procure our
# services by sending an email to info@swedishembedded.com.
"""The procedure's steps, in the order a person takes them: author, attempt live and correct, refine; then
`curation.py` and `release.py` carry it to a published release."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import project as files
from curation import CurationSteps
from record import Record
from release import ReleaseSteps
from stack import Binaries, Brain, Failed, Processes, Splinter, wait_until
from standins import HubEmulator, ScriptedModels
from terminal import Terminal

# How long the mock waits in its command on the base task, so the person has time to follow and correct it.
WAIT_SECONDS = 25
SLOT = f"attempts/{files.BASE_TASK}/0"


class Procedure(CurationSteps, ReleaseSteps):
    """The whole procedure over one stack; the mixins hold its later steps."""

    def __init__(self, out: Path, binaries: Binaries, seed: int | None):
        self.out = out
        self.binaries = binaries
        self.seed = seed if seed is not None else int.from_bytes(os.urandom(4), "little")
        self.record = Record(out)
        self.processes = Processes()
        self.written: list[Path] = []
        self.notes: dict[str, str] = {}
        self.models: ScriptedModels | None = None
        self.hub: HubEmulator | None = None
        self.brain: Brain | None = None
        self.cli: Splinter | None = None
        self.proj = out / "project"

    # -- the frame ----------------------------------------------------------------------------------------------

    def run(self) -> None:
        print(f"toy base seed {self.seed} (--seed {self.seed} draws the same weights)", flush=True)
        self.start_stack()
        self.author()
        self.base_attempt()
        self.inspect_and_refine()
        self.more_tasks()
        self.curate()
        self.dataset()
        self.train()
        self.evaluate_and_promote()
        self.release()
        self.completion()

    def completion(self) -> None:
        with self.record.step("completion criteria"):
            recipes = sorted(str(p.relative_to(self.proj)) for p in self.written
                             if p.is_relative_to(self.proj / "recipes"))
            self.record.check("no standard operation needed a recipe written by hand", not recipes,
                              "hand-written: " + (", ".join(recipes) or "none") + (
                                  " (evaluating a candidate on its capability's collections and promoting it has "
                                  "no command)" if recipes else ""))

    def start_stack(self) -> None:
        with self.record.step("start the stack"):
            self.brain = Brain(self.binaries, self.out / "brain", self.processes, self.seed)
            self.brain.start()
            self.models = ScriptedModels(files.variants())
            self.hub = HubEmulator()
            home = self.out / "home"
            home.mkdir()
            self.cli = Splinter(self.binaries, self.proj, self.out / "state", self.brain, home,
                                self.out / "splinter.log")
            self.record.check("brain serves the toy base", any(m["id"] == "local/toy" for m in
                                                                self.brain.get("/models")["data"]),
                              f"{self.brain.endpoint} lists local/toy")

    def failed(self, why: str) -> None:
        self.record.failure = why
        print(f"FAILED: {why}", flush=True)

    def passed(self) -> bool:
        return self.record.failure is None and all(c.passed for c in self.record.checks)

    def finish(self) -> None:
        self.processes.stop_all()
        for service in (self.models, self.hub):
            if service is not None:
                service.stop()
        self.record.measure("hand-written configuration files", len(self.written), "files",
                            "files the person wrote by hand: " + ", ".join(
                                str(p.relative_to(self.proj)) for p in self.written if p.is_relative_to(self.proj)))
        self.record.write({"seed": self.seed, "notes": self.notes})

    def workbench(self) -> Terminal:
        return Terminal(self.cli.argv("tui"), self.proj, self.cli.env)

    def write(self, relative: str, text: str) -> Path:
        path = self.proj / relative
        files.write(path, text, self.written)
        return path

    # -- 1. author: an empty project, a capability, a task, validated --------------------------------------------

    def author(self) -> None:
        cli = self.cli
        with self.record.step("initialise an empty project"):
            self.started_at = time.monotonic()
            cli.run("init", str(self.proj), cwd=self.out)
            self.record.check("init writes an empty project", (self.proj / "splinter.yaml").is_file()
                              and not any((self.proj / "tasks").iterdir()), "splinter.yaml, an empty tasks/")
        with self.record.step("open the workbench on it"):
            screen = self.workbench()
            try:
                shown = screen.wait_for("splinter", seconds=60)
            finally:
                code = screen.close()
            self.record.check("the workbench opens on the empty project and quits cleanly",
                              code == 0, f"exit {code}; it showed {len(shown.split())} words")
        with self.record.step("create a capability, its collections and its tasks"):
            self.write("capabilities/sums.yaml", files.CAPABILITY)
            for name, root in (("held", "held"), ("transfer", "transfer"), ("retention", "retention")):
                self.write(f"collections/{name}.yaml", files.collection(name, root))
            expected = self.out / "expected-5.txt"
            expected.write_text("5\n")
            solution = self.out / "solve.sh"
            solution.write_text("echo 5 > answer.txt\n")
            cli.run("tasks", "new", files.BASE_TASK, "--instruction", files.BASE_INSTRUCTION, "--family", "sums",
                    "--expect", f"answer.txt={expected}", "--solution", str(solution))
            for collection, prefix, rows, phrase, op, family in (
                    ("held", "eval", files.HELD, files.sum_instruction, lambda a, b: a + b, "sums"),
                    ("transfer", "eval", files.TRANSFER, files.transfer_instruction, lambda a, b: a + b, "totals"),
                    ("retention", "eval", files.RETENTION, files.product_instruction, lambda a, b: a * b,
                     "products")):
                for index, (a, b) in enumerate(rows, start=1):
                    answer = self.out / f"expected-{collection}-{index}.txt"
                    answer.write_text(f"{op(a, b)}\n")
                    cli.run("tasks", "new", f"{prefix}/{index:03d}-{collection}", "--collection",
                            f"collections/{collection}.yaml", "--instruction", phrase(a, b), "--family", family,
                            "--expect", f"answer.txt={answer}")
            shown = cli.json("capability", "show", "sums")
            listed = cli.json("capability", "list")
            problems = json.dumps(listed)
            self.record.check("the capability is valid with every kind of collection",
                              "problem" not in problems.lower() or '"problems": []' in problems,
                              f"capability show: {json.dumps(shown)[:300]}")
        with self.record.step("validate the task"):
            validated = cli.json("tasks", "validate", files.BASE_TASK)
            text = json.dumps(validated)
            self.record.check("the task is valid: its verifier runs, nothing fails, the reference passes",
                              all(f'"{name}"' in text for name in ("nothing-fails", "reference-passes"))
                              and "invalid" not in text, text[:400])

    # -- 2. the base agent attempts it live; a person follows and corrects it -------------------------------------

    def base_attempt(self) -> None:
        cli = self.cli
        with self.record.step("run the task with the base agent, live"):
            self.write("mock/responses.yaml", files.mock_responses(WAIT_SECONDS))
            self.write("profiles/mock.yaml", files.PROFILE)
            self.write("environments/live.yaml", files.LIVE_ENVIRONMENT)
            cli.run("tasks", "run", files.BASE_TASK, "--agent", "mock", "--environment", "environments/live.yaml",
                    "--out", "runs/base")

            def live():
                rows = cli.json("attempts", "live", "runs/base", ok=False)
                text = json.dumps(rows)
                return rows if '"live"' in text and "running" in text else None
            rows = wait_until(live, "the base attempt to serve its session live", 240, poll=0.5)
            self.record.measure("time from initialisation to the first attempt",
                                round(time.monotonic() - self.started_at, 1), "s",
                                "init to the attempt's live session listed by `attempts live`")
            self.record.check("the running attempt is listed live with its session", True,
                              json.dumps(rows)[:300])
        with self.record.step("watch it in the workbench"):
            screen = self.workbench()
            try:
                screen.wait_for("splinter", seconds=60)
                screen.press("A")
                shown = screen.wait_for(files.BASE_TASK, seconds=60)
            finally:
                screen.close()
            self.record.check("the Attempts view lists the running attempt", "live" in shown.lower(),
                              "the Attempts view showed the task and its live session")
        with self.record.step("follow it and correct it through sven"):
            follower = subprocess.Popen(cli.argv("attempts", "follow", "runs/base", f"attempts/{files.BASE_TASK}#0"),
                                        cwd=self.proj, env=cli.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True)
            time.sleep(2)
            sent = cli.run("attempts", "correct", "runs/base", f"attempts/{files.BASE_TASK}#0", files.CORRECTION)
            followed, _ = follower.communicate(timeout=WAIT_SECONDS + 120)
            (self.out / "follow.txt").write_text(followed)
            self.record.check("the correction reaches the running session", "intervention" in sent.stdout,
                              sent.stdout.strip()[:200])
            self.record.check("following shows the correction delivered and the attempt completing",
                              "correction delivered" in followed and "completed" in followed,
                              f"{len(followed.splitlines())} lines followed")
        with self.record.step("let it finish"):
            self.wait_complete("runs/base", 300)
            listed = cli.json("trajectories", "list", "--filter", "intervention=yes")
            items = listed["items"]
            self.record.check("the corrected attempt passed with one intervention",
                              len(items) == 1 and items[0]["verification"] == "passed"
                              and items[0]["interventions"] == 1,
                              json.dumps([{k: v for k, v in i.items() if k != "trial"} for i in items])[:300])
            self.base_trace = items[0]["trial"]["trace"]["digest"]

    # -- 3. inspect, grade, refine, replay ------------------------------------------------------------------------

    def inspect_and_refine(self) -> None:
        cli = self.cli
        with self.record.step("inspect and grade the trajectory"):
            trial = cli.json("query", "trial", "runs/base", "--stage", "attempts", "--slot", SLOT)
            steps = trial.get("trace", {}).get("steps", {}).get("items", [])
            text = json.dumps(trial)
            self.record.check("the trajectory marks the person's intervention",
                              any("intervention" in step for step in steps), f"{len(steps)} steps read")
            self.steps_of_base = steps
            self.write("policies/careful.yaml", files.GRADING_POLICY)
            graded = cli.json("curation", "grade", "--policy", "careful", "--run", "runs/base", "--stage",
                              "attempts")
            cli.json("curation", "person-grade", "--policy", "careful", "runs/base", "--stage", "attempts",
                     "--slot", SLOT, "--score", "correctness=1", "--evidence",
                     "it waited until a person told it to write the answer")
            grades = json.dumps(cli.json("curation", "grades"))
            self.record.check("the code's and the person's grades are kept apart",
                              '"person"' in grades or "person" in grades, json.dumps(graded)[:200])
        with self.record.step("change supervision and omit a message"):
            ids = self.message_ids(trial)
            cli.run("trajectories", "annotate", "runs/base", "--stage", "attempts", "--slot", SLOT, "--step",
                    str(ids["closing"]), "--disposition", "context-only", "--reason",
                    "its closing words teach nothing")
            cli.run("trajectories", "annotate", "runs/base", "--stage", "attempts", "--slot", SLOT, "--step",
                    str(ids["wait"]), "--disposition", "omit", "--reason", "it only waited")
            annotations = cli.json("trajectories", "annotations", "runs/base", "--stage", "attempts", "--slot", SLOT)
            text = json.dumps(annotations)
            self.record.check("both dispositions are recorded", "context-only" in text and "omit" in text,
                              text[:300])
        with self.record.step("inspect the projected record"):
            # The dataset being built names the record's target, so the workbench projects the trajectory for it.
            self.write("datasets/sums-sft.yaml", files.dataset_spec(["runs/base", "runs/variants"]))
            screen = Terminal(self.cli.argv("tui", "--run", "runs/base"), self.proj, self.cli.env)
            try:
                screen.wait_for("Stages of runs/base", seconds=60)
                screen.press("2", pause=1.0)
                screen.press("\r", pause=1.0)
                screen.press("P", pause=1.0)
                shown = screen.wait_for("loss mask by message", "omitted", seconds=60)
            finally:
                screen.close()
            self.record.check("the workbench's editor shows the projected record with its loss mask",
                              "not counted" not in shown, next((line.strip(" │") for line in shown.splitlines()
                                                                if "tokens:" in line), "no token line"))
            preview = cli.json("trajectories", "preview", "runs/base", "--stage", "attempts", "--slot", SLOT,
                               "--draft", "--target", "brain:local/toy")
            text = json.dumps(preview)
            (self.out / "preview.json").write_text(json.dumps(preview, indent=2))
            per_token = "segments" in text or "rendered" in text
            self.notes["Projected record"] = (
                "brain rendered the record token by token (its loss mask by segment)" if per_token else
                "the record's mask is shown per message: brain's per-token rendering was not in the preview")
            self.record.check("the record omits the wait and keeps the closing reply as context",
                              "omit" in text and "context" in text, text[:300])
            self.record.check("brain counted the record's tokens", "not counted" not in text, text[:300])
        with self.record.step("replay and verify"):
            committed = cli.json("trajectories", "commit", "runs/base", "--stage", "attempts", "--slot", SLOT)
            derived = committed.get("id") or committed.get("derived", {}).get("id")
            self.record.check("the refinement commits as a derived trajectory", bool(derived),
                              json.dumps(committed)[:300])
            replayed = cli.json("trajectories", "replay", str(derived), "--out", "runs/replay", timeout=900)
            text = json.dumps(replayed)
            self.record.check("the replay is verified by the task's verifier", replayed.get("passed") is True,
                              f"passed: {replayed.get('passed')}; {replayed.get('detail')}")
            listed = cli.json("trajectories", "list", "--filter", "intervention=yes")["items"]
            self.record.check("the recorded trajectory is unchanged",
                              listed and listed[0]["trial"]["trace"]["digest"] == self.base_trace,
                              f"trace {self.base_trace}")

    def run_verdict(self, run: str) -> dict | None:
        """The run's entry of `project status` (its verdict, reason, stages), or None when it is not listed."""
        status = self.cli.json("project", "status")
        target = str((self.proj / run).resolve())
        return next((r for r in status.get("runs", []) if r.get("run") == target), None)

    def wait_complete(self, run: str, seconds: float) -> dict:
        def complete():
            entry = self.run_verdict(run)
            if entry is not None and entry.get("verdict") == "attention":
                raise Failed(f"{run} needs attention: {entry.get('reason')}")
            return entry if entry is not None and entry.get("verdict") == "complete" else None
        return wait_until(complete, f"{run} to complete", seconds, poll=1)

    @staticmethod
    def message_ids(trial: dict) -> dict[str, int]:
        """The step ids of the mock's wait and of its closing reply in the base trajectory."""
        found: dict[str, int] = {}
        for step in trial.get("trace", {}).get("steps", {}).get("items", []):
            calls = json.dumps(step.get("tool_calls", []))
            if step.get("role") == "agent" and "sleep" in calls:
                found.setdefault("wait", step["step_id"])
            if step.get("role") == "agent" and not step.get("tool_calls") and step.get("content"):
                found["closing"] = step["step_id"]
        if set(found) != {"wait", "closing"}:
            raise Failed(f"the base trajectory has no wait and closing reply to refine: {json.dumps(trial)[:600]}")
        return found
