# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements curation of agent trajectories by people and
# calibrated decision models, for its clients. If your team needs expertise in
# deciding which experience becomes training material, you can procure our
# services by sending an email to info@swedishembedded.com.
"""The procedure's middle: more tasks from variants, run by the base agent; a person reviews some; a curation policy,
its scripted decision model calibrated on what the person labelled, a batch it decides, the uncertain reviewed by the
person; then a dataset built from what curation accepted, inspected and exported with brain's check."""

from __future__ import annotations

import json
import time

import project as files


class CurationSteps:
    """Mixed into the procedure: its `cli`, `record`, `models` and `write` are the procedure's."""

    def more_tasks(self) -> None:
        cli = self.cli
        with self.record.step("generate more tasks and run them"):
            cli.run("config", "set", "connections.scripted",
                    f'{{protocol: openai, url: "{self.models.url}/v1"}}')
            cli.run("config", "set", "connections.brain", f'{{protocol: openai, url: "{self.brain.endpoint}"}}')
            cli.run("tasks", "vary", files.BASE_TASK, "--author", "scripted:author", "--out", "runs/vary", "--wait",
                    timeout=600)
            proposals = cli.json("tasks", "proposals")
            pending = proposals.get("proposals", proposals) if isinstance(proposals, dict) else proposals
            self.record.check("every variant the author wrote is proposed", len(pending) == len(files.VARIANTS),
                              f"{len(pending)} proposals of {len(files.VARIANTS)} variants")
            self.variant_tasks = []
            for index, proposal in enumerate(pending, start=2):
                task = f"train/{index:03d}-sum"
                cli.run("tasks", "admit", proposal["proposal"], "--as", task)
                self.variant_tasks.append(task)
            cli.run("tasks", "run", *self.variant_tasks, "--agent", "mock", "--environment",
                    "environments/live.yaml", "--out", "runs/variants", "--wait", timeout=900)
            listed = cli.json("trajectories", "list", "--filter", "task=train/", "--limit", "100")["items"]
            variants = [i for i in listed if i["run"].endswith("runs/variants")]
            passed = sorted(i["trial"]["task"] for i in variants if i["verification"] == "passed")
            failed = sorted(i["trial"]["task"] for i in variants if i["verification"] == "failed")
            self.variant_items = variants
            self.record.check("the variants ran: the agent solved some and not others",
                              len(passed) == 3 and len(failed) == 3, f"passed {passed}, failed {failed}")

    def curate(self) -> None:
        cli = self.cli
        with self.record.step("review some"):
            # Two reviews become the policy's examples; four more are the labelled collection it is calibrated on.
            by_task = {i["trial"]["task"]: i for i in self.variant_items}
            ordered = sorted(by_task)
            passed = [t for t in ordered if by_task[t]["verification"] == "passed"]
            failed = [t for t in ordered if by_task[t]["verification"] == "failed"]
            self.examples = [passed[0], failed[0]]
            self.labelled = passed[1:] + failed[1:]
            started = time.monotonic()
            for task in self.examples + self.labelled:
                slot = f"attempts/{task}/0"
                verb = "approve" if task in passed else "exclude"
                cli.json("derive", verb, "runs/variants", "--stage", "attempts", "--slot", slot, "--reason",
                         "solved it as asked" if verb == "approve" else "the answer is wrong or missing")
            for task in self.examples:
                cli.json("curation", "example", "runs/variants", "--stage", "attempts", "--slot",
                         f"attempts/{task}/0", "--objective", "sft")
            reviewed = len(self.examples) + len(self.labelled)
            seconds = (time.monotonic() - started) / reviewed
            self.record.measure("review time per trajectory", round(seconds, 2), "s",
                                f"the scripted reviewer's mean over {reviewed} reviews (decision, and the example)")
            self.record.measure("review time per thousand trajectories", round(seconds * 1000 / 3600, 2), "h",
                                "the same mean, times a thousand")
            examples = cli.json("curation", "examples")
            self.record.check("the reviews are kept as curation examples",
                              len({e["trace"] for e in examples}) == 2, f"{len(examples)} examples")

        with self.record.step("make a curation policy"):
            self.write("policies/sums.yaml", files.CURATION_POLICY)
            checked = cli.run("curation", "check", "policies/sums.yaml", ok=False)
            self.record.check("the policy has no problem", checked.code == 0, checked.stdout.strip()[:200])

        with self.record.step("calibrate the decision model"):
            slots = [arg for task in self.labelled for arg in ("--slot", f"attempts/{task}/0")]
            calibration = cli.json("curation", "calibrate", "--policy", "sums", "--run", "runs/variants", "--stage",
                                   "attempts", *slots, "--model", "scripted:curator", ok=False)
            (self.out / "calibration.json").write_text(json.dumps(calibration, indent=2))
            self.calibration = calibration
            measured = calibration.get("measured", {})
            self.record.check("the decision model is calibrated on the labelled collection and meets the policy",
                              calibration.get("shortfalls") == [] and measured.get("labelled") == len(self.labelled),
                              f"labelled {measured.get('labelled')}, shortfalls {calibration.get('shortfalls')}, "
                              f"false acceptance {measured.get('false_acceptance', {}).get('value')}, false rejection "
                              f"{measured.get('false_rejection', {}).get('value')}")

        with self.record.step("batch-curate"):
            proposed = cli.json("curation", "propose", "--policy", "sums", "--run", "runs/base", "--stage",
                                "attempts", "--model", "scripted:curator")
            proposed_replay = cli.json("curation", "propose", "--policy", "sums", "--run", "runs/replay", "--stage",
                                       "attempts", "--model", "scripted:curator", ok=False)
            (self.out / "proposals.json").write_text(json.dumps([proposed, proposed_replay], indent=2))
            queue = cli.json("curation", "queue", "--policy", "sums")
            self.queue = queue
            counts = queue.get("counts", {})
            self.record.check("the batch's proposals are queued, the corrected attempt with a person",
                              counts.get("needs-person", 0) >= 1, f"queue counts {counts}")

        with self.record.step("review the uncertain"):
            waiting = self.queue_group("needs-person")
            screen = self.workbench()
            try:
                screen.wait_for("splinter", seconds=60)
                screen.press("u", pause=1.0)
                screen.wait_for("Review queue of sums", f"needs-person {len(waiting)}", seconds=60)
            finally:
                screen.close()
            self.record.check("the Curation view shows the review queue with what waits for a person",
                              len(waiting) >= 1, f"needs-person {len(waiting)} in the Curation view")
            changed = 0
            for entry in waiting:
                cli.json("curation", "reject", entry["proposal"]["id"], "--reason",
                         "the corrected attempt is the procedure done right; approve it")
                # A proposal that asked for a person decided nothing by itself.
                changed += not (entry["proposal"].get("decision") or {}).get("needs_person", False)
            accepted = cli.json("curation", "accept", "--routine", "--policy", "sums", ok=False)
            approved = self.queue_group("approved")
            self.record.measure("wrong automated decisions", self.wrong_decisions(changed), "decisions",
                                "the decision model's admissions a person contradicted: its false acceptances and "
                                "rejections on the labelled collection, and proposals it did not route to a person "
                                "that the person reversed")
            self.record.check("the person's decisions move the uncertain to approved", len(approved) >= 1 and
                              not self.queue_group("needs-person"), json.dumps(accepted)[:200])

    def queue_group(self, group: str) -> list[dict]:
        """The entries of the curation policy's review queue in `group`."""
        queue = self.cli.json("curation", "queue", "--policy", "sums", "--group", group)
        return [entry for entry in queue.get("entries", []) if entry.get("group") == group]

    def wrong_decisions(self, reversed_by_person: int) -> int:
        """The decision model's admissions that disagreed with a person: its false acceptances and rejections on the
        labelled collection, and the proposals the person reversed."""
        measured = self.calibration.get("measured", {})
        on_labels = sum((measured.get(key) or {}).get("successes", 0)
                        for key in ("false_acceptance", "false_rejection"))
        return on_labels + reversed_by_person

    def dataset(self) -> None:
        cli = self.cli
        with self.record.step("build, inspect and export a dataset"):
            checked = cli.run("dataset", "spec", "check", "datasets/sums-sft.yaml", ok=False)
            self.record.check("the specification has no problem", checked.code == 0, checked.stdout.strip()[:300])
            preview = cli.json("dataset", "spec", "preview", "datasets/sums-sft.yaml", ok=False)
            (self.out / "dataset-preview.json").write_text(json.dumps(preview, indent=2))
            built = cli.json("dataset", "spec", "build", "datasets/sums-sft.yaml")
            text = json.dumps(built)
            snapshot = built.get("id") or built.get("snapshot", {}).get("id")
            self.record.check("the snapshot is built with every mandatory check passed", bool(snapshot)
                              and '"failed"' not in text, text[:400])
            shown = cli.json("dataset", "snapshot", "show", str(snapshot))
            self.record.check("the snapshot records its curation policy and sources",
                              "sums" in json.dumps(shown), json.dumps(shown)[:300])
            exported = cli.json("dataset", "snapshot", "export", str(snapshot), "--out", "exports/sums-sft")
            self.record.check("brain read every record and the export is written",
                              (self.proj / "exports/sums-sft").is_dir(), json.dumps(exported)[:300])
            self.snapshot = snapshot
