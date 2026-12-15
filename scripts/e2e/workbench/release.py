# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements model releases that are trained, judged against
# a capability's requirements and deployed without the system that made them, for
# its clients. If your team needs expertise in shipping fine-tuned local models,
# you can procure our services by sending an email to info@swedishembedded.com.
"""The procedure's end: training on the exported dataset (checked by brain first), the controller killed and the run
recovered, the candidate evaluated on its capability's collections against the base and promoted by its requirements
(`splinter capability evaluate`, no recipe written by hand), then the adapter exported, served by plain brain,
published to a private model repository and its lineage read."""

from __future__ import annotations

import json
import os
import re
import signal
import time
from pathlib import Path

from stack import READY_WAIT_SEC, Failed, free_port, wait_until
from standins import HUB_TOKEN
from terminal import Terminal

EVAL_ENVIRONMENT = """\
schema: splinter.environment/v1
sandbox:
  provider: confined
  resources: { cpus: 2, memory_gb: 4, timeout: 10m }
network: { mode: model-gateway-only }
image: { dockerfile: Dockerfile, workspace: /app }
"""



def evaluate_flags(turns: int) -> list[str]:
    """How the evaluations' arms run: sven against brain under the confined environment, each attempt bounded to
    `turns` turns so a reply that does not end is cut."""
    return ["--environment", "environments/eval.yaml", "--max-turns", str(turns), "--max-completion-tokens", "4096"]


class ReleaseSteps:
    """Mixed into the procedure: its `cli`, `record`, `brain`, `hub` and `write` are the procedure's."""

    def train(self) -> None:
        cli = self.cli
        with self.record.step("configure and start training"):
            budget = self.scenario.training
            training = ["dataset", "snapshot", "train", str(self.snapshot), "--base", self.scenario.target,
                        "--steps", str(budget.steps), "--learning-rate", budget.learning_rate, "--rank",
                        str(budget.rank), "--checkpoint-every", str(budget.checkpoint_every), "--seed", "5", "--out",
                        "runs/trained"]
            planned = cli.json(*training, "--plan")
            (self.out / "training-plan.json").write_text(json.dumps(planned, indent=2))
            validation = planned.get("validation") or {}
            counted = (validation.get("datasets") or {}).get("train") or {}
            self.record.check("brain checks the run before it is queued (validate_only)",
                              counted.get("records", 0) > 0 and validation.get("device_bytes"),
                              f"brain: {counted.get('records')} records, {counted.get('supervised_tokens')} supervised "
                              f"tokens, {validation.get('device_bytes')} bytes on a device, base {validation.get('base')}")
            started = time.monotonic()
            cli.json(*training)
        with self.record.step("watch it"):
            kill_at = budget.kill_at_step
            step = wait_until(lambda: self.training_step(kill_at), f"training step {kill_at}", 1800)
            self.record.check("brain's training steps are followed as they come", step >= kill_at,
                              f"step {step} of {budget.steps}")
            screen = Terminal(cli.argv("tui", "--run", "runs/trained"), self.proj, cli.env)
            try:
                screen.wait_for("Stages of runs/trained", seconds=60)
                screen.press("5", pause=1.0)
                shown = screen.wait_for("Training trained", "loss", seconds=60)
            finally:
                screen.close()
            title = next((line.strip(" ┌─") for line in shown.splitlines() if "Training trained" in line), "")
            self.record.check("the Training view follows the curve", "step" in title, title[:120])
        with self.record.step("kill the controller"):
            before = self.stage_products("runs/trained")
            runs_before, _ = self.brain.training_log()
            pid = self.controller_pid("runs/trained")
            os.kill(pid, signal.SIGKILL)
            wait_until(lambda: True if not Path(f"/proc/{pid}").exists() else None, "the controller to die", 30)
            entry = wait_until(lambda: self.verdict_if("runs/trained", "resumable"), "the run to be resumable", 120)
            self.record.check("the run is resumable after its controller was killed", True,
                              str(entry.get("reason"))[:200])
        with self.record.step("reopen and recover"):
            screen = self.workbench()
            try:
                screen.wait_for("runs/train", "unfinished", seconds=60)
            finally:
                screen.close()
            self.record.check("the workbench reopens and lists the run unfinished", True,
                              "the Runs view lists runs/trained as unfinished")
            recovered = cli.json("project", "recover", "--apply")
            self.record.check("recover restarts the run once", "runs/trained" in json.dumps(recovered),
                              json.dumps(recovered)[:300])
        with self.record.step("finish"):
            self.wait_complete("runs/trained", 3600)
            self.training_seconds = time.monotonic() - started
            after = self.stage_products("runs/trained")
            recomputed = sorted(k for k, v in before.items() if v is not None and after.get(k) != v)
            runs_after, brain_steps = self.brain.training_log()
            new_jobs = runs_after - runs_before
            self.record.measure("work repeated after the controller kill", len(recomputed) + new_jobs, "operations",
                                "committed stages whose product changed after recovery, plus training jobs brain "
                                "was asked for again")
            self.record.check("no committed stage is computed again and brain is not asked for a second job",
                              not recomputed and new_jobs == 0,
                              f"recomputed {recomputed}; {new_jobs} more training jobs")
            steps = self.training_steps()
            self.record.check("brain trained every step once, and the run's curve holds each once",
                              brain_steps == list(range(1, budget.steps + 1)) and sorted(steps) == brain_steps,
                              f"brain took {len(brain_steps)} steps ({len(set(brain_steps))} distinct); the curve "
                              f"holds {len(steps)}")

    def training_steps(self) -> list[int]:
        """Every optimiser step brain reported for the training stage, committed or still training."""
        steps: list[int] = []
        page = 1
        while True:
            progress = self.cli.json("query", "progress", "runs/trained", "--stage", "trained", "--page", str(page),
                                     "--page-size", "1000", ok=False)
            points = progress.get("points") or {} if isinstance(progress, dict) else {}
            steps += [p["step"] for p in points.get("items", []) if isinstance(p, dict) and "step" in p]
            if not points.get("next"):
                return steps
            page += 1

    def training_step(self, at_least: int) -> int | None:
        steps = self.training_steps()
        return max(steps) if steps and max(steps) >= at_least else None

    def verdict_if(self, run: str, verdict: str) -> dict | None:
        entry = self.run_verdict(run)
        return entry if entry is not None and entry.get("verdict") == verdict else None

    def controller_pid(self, run: str) -> int:
        entry = self.run_verdict(run) or {}
        lease = entry.get("lease") or {}
        found = re.search(r":(\d+)@pid:", str(lease.get("owner", "")))
        if not found or not lease.get("live"):
            raise Failed(f"no live controller holds {run}: {json.dumps(lease)[:300]}")
        pid = int(found.group(1))
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if not command or not command[0].endswith(b"splinter"):
            raise Failed(f"process {pid} is not the run's controller: {command[:3]}")
        return pid

    def stage_products(self, run: str) -> dict[str, str | None]:
        entry = self.run_verdict(run) or {}
        return {stage.get("key"): stage.get("product") for stage in entry.get("stages", [])}

    def evaluate_and_promote(self) -> None:
        cli = self.cli
        # seed: the plans' seed, drawn here and given to both evaluations so the second reuses the first's.
        seed = str(int.from_bytes(os.urandom(4), "little"))
        evaluate_args = evaluate_flags(self.scenario.eval_turns)
        with self.record.step("evaluate on unseen tasks, measure retention, compare with the base"):
            self.write("environments/eval.yaml", EVAL_ENVIRONMENT)
            evaluate = ["capability", "evaluate", "sums", "--candidate", "runs/trained#trained", "--promote",
                        *evaluate_args, "--seed", seed, "--out", "runs/evaluated"]
            planned = cli.json(*evaluate, "--plan")
            (self.out / "evaluation-plan.json").write_text(json.dumps(planned, indent=2))
            kinds = {e["kind"]: e["stage"] for e in planned.get("evaluations", [])}
            self.record.check("the evaluation is generated from the capability: each kind of collection against the "
                              "base, and a promotion by its requirements",
                              {"held-out", "transfer", "retention"} <= set(kinds) and planned.get("promotion")
                              and planned.get("baseline") == "trained-base",
                              f"stages {kinds}, promotion {planned.get('promotion')}, against {planned.get('baseline')}, "
                              f"plans {[p['path'] for p in planned.get('plans', [])]}")
            started = cli.json(*evaluate)
            self.gate_stage = started.get("promotion") or "release"
            self.wait_complete("runs/evaluated", 3600)
            kept = (self.proj / "runs/evaluated/recipe.yaml").read_text()
            self.record.check("the run keeps the generated recipe", kept == planned.get("recipe"),
                              f"runs/evaluated/recipe.yaml, {len(kept)} bytes")
            evaluations = cli.json("query", "evaluations", "runs/evaluated")
            (self.out / "evaluations.json").write_text(json.dumps(evaluations, indent=2))
            text = json.dumps(evaluations)
            self.record.check("the candidate and the base are each measured on held-out, transfer and retention "
                              "tasks", all(f'"{stage}"' in text for stage in kinds.values()), text[:400])
            self.evaluations = evaluations
            self.measure_evaluations(evaluations, kinds)
        with self.record.step("promote when every requirement is met"):
            gate = json.loads((self.proj / "runs/evaluated" / self.gate_stage / "release.json").read_text())
            (self.out / "gate.json").write_text(json.dumps(gate, indent=2))
            status = cli.json("capability", "status", "sums")
            (self.out / "capability-status.json").write_text(json.dumps(status, indent=2))
            promoted = bool(gate.get("promoted") or gate.get("release"))
            judged = json.dumps(gate.get("requirements") or gate)
            failed = '"failed"' in judged or '"unmeasured"' in judged
            if promoted:
                self.record.check("the capability's requirements are met and the gate promotes", not failed,
                                  judged[:400])
            else:
                self.record.check("the gate refuses a candidate whose requirements are not met, with its evidence",
                                  failed and "min_pass_rate" in judged, judged[:400])
            # The release path needs a promoted candidate whatever the gate decided: a promotion that requires only
            # that nothing was lost, held to the capability's retention limit, over the same evaluations.
            before = self.stage_products("runs/evaluated")
            released = cli.json("capability", "evaluate", "sums", "--candidate", "runs/evaluated#trained",
                                "--promote", "--requires", "retention", *evaluate_args, "--seed", seed, "--out",
                                "runs/released")
            (self.out / "release-plan.json").write_text(json.dumps(released, indent=2))
            self.release_stage = released.get("promotion") or ""
            self.wait_complete("runs/released", 1800)
            after = self.stage_products("runs/released")
            reused = [k for k, v in before.items() if v is not None and after.get(k) == v]
            recomputed = sorted(k for k, v in before.items() if v is not None and after.get(k) not in (None, v))
            self.record.check("the release over the same evaluations computes none of them again",
                              not recomputed and all(stage in reused for stage in kinds.values())
                              and self.release_stage.startswith("release-"),
                              f"reused {sorted(reused)}; recomputed {recomputed}; promotion {self.release_stage}")
            self.promoted = promoted
            judged_candidates = gate.get("candidates") or [{}]
            whys = "; ".join(f"{r.get('requirement')}: {r.get('why')}"
                             for r in gate.get("requirements") or judged_candidates[0].get("requirements") or [])
            self.notes["The capability's gate"] = (
                f"The candidate was promoted: every requirement was met ({whys})." if promoted else
                "The gate refused the candidate, each requirement judged with the evaluation that decided it "
                f"(gate.json): {whys}. The release below (`{self.release_stage}` of runs/released, `capability "
                "evaluate --promote --requires retention`) is held to the capability's retention limit alone, over "
                "the same evaluations, so the release path runs on the same candidate.")

    def measure_evaluations(self, evaluations: dict, kinds: dict[str, str]) -> None:
        """Transfer, retention and the improvement per training record, from the candidate's evaluations against the
        base; one not measured is said so, never 0."""
        by_stage = {e.get("stage"): e for e in evaluations.get("evaluations", [])}

        def arm(measured: dict) -> str:
            rate = measured.get("pass_rate") or {}
            return f"{rate.get('successes')}/{rate.get('total')}"

        def shown(stage: str) -> str:
            e = by_stage[stage]
            return f"candidate {arm(e.get('candidate_arm') or {})} against the base's {arm(e.get('baseline') or {})}"

        for name, kind in (("transfer to unseen tasks", "transfer"), ("retention", "retention")):
            difference = (by_stage.get(kinds.get(kind)) or {}).get("difference")
            if difference is None:
                self.record.unmeasured(name, f"no {kind} evaluation measured a difference")
            else:
                self.record.measure(name, round(difference, 4), "pass-rate difference",
                                    f"{kinds[kind]}: {shown(kinds[kind])}")
        planned = json.loads((self.out / "training-plan.json").read_text())
        records = ((planned.get("validation") or {}).get("datasets") or {}).get("train", {}).get("records")
        held = (by_stage.get(kinds.get("held-out")) or {}).get("difference")
        if held is None or not records:
            self.record.unmeasured("improvement per training record", "no held-out difference or record count")
        else:
            self.record.measure("improvement per training record", round(held / records, 6),
                                "pass-rate difference per record",
                                f"held-out difference {held:+.4f} over {records} training records ({shown(kinds['held-out'])})")

    def release(self) -> None:
        cli = self.cli
        with self.record.step("export the adapter"):
            release = f"runs/released#{self.release_stage}"
            screen = Terminal(cli.argv("tui", "--run", "runs/released"), self.proj, cli.env)
            try:
                screen.wait_for("Stages of runs/released", seconds=60)
                screen.press("7", pause=1.0)
                gate = "promoted it" if self.promoted else "did not promote it"
                shown = screen.wait_for(f"release {self.gate_stage} {gate}",
                                        f"release {self.release_stage} promoted it", "capability sums judged",
                                        seconds=60)
                screen.press("m", pause=1.0)
                screen.wait_for("Evaluate it on a capability", seconds=30)
                screen.press("\x1b", pause=0.5)
                screen.press("G", pause=1.0)
                screen.press("m", pause=1.0)
                screen.wait_for("Export its adapter", "Publish it to a model repository", seconds=30)
                screen.press("\x1b", pause=0.5)
            finally:
                screen.close()
            rows = [line for line in shown.splitlines() if " trained " in f" {line} " and "candidate" in line]
            # An agent that brings its own model is named as such; a served model's records are the base's own.
            named = "with the model it brings" in shown or not self.scenario.brings_model
            self.record.check("the Models view lists the candidate once, every release's decision under it, and "
                              "names the agent whose model made its records",
                              len(rows) == 1 and "purpose not recorded" not in shown
                              and "another model's: )" not in shown and named,
                              f"candidate rows {len(rows)}; both decisions shown")
            self.record.check("the Models view offers a candidate's evaluation and a release's export and "
                              "publication", True, "Models view of runs/released, the candidate's and the "
                              "release's menus")
            exported = cli.json("release", "export", release, "--out", str(self.out / "export"))
            (self.out / "export.json").write_text(json.dumps(exported, indent=2))
            manifest = self.out / "export" / "adapter-manifest.json"
            digest = json.loads(manifest.read_text())["digest"] if manifest.is_file() else ""
            released = json.dumps(exported.get("model", {}).get("adapter", {}))
            self.record.check("the export holds the adapter under the released digest, its manifest and evidence",
                              bool(digest) and digest in released and (self.out / "export/release.json").is_file()
                              and (self.out / "export/evaluation.json").is_file(), f"adapter {digest}")
            self.adapter_digest = digest
        with self.record.step("serve it on plain brain"):
            port = free_port()
            work = self.out / "plain-brain"
            work.mkdir()
            ready = work / "ready"
            if self.brain.hardware.card:
                # One card holds one server: the stack's is done once the release is exported.
                self.brain.stop()
                self.card_released = time.monotonic()
            server = self.processes.spawn(
                [str(self.binaries.brain), *self.brain.hardware.flags(), "serve", "--openai",
                 f"127.0.0.1:{port}", "--models-dir", str(work / "empty-store"), "--checkpoint",
                 str(self.brain.base), "--serve-adapters", str(self.out / "export"), "--api-key-file",
                 str(self.brain.key_file), "--runtime-dir", str(work), "--ready-file", str(ready)],
                work / "brain.log")
            (work / "empty-store").mkdir()
            wait_until(lambda: True if ready.exists() else (None if server.poll() is None else
                                                            self._plain_died(work)), "plain brain", 300)
            listed = wait_until(lambda: self._served_adapter(port, digest), "the exported adapter to be served",
                                180)
            reply = self._ask(port, listed)
            self.record.check("plain brain serves the exported adapter under the released digest and answers",
                              bool(reply), f"{listed} answered {len(reply)} characters")
        with self.record.step("publish to a private model repository"):
            token = self.out / "hub-token"
            token.write_text(HUB_TOKEN)
            published = cli.json("publish", "model", release, "--repo", "qualification/sums",
                                 "--hub-endpoint", self.hub.url, "--token-file", str(token))
            (self.out / "publish.json").write_text(json.dumps(published, indent=2))
            repo = self.hub.repos.get("models/qualification/sums")
            self.record.check("the release is committed to a private model repository with its card",
                              repo is not None and repo["private"] and any(
                                  name.lower() == "readme.md" for name in self.hub.head("models/qualification/sums")),
                              f"files: {sorted(self.hub.head('models/qualification/sums')) if repo else 'none'}")
        with self.record.step("inspect the release's lineage"):
            observed = cli.json("observe", "runs/released", "--seed", "1")
            (self.out / "lineage.json").write_text(json.dumps(observed, indent=2))
            generations = observed[0].get("generations", []) if observed else []
            released = next((g for g in generations
                             if (g.get("release") or {}).get("stage") == self.release_stage), {})
            promoted = (released.get("release") or {}).get("promoted")
            candidate = next((c for c in released.get("candidates", []) if c.get("stage") == promoted), {})
            sources = sorted(s.get("stage") for s in (candidate.get("data") or {}).get("sources", []))
            snapshot = cli.json("dataset", "snapshot", "show", str(self.snapshot))
            self.record.check("the release leads to its candidate, its training, its dataset and the attempts it "
                              "came from", promoted == "trained" and candidate.get("training") is not None
                              and sources == ["runs/base/attempts", "runs/variants/attempts"]
                              and snapshot.get("id") == self.snapshot,
                              f"release promoted {promoted}; its dataset drew from {sources}; snapshot "
                              f"{snapshot.get('id')} records policy {((snapshot.get('record') or {}).get('curation') or {}).get('policy')}")

    def _plain_died(self, work: Path):
        raise Failed(f"plain brain exited; see {work / 'brain.log'}")

    def _served_adapter(self, port: int, digest: str) -> str | None:
        import urllib.request
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers={
            "Authorization": f"Bearer {self.brain.key_file.read_text()}"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            models = json.loads(answer.read())["data"]
        for model in models:
            if (model.get("adapter") or {}).get("digest") == digest or digest in json.dumps(model):
                return model["id"]
        return None

    def _ask(self, port: int, model: str) -> str:
        import urllib.request
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Add 2 and 3."}],
                           "max_tokens": 8}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={
            "Authorization": f"Bearer {self.brain.key_file.read_text()}", "content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=READY_WAIT_SEC) as answer:
            message = json.loads(answer.read())["choices"][0]["message"]
        # A reasoning model may spend a short reply on its reasoning, which brain returns apart from the content.
        return message.get("content") or message.get("reasoning_content") or message.get("reasoning") or ""
