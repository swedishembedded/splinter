#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements evidence pipelines that normalise every paired model comparison of an experiment into
# one audited schema, for its clients. If your team needs expertise in tracing a published number to the measurement
# behind it, you can procure our services by sending an email to info@swedishembedded.com.
"""The paper's evidence as one list of comparisons in a common schema, with the invariants that fail the build.

Every paired comparison of data/ becomes one record: which protocol produced it, the unit its recorded test was computed
over, the counts of both arms, the recorded test, what the registered task-level test is or can be bounded to, and one of
the five outcomes of paper_stats. Protocols:

  A     the initial iterated loop (loop/loop.json): a fresh adapter from the base at every generation.
  B     the revised loop (loop/rerun-*.json): continues the champion's adapter, explicit retention margin.
  B-R   training-seed replications of single steps of B (loop/seed-replicates.json).
  arms  the registered training-material arms on generation 1's data (decision/*.json).
  practice  the exploratory measurement on hand-written practice tasks (retention/retention.json): read as retention
            (practice/...) and, by the same recorded test over tasks, as a gain over the base (practice-transfer/...).
  lua   the Lua run (rsi5-groups-G.json, the examiner's signed group verdict).

The unit of each recorded test was established from the software that computed it, not from the files' own `test` field:
loop.json, decision/*.json and retention.json come from the evidence dataset's analysis/decide.py `compare` (per task,
passes of one arm minus the other's; sign test over tasks). rerun-*.json and seed-replicates.json hold the evaluation
stage's own statistics, splinter 578cfec9b crates/factory/src/run/eval.rs `decide` (lines 344-393), which pairs trials by
(task, attempt slot): their wins and losses count attempt slots, although both files' `test` field says "over tasks".
Per-task outcomes of those stages are in no published or committed evidence, so their task-level tests are bounded
(paper_stats.task_sign_bounds), never taken from the recorded p.

usage: paper_evidence.py DATA_DIR   (validates; prints the comparisons as JSON)"""

from __future__ import annotations

import json
import math
import os
import sys

import paper_stats as st
import rsi5_criteria

ATTEMPTS = 4          # attempts per task, registered for every Vim evaluation
EXAMS = 100           # hand-written Vim exams
BOUND = 0.02          # registered bound on uncounted (infrastructure) slots
MARGIN = 0.05         # retention margin of the revised protocol's release (splinter retention_margin)
SLOT = "attempt slot"
TASK = "task"
POOLED = "attempt slot, summed over training seeds"
FAMILY = "program family and lineage"
ARM_LABEL = {"b": "all verified", "c": "one per task", "d": "productive actions", "f": "shuffled requests",
             "g": "outcome first", "s": "learner only"}
STAGE_SCOPE = "evaluation stage (both arms)"
ARM_SCOPE = "evaluation arm"


class EvidenceError(AssertionError):
    """The evidence breaks an invariant the paper's statistics rest on."""


def side(passed, counted, scheduled=None) -> dict:
    return {"passed": passed, "counted": counted, "scheduled": scheduled}


def comparison(cid: str, protocol: str, purpose: str, unit: str, evidence: str, **fields) -> dict:
    c = {"id": cid, "protocol": protocol, "purpose": purpose, "unit": unit, "evidence": evidence, "model": None,
         "generation": None, "seed": None, "against": None, "tasks": None, "attempts_per_task": None, "candidate": None,
         "baseline": None, "wins": None, "losses": None, "p_recorded": None, "diff": None, "interval": None,
         "interval_kind": None, "attempt_interval": None, "uncounted": 0, "bound_scope": None, "uncounted_share": 0.0,
         "excluded": False, "exceeds_bound_per_arm": False, "task_p": None, "task_p_low": None, "task_p_high": None,
         "reverse_p_high": None, "alpha": st.ALPHA, "family": None, "outcome": None, "registered": False,
         "promoted": None, "gate_passed": None, "decision_recorded": None, "diff_recorded": None, "shared_baseline": None, "seeds": None,
         "seeds_positive": None, "seeds_negative": None, "metadata_test": None, "note": None}
    c.update(fields)
    return c


def rate_diff(c: dict) -> float:
    a, b = c["candidate"], c["baseline"]
    return a["passed"] / a["counted"] - b["passed"] / b["counted"]


def bound_tasks(c: dict) -> None:
    """Fill what the task-level sign test is: the recorded p when the test was over tasks, bounds when it was over
    attempt slots, nothing when the counts are sums over seeds (no test over tasks exists for them)."""
    if c["unit"] == TASK:
        c["task_p"] = c["task_p_low"] = c["task_p_high"] = st.sign_p(c["wins"], c["losses"])
        c["reverse_p_high"] = st.sign_p(c["losses"], c["wins"])
    elif c["unit"] == SLOT:
        b = st.task_sign_bounds(c["tasks"], c["attempts_per_task"], c["wins"], c["losses"])
        c["task_p_low"], c["task_p_high"] = b["p_low"], b["p_high"]
        c["reverse_p_high"] = st.task_sign_bounds(c["tasks"], c["attempts_per_task"], c["losses"], c["wins"])["p_high"]


def decide(comparisons: list[dict]) -> None:
    """Every comparison's outcome. Exam comparisons of one family (a protocol and model size) are decided with Holm over
    the upper bounds of their task-level p-values, which is conservative; the others at alpha."""
    families: dict[str, list[dict]] = {}
    for c in comparisons:
        if c["family"] and c["task_p_high"] is not None and not c["excluded"]:
            families.setdefault(c["family"], []).append(c)
    holm_ok = {}
    for members in families.values():
        for c, up, down in zip(members, st.holm([c["task_p_high"] for c in members]),
                               st.holm([c["reverse_p_high"] for c in members])):
            holm_ok[c["id"]] = (up, down)
    for c in comparisons:
        if c["excluded"]:
            c["outcome"] = "excluded"
        elif c["purpose"] == "retention":
            c["outcome"] = st.retention_outcome(interval=c["interval"], margin=MARGIN, excluded=False)
            if c["interval"] is None and c["reverse_p_high"] is not None and c["reverse_p_high"] <= st.ALPHA:
                c["outcome"] = "regression supported"
        elif c["unit"] == FAMILY or c["interval_kind"] == "task bootstrap, two-sided secondary":
            c["outcome"] = st.interval_outcome(c["interval"], False)
        elif c["task_p_high"] is None:
            c["outcome"] = "inconclusive"
        elif c["id"] in holm_ok:
            up, down = holm_ok[c["id"]]
            c["outcome"] = "improvement supported" if up else "regression supported" if down else "inconclusive"
        else:
            c["outcome"] = st.improvement_outcome(p_low=c["task_p_low"], p_high=c["task_p_high"],
                                                  reverse_p_high=c["reverse_p_high"], alpha=c["alpha"], excluded=False)


def retention_gate(c: dict) -> bool:
    """The revised protocol's retention gate as its release applied it (splinter 578cfec9b
    crates/factory/src/run/release.rs `retention`): not a loss its sign test finds significant, a point difference not
    below -margin, and at most the bound of uncounted slots. A point rule, not a non-inferiority test. The difference
    is the one the evaluation stage recorded, over the attempt slots both models have a verdict for."""
    lost = st.sign_p(c["losses"], c["wins"]) < st.ALPHA
    return not lost and c["diff_recorded"] >= -MARGIN and c["uncounted_share"] <= BOUND


def target_gate(c: dict) -> bool:
    """The release's target gate (release.rs `gate`, `improved_within`): the stage's sign test below alpha with a
    positive difference and at most the bound of uncounted slots."""
    return c["p_recorded"] < st.ALPHA and c["diff_recorded"] > 0 and c["uncounted_share"] <= BOUND


def protocol_a(loop: dict) -> list[dict]:
    out = []
    ev = "data/vim-transfer/loop/loop.json"

    def first(cid, e, model, seed_note):
        v = e["vs_base"]
        c = comparison(f"{cid}/exam", "A", "exam", TASK, ev, model=model, generation=1, against="base", tasks=EXAMS,
                       attempts_per_task=ATTEMPTS, candidate=side(e["passes"], e["attempts"], EXAMS * ATTEMPTS),
                       baseline=side(e["base_passes"], e["base_attempts"], e["base_attempts"] + e["base_infrastructure"]),
                       wins=v["wins"], losses=v["losses"], p_recorded=v["p_one_sided"], diff=v["diff"],
                       interval=tuple(v["ci95"]), interval_kind="task bootstrap", uncounted=e["base_infrastructure"],
                       bound_scope=ARM_SCOPE, registered=True, family=f"A/{model}/exam", note=seed_note,
                       exams_solved=e["exams_solved"])
        out.append(c)
        h = e.get("release_heldout")
        if h:
            tasks = h["attempts"] // ATTEMPTS
            out.append(comparison(f"{cid}/target", "A", "target", TASK, ev, model=model, generation=1, against="base",
                                  tasks=tasks, attempts_per_task=ATTEMPTS,
                                  candidate=side(h["passes"], h["attempts"], tasks * ATTEMPTS),
                                  baseline=side(h["base_passes"], h["base_attempts"], tasks * ATTEMPTS),
                                  wins=h["wins"], losses=h["losses"], p_recorded=h["p_one_sided"],
                                  uncounted=tasks * ATTEMPTS - h["base_attempts"], bound_scope=ARM_SCOPE, note=seed_note))

    for model, gens in loop["sizes"].items():
        for e in gens:
            g = e["generation"]
            if e.get("against") != "champion":
                first(f"A/{model}/g{g}", e, model, "the promoted seed")
                for r in e["replicates"]:
                    first(f"A/{model}/g{g}.{r['fork'].rsplit('-', 1)[1]}", r, model, "training-seed replicate, not promoted")
                continue
            for part, purpose, name in (("exam", "exam", "exam"), ("heldout", "target", "target"),
                                        ("forget", "retention", "retention-g1")):
                x = e[part]
                tasks = x["attempts"] // ATTEMPTS
                out.append(comparison(
                    f"A/{model}/g{g}/{name}", "A", purpose, TASK, ev, model=model, generation=g, against="generation 1",
                    tasks=tasks, attempts_per_task=ATTEMPTS, candidate=side(x["passes"], x["attempts"], tasks * ATTEMPTS),
                    baseline=side(x["champion_passes"], x["champion_attempts"], tasks * ATTEMPTS), wins=x["wins"],
                    losses=x["losses"], p_recorded=x["p_one_sided"], diff=x["diff"], interval=tuple(x["ci95"]),
                    interval_kind="task bootstrap", uncounted=x["uncounted"], bound_scope=ARM_SCOPE,
                    registered=part == "exam", family=f"A/{model}/exam" if part == "exam" else None,
                    promoted=e["promoted"] if part == "heldout" else None,
                    note="retention margin applied post hoc: this protocol registered none" if part == "forget" else None))
    return out


def slot_comparison(cid, protocol, purpose, e_base, e_cand, e, ev, **fields) -> dict:
    """A comparison from an evaluation stage's own statistics: counts per arm and a sign test over paired slots."""
    trials = e_base[2]
    c = comparison(cid, protocol, purpose, SLOT, ev, tasks=trials // ATTEMPTS, attempts_per_task=ATTEMPTS,
                   candidate=side(*e_cand), baseline=side(*e_base), wins=e["wins"], losses=e["losses"],
                   p_recorded=e["p_one_sided"], uncounted=e["unpaired_slots"], bound_scope=ARM_SCOPE, **fields)
    c["attempt_interval"] = st.newcombe(e_cand[0], e_cand[1], e_base[0], e_base[1])
    return c


def protocol_b(rerun: dict, model: str) -> list[dict]:
    out = []
    ev = f"data/vim-transfer/loop/rerun-{model.lower()}.json"
    for g in rerun["generations"]:
        n = g["generation"]
        for e in g["evaluations"]:
            b, a = e["baseline"], e["candidate"]
            against = "base" if not b["model"].startswith("champion:") else "generation " + b["model"].rsplit("-g", 1)[1]
            purpose = "retention" if e["purpose"].startswith("retention") else e["purpose"]
            c = slot_comparison(f"B/{model}/g{n}/{e['purpose']}", "B", purpose, (b["passed"], b["counted"], b["trials"]),
                                (a["passed"], a["counted"], a["trials"]), e, ev, model=model, generation=n,
                                against=against, registered=purpose == "exam",
                                family=f"B/{model}/exam" if purpose == "exam" else None,
                                decision_recorded=e["decision"], metadata_test=rerun["test"],
                                promoted=g["promoted"] if purpose == "target" else None)
            # The stage recorded its difference over the slots both models have a verdict for (the release rule read
            # that one). The paper prints each model's rate over its own counted attempts, so its difference is theirs.
            c["diff"], c["diff_recorded"] = rate_diff(c), e["difference"]
            out.append(c)
    return out


def protocol_br(reps: dict) -> list[dict]:
    out = []
    ev = "data/vim-transfer/loop/seed-replicates.json"
    for step in reps["steps"]:
        model, n = step["size"], step["generation"]
        seeds = [s for s in step["seeds"] if s["seed"] not in step["unfinished"]]
        for name, pooled in step["evaluations"].items():
            purpose = "retention" if name.startswith("retention") else name
            per = []
            for s in seeds:
                e = s["evaluations"][name]
                trials = e["baseline"][1] + e["unpaired_slots"]
                c = slot_comparison(f"B-R/{model}/g{n}/s{s['seed']}/{name}", "B-R", purpose, (*e["baseline"], trials),
                                    (*e["candidate"], trials), e, ev, model=model, generation=n, seed=s["seed"],
                                    against="the step's champion", metadata_test=reps["test"],
                                    note="the lineage's own run" if s["seed"] == 1 else None)
                c["diff"] = rate_diff(c)
                per.append(c)
            base = per[0]["baseline"]
            cand = side(sum(c["candidate"]["passed"] for c in per), sum(c["candidate"]["counted"] for c in per),
                        sum(c["candidate"]["scheduled"] for c in per))
            out += per
            out.append(comparison(
                f"B-R/{model}/g{n}/pooled/{name}", "B-R", purpose, POOLED, ev, model=model, generation=n,
                against="the step's champion", tasks=per[0]["tasks"], attempts_per_task=ATTEMPTS, candidate=cand,
                baseline=dict(base), wins=pooled["wins"], losses=pooled["losses"], p_recorded=pooled["p_one_sided"],
                diff=cand["passed"] / cand["counted"] - base["passed"] / base["counted"],
                shared_baseline=all(c["baseline"] == base for c in per), seeds=len(per),
                seeds_positive=sum(c["candidate"]["passed"] > c["baseline"]["passed"] for c in per),
                seeds_negative=sum(c["candidate"]["passed"] < c["baseline"]["passed"] for c in per),
                metadata_test=reps["test"], unfinished=list(step["unfinished"]),
                note="sums of the seeds' slot-level wins and losses against one champion measurement: the same tasks "
                     "and the same champion outcomes enter once per seed, so the recorded p is not a test"))
    return out


def arms(dec: dict, sec: dict, eval_name: str, purpose: str, ev_dir: str) -> list[dict]:
    out = []
    ev = f"{ev_dir}/decision-eval-{eval_name}.json"
    per_arm_worst = {}
    for fork, r in sec["per_seed"].items():
        a = fork.split("-")[1]
        worst = max(v["infrastructure"] / (v["attempts"] + v["infrastructure"]) for v in r.values())
        per_arm_worst[a] = max(per_arm_worst.get(a, 0.0), worst)
    for a, s in dec["arms"].items():
        stage = max(s["infrastructure_slots"])
        common = dict(model="4B", generation=1, attempts_per_task=ATTEMPTS, uncounted=stage, bound_scope=STAGE_SCOPE,
                      candidate=side(s["passes"], s["attempts"]),
                      exceeds_bound_per_arm=per_arm_worst.get(a, 0.0) > BOUND, arm=ARM_LABEL[a])
        r = dec["primary"].get(a)
        if r:
            out.append(comparison(
                f"arms/{a}/{purpose}", "arms", purpose, TASK, ev, against="paired base", tasks=r["tasks"],
                baseline=side(s["base_passes"], s["base_attempts"], s["seeds"] * r["tasks"] * ATTEMPTS),
                wins=r["wins"], losses=r["losses"],
                p_recorded=r["p"], diff=r["diff"], interval=tuple(r["ci95"]), interval_kind="task bootstrap",
                registered=eval_name == "exam" and a != "s", family="arms/exam" if eval_name == "exam" and a != "s" else None,
                holm_recorded=r.get("significant_holm"), tasks_solved=s["tasks_solved"], **common))
        v = dec["vs_control"].get(a)
        if v:
            f = dec["arms"]["f"]
            out.append(comparison(
                f"arms/{a}/{purpose}-vs-control", "arms", purpose, TASK, ev, against="shuffled-request control",
                tasks=v["tasks"], baseline=side(f["passes"], f["attempts"]), wins=v["wins"], losses=v["losses"],
                p_recorded=v["p"], diff=v["diff"], interval=tuple(v["ci95"]), interval_kind="task bootstrap",
                registered=eval_name == "exam", **common))
    sec_ev = f"{ev_dir}/secondary-eval-{eval_name}.json"
    for k, r in {**sec.get("secondary", {}), **sec.get("exploratory", {})}.items():
        x, y = k.split("-vs-")
        s = dec["arms"][x]
        other = side(dec["arms"][y]["passes"], dec["arms"][y]["attempts"]) if y in dec["arms"] else \
            side(s["base_passes"], s["base_attempts"])
        out.append(comparison(
            f"arms/{k}/{purpose}", "arms", purpose, TASK, sec_ev, model="4B", generation=1, against=ARM_LABEL.get(y, y),
            tasks=r["tasks"], attempts_per_task=ATTEMPTS, candidate=side(s["passes"], s["attempts"]), baseline=other,
            wins=r["wins"], losses=r["losses"], p_recorded=r["p"], p_two_sided=r["p_two_sided"], diff=r["diff"],
            interval=tuple(r["ci95"]), interval_kind="task bootstrap, two-sided secondary",
            uncounted=max(s["infrastructure_slots"]), bound_scope=STAGE_SCOPE, arm=ARM_LABEL[x],
            note="secondary or exploratory: registered as never a claim when not significant"))
    return out


def practice(ret: dict) -> list[dict]:
    out = []
    for key, parts in ret["candidates"].items():
        infra = parts["infrastructure"]
        for part in ("all", "exercises", "composites"):
            r = parts[part]
            whole = part == "all"
            out.append(comparison(
                f"practice/{key}/{part}", "practice", "retention", TASK, "data/vim-transfer/retention/retention.json",
                model="8B" if key.startswith("8b") else "4B", generation=1, against="paired base", tasks=r["tasks"],
                attempts_per_task=ATTEMPTS,
                candidate=side(r["passes"], r["attempts"]), baseline=side(r["base_passes"], r["base_attempts"]),
                wins=r["task_wins"], losses=r["task_losses"], p_recorded=r["p_one_sided"], diff=r["diff"],
                interval=tuple(r["ci95"]), interval_kind="task bootstrap",
                uncounted=max(infra.values()) if whole else 0, bound_scope=ARM_SCOPE,
                note="exploratory; margin and bound applied post hoc; counts are over the tasks both arms counted"))
        a = parts["all"]
        out.append(comparison(
            f"practice-transfer/{key}", "practice-transfer", "practice", TASK, "data/vim-transfer/retention/retention.json",
            model="8B" if key.startswith("8b") else "4B", generation=1, against="paired base", tasks=a["tasks"],
            attempts_per_task=ATTEMPTS, candidate=side(a["passes"], a["attempts"]),
            baseline=side(a["base_passes"], a["base_attempts"]), wins=a["task_wins"], losses=a["task_losses"],
            p_recorded=a["p_one_sided"], diff=a["diff"], interval=tuple(a["ci95"]), interval_kind="task bootstrap",
            uncounted=max(infra.values()), bound_scope=ARM_SCOPE, family="practice",
            note="exploratory: the recorded one-sided sign test over tasks of the retention measurement, read as a gain "
                 "over the base; Holm over the evaluations within the bound"))
    return out


YARDSTICK_ARM = "g"   # the training-material condition on the iterative protocol's kind of task (outcome first)
MATERIAL_ARMS = ("b", "c", "d", "g")


def projection(comparisons: list[dict]) -> dict:
    """What the first generation's ratio of examination gain to held-out gain predicts for the later steps of the
    iterative protocol, and what its examination can detect. Post hoc and descriptive: no test, nothing registered.
    Every gain is the difference of the two pass rates the paper prints (each over its own counted attempts).

    ratios: per model size, the first generation's examination gain over its held-out gain in the iterative protocol
    (one run against the base), marked when that examination is excluded from claims. material: the same ratio for each
    condition of the training-material experiment with content (three seeds pooled), supported when both of its
    comparisons are. yardstick: the lowest and highest first-generation ratio on outcome-first tasks that is not from
    an excluded evaluation (the iterative protocol's eligible size and the outcome-first condition); an excluded
    evaluation's ratio is reported beside them and never used.
    steps: per later step, the held-out gain and the examination gain averaged over the step's training seeds (each
    against the one champion measurement they share), the examination gain the yardstick predicts (low and high), the
    lowest and highest seed, the 95% interval of the single run's examination difference with attempts taken as
    independent and the pairing ignored (a task-level interval may be wider or narrower), and the resolution of the
    single run's paired comparison from the discordant attempt slots its stage recorded: the difference it detects at
    one-sided alpha with power 0.8, and the tasks at ATTEMPTS attempts needed to detect the predicted gains. Slots are
    taken as independent there, so the detectable difference and the tasks needed are lower bounds.
    repeats: an accepted candidate's examination passes as measured in its own stage and again as the reference of the
    next stage that uses it: two readings of one adapter."""
    by = {c["id"]: c for c in comparisons}
    ratios, material, steps, repeats = {}, {}, [], []
    for a in MATERIAL_ARMS:
        exam, target = by[f"arms/{a}/exam"], by[f"arms/{a}/target"]
        material[a] = {"label": ARM_LABEL[a], "exam_gain": rate_diff(exam), "heldout_gain": rate_diff(target),
                       "ratio": rate_diff(exam) / rate_diff(target),
                       "supported": exam["outcome"] == target["outcome"] == "improvement supported"}
    for model in ("8B", "4B"):
        exam, target = by[f"B/{model}/g1/exam"], by[f"B/{model}/g1/target"]
        ratios[model] = {"ratio": exam["diff"] / target["diff"], "exam_gain": exam["diff"], "heldout_gain": target["diff"],
                         "excluded": exam["excluded"], "outcome": exam["outcome"]}
    eligible = [r["ratio"] for r in ratios.values() if not r["excluded"]]
    if material[YARDSTICK_ARM]["supported"]:
        eligible.append(material[YARDSTICK_ARM]["ratio"])
    yardstick = (min(eligible), max(eligible))
    for model in ("8B", "4B"):
        for g in (2, 3):
            held, pooled, single = (by[f"B-R/{model}/g{g}/pooled/target"], by[f"B-R/{model}/g{g}/pooled/exam"],
                                    by[f"B/{model}/g{g}/exam"])
            seeds = [c["diff"] for c in comparisons if c["protocol"] == "B-R" and c["seed"] and c["purpose"] == "exam"
                     and (c["model"], c["generation"]) == (model, g)]
            pairs = single["tasks"] * ATTEMPTS - single["uncounted"]
            share = (single["wins"] + single["losses"]) / pairs
            low, high = (r * held["diff"] for r in yardstick)
            steps.append({"model": model, "generation": g, "against": single["against"], "seeds": len(seeds),
                          "heldout_gain": held["diff"], "predicted_low": low, "predicted_high": high,
                          "predicted_own": ratios[model]["ratio"] * held["diff"], "own_excluded": ratios[model]["excluded"],
                          "observed": pooled["diff"], "seed_low": min(seeds), "seed_high": max(seeds),
                          "single": single["diff"], "interval": single["attempt_interval"],
                          "discordant": single["wins"] + single["losses"], "pairs": pairs,
                          "detectable": st.paired_detectable(share, pairs),
                          "tasks_needed_high": math.ceil(st.pairs_needed(share, high) / ATTEMPTS),
                          "tasks_needed_low": math.ceil(st.pairs_needed(share, low) / ATTEMPTS)})
        exams = sorted((c for c in comparisons if c["protocol"] == "B" and c["model"] == model and c["purpose"] == "exam"),
                       key=lambda c: c["generation"])
        accepted = {c["generation"] for c in comparisons if c["protocol"] == "B" and c["model"] == model and c["promoted"]}
        for first in exams:
            # the first later stage only: a champion kept for two stages is measured once and reused
            later = next((c for c in exams if c["against"] == f"generation {first['generation']}"), None)
            if first["generation"] in accepted and later:
                a, b = first["candidate"], later["baseline"]
                repeats.append({"model": model, "generation": first["generation"], "stage": later["generation"],
                                "first": a["passed"], "second": b["passed"], "attempts": b["counted"],
                                "diff": b["passed"] / b["counted"] - a["passed"] / a["counted"]})
    return {"ratios": ratios, "material": material, "yardstick": yardstick, "steps": steps, "repeats": repeats}


def practice_transfer_facts(comparisons: list[dict]) -> dict:
    """The practice-task gain per model size over the evaluations within the bound: how many there are, the range of
    the pass rates of candidates and bases in whole percent, and the largest p of their tests over tasks."""
    f = {}
    for model in ("4B", "8B"):
        cs = [c for c in comparisons if c["protocol"] == "practice-transfer" and c["model"] == model]
        eligible = [c for c in cs if not c["excluded"]]
        k = f"practice-transfer/{model}"
        f[f"{k}/evaluations"], f[f"{k}/eligible"] = len(cs), len(eligible)
        f[f"{k}/p-max"] = fmt_p(max(c["task_p"] for c in eligible))
        for name, arm in (("cand", "candidate"), ("base", "baseline")):
            rates = [100 * c[arm]["passed"] / c[arm]["counted"] for c in eligible]
            f[f"{k}/{name}-pct-low"], f[f"{k}/{name}-pct-high"] = f"{min(rates):.0f}", f"{max(rates):.0f}"
    return f


def two_digits(n: int) -> "Tex":
    """A count rounded to two significant digits, with a thin space between thousands: a size, not a measurement."""
    if n >= 100:
        scale = 10 ** (len(str(n)) - 2)
        n = round(n / scale) * scale
    return Tex(f"{n:,}".replace(",", "\\,"))


def projection_facts(proj: dict) -> dict:
    pp = lambda v: f"{100 * v:+.2f}"
    one = lambda v: f"{100 * v:.1f}"
    f = {}
    for model, r in proj["ratios"].items():
        f[f"projection/{model}/ratio"] = f"{r['ratio']:.2f}"
        f[f"projection/{model}/ratio-basis"] = "excluded evaluation, descriptive" if r["excluded"] else "descriptive"
        f[f"projection/{model}/exam-gain-pp"], f[f"projection/{model}/heldout-gain-pp"] = pp(r["exam_gain"]), pp(r["heldout_gain"])
    for a, r in proj["material"].items():
        f[f"projection/arms/{a}/ratio"] = f"{r['ratio']:.2f}"
    supported = [r["ratio"] for r in proj["material"].values() if r["supported"]]
    f["projection/arms/ratio-min"], f["projection/arms/ratio-max"] = f"{min(supported):.2f}", f"{max(supported):.2f}"
    f["projection/arms/ratios"] = len(supported)
    f["projection/yardstick/low-ratio"], f["projection/yardstick/high-ratio"] = (f"{r:.2f}" for r in proj["yardstick"])
    for s in proj["steps"]:
        k = f"projection/{s['model']}/g{s['generation']}"
        f.update({f"{k}/heldout-gain-pp": pp(s["heldout_gain"]), f"{k}/predicted-low-pp": pp(s["predicted_low"]),
                  f"{k}/predicted-high-pp": pp(s["predicted_high"]), f"{k}/predicted-own-pp": pp(s["predicted_own"]),
                  f"{k}/observed-pp": pp(s["observed"]), f"{k}/seed-low-pp": pp(s["seed_low"]),
                  f"{k}/seed-high-pp": pp(s["seed_high"]), f"{k}/seeds": s["seeds"],
                  f"resolution/{s['model']}/g{s['generation']}/detectable-pp": one(s["detectable"]),
                  f"resolution/{s['model']}/g{s['generation']}/discordant": s["discordant"],
                  f"resolution/{s['model']}/g{s['generation']}/pairs": s["pairs"]})
    steps = proj["steps"]
    # the ends of a range the text calls "at most": rounded outwards, so the printed range holds every step's prediction
    f["projection/predicted-min-pp"] = f"{math.floor(1000 * min(s['predicted_low'] for s in steps)) / 10:.1f}"
    f["projection/predicted-max-pp"] = f"{math.ceil(1000 * max(s['predicted_high'] for s in steps)) / 10:.1f}"
    f["projection/heldout-gain-min-pp"] = one(min(s["heldout_gain"] for s in steps))
    f["projection/heldout-gain-max-pp"] = one(max(s["heldout_gain"] for s in steps))
    own = [s["predicted_own"] for s in steps if s["own_excluded"]]
    f["projection/excluded-ratio/predicted-min-pp"], f["projection/excluded-ratio/predicted-max-pp"] = one(min(own)), one(max(own))
    observed = [s["observed"] for s in steps]
    f["projection/observed-min-pp"], f["projection/observed-max-pp"] = pp(min(observed)), pp(max(observed))
    f["projection/steps"] = len(steps)
    f["projection/steps-within-interval"] = sum(s["interval"][0] < s["predicted_low"] and s["predicted_high"] < s["interval"][1]
                                                for s in steps)
    f["projection/seed-diff-max-pp"] = f"{100 * max(max(abs(s['seed_low']), abs(s['seed_high'])) for s in steps):.2f}"
    f["projection/interval-half-min-pp"] = one(min((s["interval"][1] - s["interval"][0]) / 2 for s in steps))
    f["projection/interval-half-max-pp"] = one(max((s["interval"][1] - s["interval"][0]) / 2 for s in steps))
    f["resolution/detectable-min-pp"] = one(min(s["detectable"] for s in steps))
    f["resolution/detectable-max-pp"] = one(max(s["detectable"] for s in steps))
    f["resolution/power"], f["resolution/alpha"] = "80", st.ALPHA
    # the tasks needed to detect each step's largest predicted gain, and its smallest: the most favourable and the least
    f["resolution/tasks-needed/high-min"] = two_digits(min(s["tasks_needed_high"] for s in steps))
    f["resolution/tasks-needed/high-max"] = two_digits(max(s["tasks_needed_high"] for s in steps))
    f["resolution/tasks-needed/low-min"] = two_digits(min(s["tasks_needed_low"] for s in steps))
    f["resolution/tasks-needed/low-max"] = two_digits(max(s["tasks_needed_low"] for s in steps))
    f["resolution/tasks-factor/high-min"] = f"{min(s['tasks_needed_high'] for s in steps) / EXAMS:.0f}"
    for r in proj["repeats"]:
        k = f"repeat/{r['model']}/g{r['generation']}/stage{r['stage']}"
        f.update({f"{k}/first-passes": r["first"], f"{k}/second-passes": r["second"], f"{k}/attempts": r["attempts"],
                  f"{k}/diff-pp": pp(r["diff"])})
    f["repeat/max-diff-pp"] = f"{100 * max(abs(r['diff']) for r in proj['repeats']):.2f}"
    f["repeat/count"] = len(proj["repeats"])
    return f


def lua(verdict: dict) -> list[dict]:
    out = []
    comp, groups = verdict["comparisons"], verdict["groups"]
    names = {"step1": ("gen1", "base"), "step2": ("gen2", "gen1"), "step3": ("gen3", "gen2"), "step4": ("gen4", "gen3"),
             "gen4-over-base": ("gen4", "base")}

    def add(cid, c, after, before):
        out.append(comparison(
            cid, "lua", "exam", FAMILY, "data/rsi5-groups-G.json", model="4B", against=before, diff=c["difference"],
            interval=tuple(c["interval"]), interval_kind="examiner's bootstrap over families and lineages",
            registered=True, items=c.get("items"), families=c.get("families"),
            after_share=groups[after]["share"] if "treatment_share" not in c else c["treatment_share"],
            before_share=groups[before]["share"] if "control_share" not in c else c["control_share"]))

    for name, (after, before) in names.items():
        add(f"lua/{name}", comp[name], after, before)
    add("lua/gen4-over-base/new-families", comp["gen4-over-base"]["strata"]["family_set:v2"], "gen4", "base")
    add("lua/gen4-over-base/old-families", comp["gen4-over-base"]["strata"]["family_set:v1"], "gen4", "base")
    return out


def load(data: str) -> dict:
    """The evidence of DATA_DIR: its comparisons, decided and checked, and the raw files the facts are read from."""
    ev_dir = os.path.join(data, "vim-transfer")
    def read(*p):
        with open(os.path.join(*p)) as f:
            return json.load(f)

    raw = {"loop": read(ev_dir, "loop", "loop.json"), "reps": read(ev_dir, "loop", "seed-replicates.json"),
           "rerun": {m: read(ev_dir, "loop", f"rerun-{m.lower()}.json") for m in ("8B", "4B")},
           "funnel": read(ev_dir, "material", "funnel.json"), "retention": read(ev_dir, "retention", "retention.json"),
           "aggregates": read(ev_dir, "evaluation", "aggregates.json")["arm_seeds"],
           "lua": read(data, "rsi5-groups-G.json")}
    comparisons = protocol_a(raw["loop"])
    for model, rerun in raw["rerun"].items():
        comparisons += protocol_b(rerun, model)
    comparisons += protocol_br(raw["reps"])
    d = "data/vim-transfer/decision"
    for name, purpose in (("exam", "exam"), ("unseen", "target")):
        comparisons += arms(read(ev_dir, "decision", f"decision-eval-{name}.json"),
                            read(ev_dir, "decision", f"secondary-eval-{name}.json"), name, purpose, d)
    only = arms(read(ev_dir, "decision", "student-only-decision-eval-exam.json"),
                read(ev_dir, "decision", "student-only-secondary-eval-exam.json"), "exam", "exam", d)
    for c in only:
        c["evidence"] = f"{d}/student-only-decision-eval-exam.json"
        c["note"] = "decided outside the registered family; its held-out evaluation was not run"
    comparisons += only + practice(raw["retention"]) + lua(raw["lua"])
    comparisons = finish(comparisons)
    check_invariants(comparisons)
    return {"data": data, "comparisons": comparisons, "raw": raw, "lua_criteria": rsi5_criteria.evaluate(raw["lua"])}


def finish(comparisons: list[dict]) -> list[dict]:
    """Derive what every comparison needs beyond its counts: the uncounted share at its bound's scope and the
    exclusion, the task-level test or its bounds, the retention gate, and the outcome."""
    # arms measured on different task sets share no task: there is no comparison to record
    comparisons = [c for c in comparisons if c["tasks"] != 0]
    for c in comparisons:
        if c["candidate"] and c["baseline"]:
            if c["diff"] is None:
                c["diff"] = rate_diff(c)
            slots = {ARM_SCOPE: c["tasks"] * ATTEMPTS, STAGE_SCOPE: 2 * c["tasks"] * ATTEMPTS, None: None}[c["bound_scope"]]
            if slots:
                c["uncounted_share"] = c["uncounted"] / slots
                c["excluded"] = c["uncounted_share"] > BOUND
        if c["wins"] is not None:
            bound_tasks(c)
        if c["protocol"] == "B" and c["purpose"] == "retention":
            c["gate_passed"] = retention_gate(c)
    whole = {c["id"].rsplit("/", 1)[0]: c for c in comparisons if c["protocol"] == "practice" and c["id"].endswith("/all")}
    for c in comparisons:
        if c["protocol"] == "practice":  # the uncounted slots are recorded per evaluation, not per part of it
            c["excluded"] = whole[c["id"].rsplit("/", 1)[0]]["excluded"]
    decide(comparisons)
    return comparisons


def check_invariants(comparisons: list[dict]) -> None:
    """Raise EvidenceError naming every broken invariant; the build stops on it."""
    errors = []
    bad = lambda c, what: errors.append(f"{c['id']}: {what}")
    for c in comparisons:
        a, b = c["candidate"], c["baseline"]
        pooled = c["unit"] == POOLED
        for name, s in (("candidate", a), ("baseline", b)):
            if s and not (0 <= s["passed"] <= s["counted"] and (s["scheduled"] is None or s["counted"] <= s["scheduled"])):
                bad(c, f"{name} breaks passed <= counted <= scheduled: {s}")
        if a and b and not pooled and a["scheduled"] and b["scheduled"] and a["scheduled"] != b["scheduled"]:
            bad(c, f"candidate and baseline were scheduled on different task manifests: {a['scheduled']} != {b['scheduled']}")
        if c["wins"] is not None:
            discordant = c["wins"] + c["losses"]
            slots = c["tasks"] * ATTEMPTS
            units = c["tasks"] if c["unit"] == TASK else slots * c["seeds"] if pooled else slots
            if discordant > units:
                bad(c, f"{discordant} discordant paired units exceed the {units} units of a test over {c['unit']}s")
            if c["unit"] == SLOT and abs((c["wins"] - c["losses"]) - (a["passed"] - b["passed"])) > c["uncounted"]:
                bad(c, "paired units: slot wins minus losses differ from the difference in passes by more than the uncounted slots")
            if not math.isclose(st.sign_p(c["wins"], c["losses"]), c["p_recorded"], rel_tol=1e-6, abs_tol=1e-300):
                bad(c, f"recorded p-value {c['p_recorded']} is not the sign test of {c['wins']} wins and {c['losses']} losses")
            if c["unit"] != TASK and c["task_p"] is not None:
                bad(c, "a test over attempt slots was given a task-level p-value")
        if c["interval"] and not c["interval"][0] <= c["diff"] <= c["interval"][1]:
            bad(c, f"interval {c['interval']} does not contain the difference {c['diff']}")
        if c["outcome"] not in st.OUTCOMES:
            bad(c, f"outcome {c['outcome']!r} is not one of the five outcomes")
        if c["excluded"] != (c["outcome"] == "excluded"):
            bad(c, "an excluded evaluation must have the outcome excluded, and only it")
        if c.get("holm_recorded") is not None and c["family"] and \
                c["holm_recorded"] != (c["outcome"] == "improvement supported"):
            bad(c, "the recorded Holm decision differs from the recomputed one")
        if pooled and not c["shared_baseline"]:
            bad(c, "the seeds of a pooled step were not measured against one champion measurement")
    by_step: dict[tuple, list[dict]] = {}
    for c in comparisons:
        if c["protocol"] == "B":
            by_step.setdefault((c["model"], c["generation"]), []).append(c)
    for step, members in by_step.items():
        target = next(c for c in members if c["purpose"] == "target")
        rule = target_gate(target) and all(c["gate_passed"] for c in members if c["purpose"] == "retention")
        if target["promoted"] != rule:
            bad(target, f"promotion recorded as {target['promoted']} but the release rule of the run gives {rule}")
    for c in comparisons:
        if c["protocol"] == "A" and c["promoted"] and not c["p_recorded"] < st.ALPHA:
            bad(c, "promotion recorded without a significant held-out improvement")
    if errors:
        raise EvidenceError("\n".join(errors))


class Tex(str):
    """A value that is already LaTeX and is written as it stands (valid in text and in math)."""


def fmt_p(p: float) -> Tex:
    if p < 1e-4:
        m, e = f"{p:.1e}".split("e")
        return Tex(f"\\ensuremath{{{m}\\times 10^{{{int(e)}}}}}")
    return Tex(f"{p:.2g}" if p < 0.01 else f"{p:.3f}".rstrip("0").rstrip("."))


def comparison_facts(c: dict) -> dict:
    """The printable values of one comparison, keyed <id>/<field>. Rates are percent, differences percentage points."""
    k = c["id"]
    f = {f"{k}/unit": c["unit"], f"{k}/outcome": c["outcome"], f"{k}/protocol": c["protocol"]}
    for name, s in (("cand", c["candidate"]), ("base", c["baseline"])):
        if s:
            f[f"{k}/{name}-passes"] = s["passed"]
            f[f"{k}/{name}-counted"] = s["counted"]
            f[f"{k}/{name}-pct"] = f"{100 * s['passed'] / s['counted']:.2f}"
            if s["scheduled"] is not None:
                f[f"{k}/{name}-scheduled"] = s["scheduled"]
                f[f"{k}/{name}-uncounted"] = s["scheduled"] - s["counted"]
    for name in ("after_share", "before_share"):
        if c.get(name) is not None:
            f[f"{k}/{name.split('_')[0]}-pct"] = f"{100 * c[name]:.2f}"
    for name in ("tasks", "wins", "losses", "seeds", "seeds_positive", "seeds_negative", "items", "families",
                 "tasks_solved", "exams_solved"):
        if c.get(name) is not None:
            f[f"{k}/{name.replace('_', '-')}"] = c[name]
    if c["wins"] is not None:
        f[f"{k}/p-recorded"] = fmt_p(c["p_recorded"])
        if c["unit"] == TASK:
            f[f"{k}/ties"] = c["tasks"] - c["wins"] - c["losses"]
    if c.get("p_two_sided") is not None:
        f[f"{k}/p-two-sided"] = fmt_p(c["p_two_sided"])
    if c["task_p"] is not None:
        f[f"{k}/task-p"] = fmt_p(c["task_p"])
    elif c["task_p_high"] is not None:
        b = st.task_sign_bounds(c["tasks"], c["attempts_per_task"], c["wins"], c["losses"])
        f[f"{k}/task-wins-low"], f[f"{k}/task-wins-high"] = b["task_wins"]
        f[f"{k}/task-losses-low"], f[f"{k}/task-losses-high"] = b["task_losses"]
        f[f"{k}/task-p-low"] = fmt_p(c["task_p_low"])
        f[f"{k}/task-p-high"] = fmt_p(c["task_p_high"])
    if c["diff"] is not None:
        f[f"{k}/diff-pp"] = f"{100 * c['diff']:+.2f}"
    for name, iv in (("ci", c["interval"]), ("attempt-ci", c["attempt_interval"])):
        if iv:
            f[f"{k}/{name}-lo-pp"] = f"{100 * iv[0]:+.2f}"
            f[f"{k}/{name}-hi-pp"] = f"{100 * iv[1]:+.2f}"
    if c["candidate"]:
        f[f"{k}/uncounted"] = c["uncounted"]
        f[f"{k}/uncounted-pct"] = f"{100 * c['uncounted_share']:.2f}"
    for name in ("promoted", "gate_passed"):
        if c[name] is not None:
            f[f"{k}/{name.replace('_', '-')}"] = "yes" if c[name] else "no"
    return f


def seed_facts(aggregates: list[dict]) -> dict:
    """Per training-material condition: the training seed whose selected checkpoint has the lowest validation loss, the
    seed that passed the most examination attempts (every tied seed is named), and the selected checkpoint's step where
    all seeds selected the same one. They let the paper say which seed was measured further and whether that seed is
    also the best one on the examination."""
    f = {}
    for arm in sorted({r["arm"] for r in aggregates}):
        rows = [r for r in aggregates if r["arm"] == arm]

        def best(value, pick):
            target = pick(value(r) for r in rows)
            return "/".join(str(r["seed"]) for r in rows if value(r) == target)

        f[f"seeds/{arm}/lowest-validation-loss"] = best(lambda r: r["training"]["validation_loss"][-1], min)
        f[f"seeds/{arm}/most-exam-passes"] = best(lambda r: r["eval-exam"]["candidate"]["passed"], max)
        steps = {r["training"]["selected_step"] for r in rows}
        if len(steps) == 1:
            f[f"material/{arm}/selected-step"] = steps.pop()
    return f


def facts(ev: dict, acc: dict) -> dict:
    """Every printable number of the paper, by key: the comparisons, the authoring funnel, the training material, the
    teacher and base calibrations, the Lua groups and the compute accounting."""
    f = {"const/attempts-per-task": ATTEMPTS, "const/exams": EXAMS, "const/alpha": st.ALPHA,
         "const/uncounted-bound-pct": f"{100 * BOUND:.0f}", "const/retention-margin-pp": f"{100 * MARGIN:.0f}"}
    for c in ev["comparisons"]:
        f.update(comparison_facts(c))
    raw = ev["raw"]
    loop = raw["loop"]
    t = loop["teacher_exam"]
    f.update({"teacher/exam/passes": t["passes"], "teacher/exam/attempts": t["attempts"],
              "teacher/exam/pct": f"{100 * t['passes'] / t['attempts']:.2f}", "teacher/exam/solved": t["exams_solved"],
              "teacher/exam/first-attempt-pct": f"{100 * t['first_attempt_rate']:.0f}"})
    for model, cal in loop["base_calibration"].items():
        f.update({f"calibration/{model}/passes": cal["passes"], f"calibration/{model}/attempts": cal["attempts"]})
    for mode, fw in (("forward", raw["funnel"]["forward"]), ("backward", raw["funnel"]["backward"])):
        for stage, v in fw["stages"].items():
            f[f"funnel/{mode}/stage/{stage}/items"] = v["items"]
            f[f"funnel/{mode}/stage/{stage}/rejected"] = v["rejected"]
        for group in ("admission", "proposals"):
            for name, v in fw.get(group, {}).items():
                if isinstance(v, int):
                    f[f"funnel/{mode}/{group}/{name}"] = v
        for who, a in fw["attempts"].items():
            for name in ("trials", "counted", "passed", "tasks", "tasks_solved"):
                if name in a:
                    f[f"funnel/{mode}/{who}/{name.replace('_', '-')}"] = a[name]
            if a.get("pass_rate") is not None:
                f[f"funnel/{mode}/{who}/pass-pct"] = f"{100 * a['pass_rate']:.1f}"
    for r in raw["aggregates"]:
        if r["seed"] == 1:
            comp, by = r["composition"], r["records_by_model"]
            a = f"material/{r['arm']}"
            f.update({f"{a}/records": comp["records"], f"{a}/train-records": comp["train_records"],
                      f"{a}/validation-records": comp["validation_records"], f"{a}/tasks": comp["tasks"],
                      f"{a}/supervised-messages": comp["supervised_messages"],
                      f"{a}/supervised-characters": comp["supervised_characters"],
                      f"{a}/teacher-train-records": by.get("train:Qwen/Qwen3.8-27B-FP8", 0),
                      f"{a}/student-train-records": by.get("train:Qwen/Qwen3-4B", 0)})
    f.update(seed_facts(raw["aggregates"]))
    for name, grp in raw["lua"]["groups"].items():
        f[f"lua/group/{name}/pct"] = f"{100 * grp['share']:.2f}"
        f[f"lua/group/{name}/min-pct"] = f"{100 * min(grp['shares']):.1f}"
        f[f"lua/group/{name}/max-pct"] = f"{100 * max(grp['shares']):.1f}"
        f[f"lua/group/{name}/lineages"] = len(grp["shares"])
    for name, crit in ev["lua_criteria"].items():
        f[f"lua/criterion/{name}"] = "holds" if crit["met"] else "does not hold"
    for model, rerun in raw["rerun"].items():
        for stage, sides in rerun["generations"][0]["claims"].items():
            if stage != "source":
                for who, v in sides.items():
                    f[f"B/{model}/g1/completion-claims/{stage}/{who}/false"] = v["claimed_failed"]
                    f[f"B/{model}/g1/completion-claims/{stage}/{who}/true"] = v["claimed_passed"]
    for model in raw["rerun"]:
        targets = [c for c in ev["comparisons"] if c["protocol"] == "B" and c["model"] == model and c["purpose"] == "target"]
        f[f"B/{model}/generations"] = len(targets)
        f[f"B/{model}/promoted-generations"] = sum(c["promoted"] for c in targets)
        f[f"B/{model}/rejected-generations"] = sum(not c["promoted"] for c in targets)
    for step in raw["reps"]["steps"]:
        f[f"B-R/{step['size']}/g{step['generation']}/unfinished-seeds"] = len(step["unfinished"])
    f.update(projection_facts(projection(ev["comparisons"])))
    pooled = [c for c in ev["comparisons"] if c["unit"] == POOLED and c["purpose"] == "exam"]
    above, below = sum(c["seeds_positive"] for c in pooled), sum(c["seeds_negative"] for c in pooled)
    f.update({"replications/exam/seeds-positive": above, "replications/exam/seeds-negative": below,
              "replications/exam/seeds-level": sum(c["seeds"] for c in pooled) - above - below})
    held = [c for c in ev["comparisons"] if c["unit"] == POOLED and c["purpose"] == "target"]
    f.update({"replications/target/seeds-positive": sum(c["seeds_positive"] for c in held),
              "replications/target/seeds": sum(c["seeds"] for c in held)})
    f.update(practice_transfer_facts(ev["comparisons"]))
    for c in ev["comparisons"]:  # the base's attempts of a pooled condition that ended without a verdict
        if c["protocol"] == "arms" and c["against"] == "paired base" and c["baseline"]["scheduled"]:
            b = c["baseline"]
            f[f"{c['id']}/base-uncounted-pct"] = f"{100 * (b['scheduled'] - b['counted']) / b['scheduled']:.2f}"
    f.update(acc["facts"])
    return f


if __name__ == "__main__":
    json.dump(load(sys.argv[1])["comparisons"], sys.stdout, indent=1)
    print()
