#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements training pipelines whose every reported number is regenerated from published evidence,
# for its clients. If your team needs expertise in measuring what a model learned from generated practice tasks, you
# can procure our services by sending an email to info@swedishembedded.com.
"""The tables and figure data of the paper, made from its data/ directory into OUT (the build's generated/ directory):
the examiner's signed group verdict of the Lua run (data/rsi5-groups-G.json) and a copy of the aggregate files of the private
evidence dataset swedishembedded/source-to-transfer-evidence (data/vim-transfer/: evaluation/aggregates.json,
decision/*.json, material/funnel.json, loop/*.json). Every number the manuscript cites is an \\ev{key} or a row of a
generated table; the figures read generated CSV files and share one vocabulary of markers (figures/style.tex).

usage: paper_data.py DATA_DIR OUT_DIR"""

from __future__ import annotations

import csv
import json
import os
import sys

import paper_claims
import paper_compute
import paper_evidence
from paper_evidence import Tex, fmt_p, rate_diff
from paper_stats import wilson

ARMS = ["b", "c", "d", "f", "g"]
# The arms by their training material; the registration's letters stay in the appendix and the evidence's file names.
LABEL = {"b": "all verified", "c": "one per task", "d": "productive actions", "f": "shuffled requests",
         "g": "outcome first", "s": "learner only"}

def points(r: dict) -> str:
    """A pass-rate difference with its 95% interval, in percentage points, as a table cell."""
    return f"${100 * r['diff']:+.2f}$ [${100 * r['ci95'][0]:+.2f}$, ${100 * r['ci95'][1]:+.2f}$]"


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])


def iterative_figures(comparisons: list[dict]) -> dict:
    """The figure data of the iterative protocol, as {file name: (header, rows)}.

    iterative-arms.csv: both arms of every evaluation of a generation step (the candidate and the model it was measured
    against in the same stage), with Wilson 95% intervals over counted attempts and the marker class of the figures'
    one vocabulary: reference, accepted (a promoted candidate), unpromoted, or excluded (a comparison above the
    uncounted bound). replication-seeds.csv: every training-step replication as its paired difference from the one
    champion measurement its step shares (x spreads the seeds of a step around its generation).
    retention-steps.csv: each candidate against its champion on an earlier generation's held-out tasks, with the
    interval that treats attempts as independent (descriptive: the registered unit is the task)."""
    arms, seeds, retention = [], [], []
    by_step: dict[tuple, list[dict]] = {}
    for c in comparisons:
        if c["protocol"] == "B-R" and c["seed"]:
            by_step.setdefault((c["model"], c["generation"], c["id"].rsplit("/", 1)[1]), []).append(c)
    for (model, generation, kind), cs in sorted(by_step.items()):
        for i, c in enumerate(sorted(cs, key=lambda c: c["seed"])):
            a, b = c["candidate"], c["baseline"]
            seeds.append([model, generation, kind, c["seed"], generation + 0.14 * (i - (len(cs) - 1) / 2),
                          100 * a["passed"] / a["counted"], 100 * b["passed"] / b["counted"], 100 * rate_diff(c)])
    rows = {"4B": 0, "8B": 0}
    promoted = {(c["model"], c["generation"]): c["promoted"] for c in comparisons
                if c["protocol"] == "B" and c.get("promoted") is not None}
    for c in comparisons:
        if c["protocol"] != "B":
            continue
        kind = c["id"].rsplit("/", 1)[1]
        for side in ("baseline", "candidate"):
            k, n = c[side]["passed"], c[side]["counted"]
            lo, hi = wilson(k, n)
            marker = ("excluded" if c["excluded"] else "reference" if side == "baseline" else
                      "accepted" if promoted[c["model"], c["generation"]] else "unpromoted")
            arms.append([c["model"], c["generation"], kind, side, k, n, 100 * k / n, 100 * lo, 100 * hi, marker])
        if c["purpose"] == "retention":
            rows[c["model"]] += 1
            lo, hi = c["attempt_interval"]
            retention.append([c["model"], rows[c["model"]], f"gen. {c['generation']} on gen. {kind[-1]} tasks",
                              100 * rate_diff(c), 100 * lo, 100 * hi])
    return {"iterative-arms.csv": (["size", "generation", "kind", "side", "passes", "attempts", "pct", "lo", "hi",
                                    "marker"], arms),
            "replication-seeds.csv": (["size", "generation", "kind", "seed", "x", "pct", "champion_pct", "diff"], seeds),
            "retention-steps.csv": (["size", "y", "label", "diff", "lo", "hi"], retention)}


GENERATED = "% Generated by scripts/paper_data.py from data/; do not edit.\n"


def tex(v) -> str:
    """A value as LaTeX text; a value that is already LaTeX (paper_evidence.Tex) passes through."""
    if isinstance(v, Tex):
        return v
    return str(v).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def write_rows(out: str, name: str, rows: list[list]) -> None:
    with open(os.path.join(out, name), "w") as f:
        f.write(GENERATED + "".join(" & ".join(tex(v) for v in r) + " \\\\\n" for r in rows))


def write_evidence(data: str, out: str) -> None:
    """The evidence layer's products: every number as \\ev{key}, every claim's status as \\claim{id}, and the tables of
    the claims, the achievement ledger, the unit audit, the iterative protocol, its training-step replications, the Lua
    steps and the compute accounting. Fails when data/claims.json is not what the evidence gives."""
    ev = paper_evidence.load(data)
    with open(os.path.join(data, "claims.json")) as f:
        registry = json.load(f)
    if paper_claims.evaluate(registry, ev) != registry:
        raise SystemExit("data/claims.json is not what the evidence gives; run `make claims`")
    acc = paper_compute.accounting(data, ev)
    facts = paper_evidence.facts(ev, acc)
    for c in registry["claims"]:
        facts[f"claim/{c['id']}/status"] = c["status"]
        facts[f"claim/{c['id']}/observed"] = "yes" if c["observed"] else "no"
        facts[f"claim/{c['id']}/abstract"] = c["eligible_for_abstract"]
    with open(os.path.join(out, "evidence.tex"), "w") as f:
        f.write(GENERATED +
                "% \\ev{key}: a number or label of the evidence; \\claim{id}: the computed status of a claim of data/claims.json.\n"
                "\\newcommand{\\ev}[1]{\\ifcsname ev@#1\\endcsname\\csname ev@#1\\endcsname\\else"
                "\\errmessage{No evidence key #1 (see generated/evidence-keys.csv)}\\fi}\n"
                "\\newcommand{\\claim}[1]{\\ev{claim/#1/status}}\n"
                + "".join(f"\\expandafter\\def\\csname ev@{k}\\endcsname{{{tex(v)}}}\n" for k, v in sorted(facts.items())))
    write_csv(os.path.join(out, "evidence-keys.csv"), ["key", "value"], [[k, v] for k, v in sorted(facts.items())])

    cs = ev["comparisons"]
    crow = []
    for c in cs:
        a, b = c["candidate"] or {}, c["baseline"] or {}
        iv, kind = (c["interval"], c["interval_kind"]) if c["interval"] else (c["attempt_interval"], "attempts as independent")
        crow.append([c["id"], c["protocol"], c["model"], c["generation"], c["seed"] or "", c["purpose"], c["unit"],
                     a.get("passed", ""), a.get("counted", ""), b.get("passed", ""), b.get("counted", ""),
                     100 * c["diff"], 100 * iv[0] if iv else "", 100 * iv[1] if iv else "", kind if iv else "",
                     c["wins"] if c["wins"] is not None else "", c["losses"] if c["losses"] is not None else "",
                     c["task_p_low"] if c["task_p_low"] is not None else "",
                     c["task_p_high"] if c["task_p_high"] is not None else "", int(c["excluded"]), c["outcome"]])
    write_csv(os.path.join(out, "comparisons.csv"),
              ["id", "protocol", "model", "generation", "seed", "purpose", "unit", "cand_passes", "cand_counted",
               "base_passes", "base_counted", "diff_pp", "lo_pp", "hi_pp", "interval", "wins", "losses", "task_p_low",
               "task_p_high", "excluded", "outcome"], crow)

    write_rows(out, "claims-table.tex", [[Tex(f"\\texttt{{{c['id']}}}"), c["question"], c["analysis_unit"],
                                          c["registration"] if c["registered"] else "no", c["status"]] for c in registry["claims"]])
    write_rows(out, "ledger.tex", [[r["capability"], r["status"]] for r in registry["ledger"]])

    def pair(s):
        return f"{s['passed']}/{s['counted']}"

    def task_p(c):
        if c["task_p"] is not None:
            return fmt_p(c["task_p"])
        return "none" if c["task_p_high"] is None else Tex(f"{fmt_p(c['task_p_low'])} to {fmt_p(c['task_p_high'])}")

    kinds = {"target": "own held-out tasks", "retention": "earlier held-out tasks", "exam": "examination"}
    steps = []
    for c in cs:
        if c["protocol"] == "B":
            what = kinds[c["purpose"]] if c["purpose"] != "retention" else f"generation {c['id'][-1]} held-out tasks"
            steps.append([f"{c['model']} generation {c['generation']} vs {c['against']}", what, pair(c["candidate"]),
                          pair(c["baseline"]), Tex(f"${100 * c['diff']:+.2f}$"), f"{c['wins']}/{c['losses']}", task_p(c),
                          c["outcome"]])
    write_rows(out, "iterative-steps.tex", steps)
    reps = []
    for c in cs:
        if c["unit"] == paper_evidence.POOLED:
            seeds = [s for s in cs if s["protocol"] == "B-R" and s["seed"] and (s["model"], s["generation"]) ==
                     (c["model"], c["generation"]) and s["id"].rsplit("/", 1)[1] == c["id"].rsplit("/", 1)[1]]
            what = kinds[c["purpose"]] if c["purpose"] != "retention" else f"generation {c['id'][-1]} held-out tasks"
            reps.append([f"{c['model']} generation {c['generation']}", what, c["seeds"],
                         ", ".join(str(s["candidate"]["passed"]) for s in seeds), pair(c["baseline"]),
                         f"{c['seeds_positive']}/{c['seeds_negative']}", f"{c['wins']}/{c['losses']}", c["outcome"]])
    write_rows(out, "replication-steps.tex", reps)

    # The post hoc projection: the first-generation ratios of examination gain to held-out gain, and for each later
    # step what the eligible ratios predict beside what was observed and what its comparison can detect.
    proj = paper_evidence.projection(cs)
    pp = lambda v: Tex(f"${100 * v:+.2f}$")
    span = lambda lo, hi, digits=2: Tex(f"${100 * lo:+.{digits}f}$ to ${100 * hi:+.{digits}f}$")
    basis = {"improvement supported": "supported", "inconclusive": "inconclusive", "excluded": "excluded"}
    rrow = [[f"Iterative protocol, {model} (one run)", pp(r["heldout_gain"]), pp(r["exam_gain"]),
             Tex(f"{r['ratio']:.2f}" + ("\\textsuperscript{a}" if r["excluded"] else "")), basis[r["outcome"]]]
            for model, r in sorted(proj["ratios"].items())]
    rrow += [[f"Training material, {r['label']} (three seeds)", pp(r["heldout_gain"]), pp(r["exam_gain"]),
              f"{r['ratio']:.2f}", "supported" if r["supported"] else "not supported"]
             for _, r in sorted(proj["material"].items(), key=lambda kv: -kv[1]["ratio"])]
    write_rows(out, "transfer-ratios.tex", rrow)
    prow, fig, dots = [], [], []
    for i, st in enumerate(proj["steps"], start=1):
        label = f"{st['model']} generation {st['generation']}"
        prow.append([label, pp(st["heldout_gain"]), span(st["predicted_low"], st["predicted_high"]), pp(st["observed"]),
                     span(st["seed_low"], st["seed_high"]), span(*st["interval"], digits=1),
                     Tex(f"${100 * st['detectable']:.1f}$"),
                     Tex(f"{paper_evidence.two_digits(st['tasks_needed_high'])} to "
                         f"{paper_evidence.two_digits(st['tasks_needed_low'])}")])
        fig.append([i, f"{st['model']} gen. {st['generation']}", 100 * st["predicted_low"], 100 * st["predicted_high"],
                    100 * st["observed"], 100 * st["single"], 100 * st["interval"][0], 100 * st["interval"][1],
                    100 * st["detectable"]])
        dots += [[i, c["seed"], 100 * c["diff"]] for c in cs if c["protocol"] == "B-R" and c["seed"] and
                 c["purpose"] == "exam" and (c["model"], c["generation"]) == (st["model"], st["generation"])]
    write_rows(out, "transfer-projection.tex", prow)
    write_csv(os.path.join(out, "resolution-steps.csv"),
              ["y", "label", "predicted_lo", "predicted_hi", "observed", "single", "lo", "hi", "detectable"], fig)
    write_csv(os.path.join(out, "resolution-seeds.csv"), ["y", "seed", "diff"], dots)
    for name, (header, rows) in iterative_figures(cs).items():
        write_csv(os.path.join(out, name), header, rows)

    by_file: dict[str, dict] = {}
    for c in cs:
        # the practice-transfer comparisons are the practice file's recorded tests read a second way, not further tests
        if c["wins"] is not None and c["protocol"] != "practice-transfer":
            e = by_file.setdefault((c["evidence"], c["unit"]), {"n": 0, "meta": c["metadata_test"]})
            e["n"] += 1
    how = {paper_evidence.TASK: "recorded", paper_evidence.SLOT: "bounds only",
           paper_evidence.POOLED: "no (shared tasks and champion)"}
    write_rows(out, "unit-audit.tex", [[Tex(f"\\nolinkurl{{{f.split('data/')[-1]}}}"), e["n"], unit, e["meta"] or "not stated",
                                        how[unit]] for (f, unit), e in sorted(by_file.items())])

    names = {"lua/step1": "Generation 1 vs base", "lua/step2": "Generation 2 vs 1", "lua/step3": "Generation 3 vs 2",
             "lua/step4": "Generation 4 vs 3", "lua/gen4-over-base": "Generation 4 vs base",
             "lua/gen4-over-base/new-families": Tex("\\quad never-examined families"),
             "lua/gen4-over-base/old-families": Tex("\\quad families examined before")}
    write_rows(out, "lua-steps.tex", [
        [names[c["id"]], f"{100 * c['after_share']:.2f}%", f"{100 * c['before_share']:.2f}%",
         Tex(f"${100 * c['diff']:+.2f}$ [${100 * c['interval'][0]:+.2f}$, ${100 * c['interval'][1]:+.2f}$]"), c["outcome"]]
        for c in cs if c["protocol"] == "lua"])

    write_rows(out, "compute-accounting.tex", [
        [r["stage"], r["scope"], r["work"], f"{r['gpu_hours']:.2f}" if r["gpu_hours"] is not None else "not recorded"]
        for r in acc["rows"]])
    write_rows(out, "compute-missing.tex", [[m["quantity"], m["scope"], m["reason"]] for m in acc["missing"]])


def main(data: str, out: str) -> None:
    ev = os.path.join(data, "vim-transfer")
    agg = json.load(open(os.path.join(ev, "evaluation", "aggregates.json")))["arm_seeds"]
    dec = json.load(open(os.path.join(ev, "decision", "decision-eval-exam.json")))
    sec = json.load(open(os.path.join(ev, "decision", "secondary-eval-exam.json")))
    funnel = json.load(open(os.path.join(ev, "material", "funnel.json")))
    os.makedirs(out, exist_ok=True)

    table = []
    for a in ARMS:
        s = dec["arms"][a]
        pr = dec["primary"].get(a)
        vf = dec["vs_control"].get(a)
        rows = [r for r in agg if r["arm"] == a]
        comp = rows[0]["composition"]
        per_seed = ", ".join(str(r["eval-exam"]["candidate"]["passed"]) for r in sorted(rows, key=lambda r: r["seed"]))
        cell = lambda r, holm: (f"{r['wins']}/{r['losses']}, {fmt_p(r['p'])}" + ("" if not holm else
                                ("" if r["significant_holm"] else " (n.s.)"))) if r else "--"
        teacher = rows[0]["records_by_model"].get("train:Qwen/Qwen3.8-27B-FP8", 0)
        table.append(f"{LABEL[a]} & {comp['train_records']} ({teacher}) & {s['passes']} ({per_seed}) & "
                     f"{s['tasks_solved']} & {s['base_passes']}/{s['base_attempts']} & {cell(pr, True)} & "
                     f"{cell(vf, False)} \\\\")
    open(os.path.join(out, "vim-transfer-table.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(table) + "\n")

    sec_rows = []
    for k, r in sec["secondary"].items():
        x, y = k.split("-vs-")
        sec_rows.append(f"{LABEL[x]} vs {LABEL[y]} & {r['wins']}/{r['losses']} & {fmt_p(r['p_two_sided'])} & {points(r)} \\\\")
    open(os.path.join(out, "vim-transfer-secondary.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(sec_rows) + "\n")

    # T1, the held-out authored tasks (secondary): every arm whose three seeds have been measured.
    t1_dec = json.load(open(os.path.join(ev, "decision", "decision-eval-unseen.json")))
    t1_sec = json.load(open(os.path.join(ev, "decision", "secondary-eval-unseen.json")))
    t1 = []
    for a in ARMS:
        if a not in t1_dec["arms"]:
            part = os.path.join(ev, "decision", f"per-seed-eval-unseen-{a}.json")
            if not os.path.isfile(part):
                t1.append(f"{LABEL[a]} & \\multicolumn{{5}}{{l}}{{not yet measured}} \\\\")
                continue
            seeds = json.load(open(part))["per_seed"]
            c = sum(v["candidate"]["passes"] for v in seeds.values()); n = sum(v["candidate"]["attempts"] for v in seeds.values())
            bc = sum(v["baseline"]["passes"] for v in seeds.values()); bn = sum(v["baseline"]["attempts"] for v in seeds.values())
            t1.append(f"{LABEL[a]} ({len(seeds)} of 3 seeds) & 94 & {c}/{n} ({c / n:.3f}) & {bc}/{bn} & "
                      f"\\multicolumn{{2}}{{l}}{{no test until all three seeds are measured}} \\\\")
            continue
        s1 = t1_dec["arms"][a]
        r = t1_dec["primary"].get(a) or t1_sec["exploratory"]["f-vs-base"]
        test = (f"{r['wins']}/{r['losses']}, {fmt_p(r['p'])}" if a in t1_dec["primary"] else
                f"{r['wins']}/{r['losses']}, {fmt_p(r['p_two_sided'])} (two-sided)")
        t1.append(f"{LABEL[a]} & {r['tasks']} & {s1['passes']}/{s1['attempts']} ({100 * s1['pass_rate']:.1f}\\%) & "
                  f"{s1['base_passes']}/{s1['base_attempts']} & {test} & {points(r)} \\\\")
    open(os.path.join(out, "vim-transfer-t1.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(t1) + "\n")

    # The Lua run's generations on its sealed exam: the share of items right per lineage and the mean, from the
    # examiner's group verdict.
    lua = json.load(open(os.path.join(data, "rsi5-groups-G.json")))["groups"]
    rows = []
    for g, name in enumerate(["base", "gen1", "gen2", "gen3", "gen4"]):
        grp = lua[name]
        for i, share in enumerate(grp["shares"]):
            rows.append([g, i, share, grp["share"]])
    write_csv(os.path.join(out, "lua-generations.csv"), ["generation", "lineage", "share", "mean"], rows)

    # (e) the authoring funnel.
    fw, bw = funnel["forward"], funnel["backward"]
    st = fw["stages"]
    fwd = [["manual items", st["sections"]["items"]],
           ["author replies", st["proposed"]["items"] + st["proposed-b"]["items"] + st["proposed-c"]["items"]],
           ["proposed tasks", fw["admission"]["candidates"]],
           ["passed checks", fw["admission"]["admitted"]],
           ["reference re-runs", fw["attempts"]["oracle"]["tasks_solved"]],
           ["teacher solved", fw["attempts"]["teacher-attempts"]["tasks_solved"]],
           ["learner solved", fw["attempts"]["student-attempts"]["tasks_solved"]]]
    bst = bw["stages"]
    bwd = [["manual items", bst["sections"]["items"]],
           ["author replies", bst["proposed"]["items"]],
           ["proposed tasks", bw["proposals"]["proposed"]],
           ["well formed", bw["proposals"]["admitted"]],
           ["end state reached", bw["attempts"]["reproduce-attempts"]["tasks_solved"]],
           ["solution re-runs", bst["describe-items"]["items"]],
           ["request accepted", bw["admission"]["admitted"]],
           ["reference re-runs", bw["attempts"]["oracle"]["tasks_solved"]],
           ["teacher solved", bw["attempts"]["teacher-attempts"]["tasks_solved"]],
           ["learner solved", bw["attempts"]["student-attempts"]["tasks_solved"]]]
    for name, rows in (("forward", fwd), ("backward", bwd)):
        write_csv(os.path.join(out, f"vim-transfer-funnel-{name}.csv"), ["step", "y", "count"],
                  [[s, len(rows) - i, c] for i, (s, c) in enumerate(rows)])
    rates = []
    for name, f, stages in (("forward", fw, ("student-attempts", "teacher-attempts")),
                            ("backward", bw, ("student-attempts", "teacher-attempts"))):
        for s in stages:
            a = f["attempts"][s]
            rates.append([name, s.split("-")[0], a["counted"], a["passed"], a["pass_rate"], a["tasks"], a["tasks_solved"]])
    model = {"student": "Qwen3-4B", "teacher": "Qwen3.8-27B-FP8"}
    mode = {"forward": "section by section", "backward": "outcome first"}
    open(os.path.join(out, "vim-transfer-attempts.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(
            f"{mode[m]} & {model[w]} & {n} & {100 * r:.1f}\\% & {t} & {sv} \\\\" for m, w, n, _, r, t, sv in rates) + "\n")


    # Exams and held-out authored tasks per arm and seed, each with its paired base, for the headline figure.
    for name, source in (("exam", sec), ("t1", t1_sec)):
        rows = []
        for fork, r in sorted(source["per_seed"].items()):
            _, a, seed = fork.split("-")
            for side in ("candidate", "baseline"):
                k, n = r[side]["passes"], r[side]["attempts"]
                lo, hi = wilson(k, n)
                x = ARMS.index(a) + 1 + (int(seed[1:]) - 2) * 0.2
                rows.append([LABEL[a], int(seed[1:]), side, x, k, n, k / n, lo, hi])
        write_csv(os.path.join(out, f"vim-transfer-{name}-seeds.csv"),
                  ["arm", "seed", "side", "x", "passes", "attempts", "rate", "lo", "hi"], rows)
    pooled = []
    for name, d, sd in (("exam", dec, sec), ("t1", t1_dec, t1_sec)):
        for a in ARMS:
            if a in d["arms"]:
                # the pooled rate alone: the interval of its difference from the base is a different quantity from the
                # per-seed intervals of a rate on the same axis, and is given in the tables
                rate = d["arms"][a]["pass_rate"]
                base = d["arms"][a]["base_passes"] / d["arms"][a]["base_attempts"]
                pooled.append([name, LABEL[a], ARMS.index(a) + 1, rate, base])
    write_csv(os.path.join(out, "vim-transfer-pooled.csv"), ["eval", "arm", "x", "rate", "base"], pooled)

    # The Lua run's registered comparisons with the examiner's 95% intervals (percentage points).
    comp = json.load(open(os.path.join(data, "rsi5-groups-G.json")))["comparisons"]
    steps = [("1 vs base", comp["step1"]), ("2 vs 1", comp["step2"]), ("3 vs 2", comp["step3"]), ("4 vs 3", comp["step4"]),
             ("4 vs base", comp["gen4-over-base"]), ("new families", comp["gen4-over-base"]["strata"]["family_set:v2"])]
    write_csv(os.path.join(out, "lua-steps.csv"), ["x", "label", "diff", "lo", "hi", "holds"],
              [[i + 1, lab, 100 * c["difference"], 100 * c["interval"][0], 100 * c["interval"][1],
                1 if c["interval"][0] > 0 else 0] for i, (lab, c) in enumerate(steps)])

    # Training records by the model that made them (train split), per arm.
    # ... with each arm's pooled exam pass rate and the task-bootstrap interval of its difference from the paired base;
    # the student-only arm was decided on its own (decision/student-only-*), outside the registered family.
    only = json.load(open(os.path.join(ev, "decision", "student-only-decision-eval-exam.json")))
    rec = []
    for i, a in enumerate(ARMS + ["s"]):
        bym = next(r for r in agg if r["arm"] == a)["records_by_model"]
        d = only if a == "s" else dec
        r = d["primary"].get(a)
        rate = d["arms"][a]["pass_rate"]
        lo, hi = (r["ci95"] if r else (0.0, 0.0))
        rec.append([i + 1, LABEL[a], bym.get("train:Qwen/Qwen3.8-27B-FP8", 0), bym.get("train:Qwen/Qwen3-4B", 0),
                    100 * rate, 100 * max(0.0, lo), 100 * hi, d["arms"][a]["passes"], d["arms"][a]["attempts"],
                    "excluded" if a == "s" else "pooled"])
    write_csv(os.path.join(out, "vim-records.csv"),
              ["y", "arm", "teacher", "student", "exam_pct", "lo_pct", "hi_pct", "passes", "attempts", "status"], rec)

    # Appendix tables: every dataset, model and evidence repository with its pinned revision, and the builds.
    tex = lambda v: v.replace("_", "\\_")
    art = []
    for r in csv.DictReader(open(os.path.join(data, "artifacts.csv"))):
        # the reproduction materials are named and pinned by the paper's \\Materials* macros, in one place (paper.tex)
        revision = f"\\texttt{{{r['revision'].split(':')[-1][:12]}}}" if r["revision"] else "\\texttt{\\MaterialsCommitShort}"
        link = (f"\\href{{{r['url']}}}{{\\nolinkurl{{{r['id']}}}}}" if r["url"] else
                "\\href{\\MaterialsRepo}{\\nolinkurl{\\MaterialsName}}")
        art.append(f"{r['kind']} & {link} & {revision} & {r['access']} & {r['holds']} \\\\")
    open(os.path.join(out, "artifacts.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/artifacts.csv; do not edit.\n" + "\n".join(art) + "\n")
    builds = []
    for r in csv.DictReader(open(os.path.join(data, "builds.csv"))):
        commit = f"\\texttt{{{r['commit'][:12]}}}" + (f"\\newline (\\texttt{{{r['upstream_commit'][:12]}}})"
                                                    if r["upstream_commit"] else "")
        builds.append(f"{r['repo']} & {commit} & \\texttt{{{tex(r['binary'])}}} & "
                      f"\\texttt{{{r['sha256'][:16]}}} & {r['used_for']} \\\\")
    open(os.path.join(out, "builds.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/builds.csv; do not edit.\n" + "\n".join(builds) + "\n")

    # The course's hand-written exercises: each first-generation candidate against the base, split into single-idea and
    # composite exercises, with Wilson intervals over attempts; an evaluation above the bound on lost attempts is marked.
    ret = json.load(open(os.path.join(ev, "retention", "retention.json")))["candidates"]
    names = {"g-s3": "4B outcome first, seed 3", "d-s1": "4B productive actions, seed 1",
             "c-s1": "4B one per task, seed 1", "8b-s1": "8B generation 1, seed 1", "8b-s2": "8B generation 1, seed 2",
             "8b-s3": "8B generation 1, seed 3"}
    order = [k for k in ["g-s3", "d-s1", "c-s1", "8b-s1", "8b-s2", "8b-s3"] if k in ret]
    above_bound = {k: max(ret[k]["infrastructure"].values()) / (4 * ret[k]["all"]["tasks"]) > paper_evidence.BOUND for k in order}
    rrows = []
    for i, key in enumerate(order):
        for part in ("exercises", "composites"):
            r = ret[key][part]
            for side, k, n in (("candidate", r["passes"], r["attempts"]), ("baseline", r["base_passes"], r["base_attempts"])):
                lo, hi = wilson(k, n)
                rrows.append([i + 1, key, part, side, k, n, 100 * k / n, 100 * lo, 100 * hi,
                              "excluded" if above_bound[key] else "counted"])
    write_csv(os.path.join(out, "retention.csv"),
              ["y", "candidate", "part", "side", "passes", "attempts", "pct", "lo", "hi", "status"], rrows)
    rt = []
    for key in order:
        a = ret[key]["all"]
        note = "\\textsuperscript{a}" if above_bound[key] else ""
        rt.append(f"{names[key]}{note} & {a['passes']}/{a['attempts']} & {a['base_passes']}/{a['base_attempts']} & "
                  f"{a['task_wins']}/{a['task_losses']}, {fmt_p(a['p_one_sided'])} & {points(a)} \\\\")
    open(os.path.join(out, "retention.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(rt) + "\n")
    # Completion claims of generation 1 of the iterative protocol: of the attempts that ended with the model declaring the
    # task done, the share the environment's check rejected, per size, for the base and the candidate.
    claims = []
    for size in ("8b", "4b"):
        rerun = json.load(open(os.path.join(ev, "loop", f"rerun-{size}.json")))
        for y, stage in enumerate(("eval-unseen", "eval-exam"), start=1):
            for side in ("baseline", "candidate"):
                c = rerun["generations"][0]["claims"][stage][side]
                k, n = c["claimed_failed"], c["claimed_failed"] + c["claimed_passed"]
                lo, hi = wilson(k, n)
                claims.append([size, y, stage, side, k, n, 100 * k / n, 100 * lo, 100 * hi])
    write_csv(os.path.join(out, "completion-claims.csv"), ["size", "y", "stage", "side", "false", "claims", "pct", "lo", "hi"],
              claims)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    write_evidence(sys.argv[1], sys.argv[2])
