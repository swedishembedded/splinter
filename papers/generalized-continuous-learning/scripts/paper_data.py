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
decision/*.json, material/funnel.json, loop/*.json).

usage: paper_data.py DATA_DIR OUT_DIR"""

from __future__ import annotations

import csv
import json
import math
import os
import sys

import paper_claims
import paper_compute
import paper_evidence
from paper_evidence import Tex, fmt_p, rate_diff
from paper_stats import ALPHA, wilson

ARMS = ["b", "c", "d", "f", "g"]
# The arms by their training material; the registration's letters stay in the appendix and the evidence's file names.
LABEL = {"b": "all verified", "c": "one per task", "d": "productive actions", "f": "shuffled requests",
         "g": "outcome first", "s": "student only"}

def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])


def g2_macros(prefix: str, e: dict) -> dict:
    """Macros of a generation measured against the standing champion: exam, own held-out tasks, forgetting gate."""
    m = {}
    for part, key in (("exam", "Exam"), ("heldout", "Held"), ("forget", "Forget")):
        x = e[part]
        m[f"{prefix}{key}"] = x["passes"]
        m[f"{prefix}Champ{key}"] = x["champion_passes"]
        m[f"{prefix}{key}Attempts"] = x["attempts"]
        m[f"{prefix}{key}Wins"] = x["wins"]
        m[f"{prefix}{key}Losses"] = x["losses"]
        m[f"{prefix}{key}P"] = f"{x['p_one_sided']:.2f}"
        m[f"{prefix}{key}Diff"] = f"${x['diff']:+.3f}$ [${x['ci95'][0]:+.3f}$, ${x['ci95'][1]:+.3f}$]"
    return m


def vim_generations(size: str, rerun: dict, replicates: dict) -> list[dict]:
    """The exam pass rate of one size's rerun lineage by generation, from its paired base (generation 0) through each
    generation's own exam measurement, plus the other training seeds of every generation step. The seeds of step k are
    retrained from the same champion as the lineage's generation k, so their spread is between training seeds of one
    step, not between independent lineages; seeds still running are left out."""
    def row(generation, kind, side, promoted):
        return {"generation": generation, "kind": kind, "passes": side[0], "attempts": side[1],
                "pct": 100 * side[0] / side[1], "promoted": promoted}

    rows, lineage_runs = [], set()
    for g in rerun["generations"]:
        e = next(e for e in g["evaluations"] if e["purpose"] == "exam")
        if g["generation"] == 1:
            rows.append(row(0, "lineage", (e["baseline"]["passed"], e["baseline"]["counted"]), 1))
        rows.append(row(g["generation"], "lineage", (e["candidate"]["passed"], e["candidate"]["counted"]),
                        1 if g["promoted"] else 0))
        lineage_runs.add(g["run"])
    for step in replicates["steps"]:
        if step["size"] != size:
            continue
        for s in step["seeds"]:
            if s["run"] not in lineage_runs and s["seed"] not in step["unfinished"]:
                rows.append(row(step["generation"], "seed", s["evaluations"]["exam"]["candidate"], ""))
    return rows


def vim_steps(rerun: dict, model: str = "4B") -> list[dict]:
    """The registered exam comparisons of one size's lineage: each generation against the champion it faced (the base for
    generation 1). The registered test is a one-sided sign test over exams with Holm over the size's generations; the
    evidence holds the stage's test over paired attempt slots instead, so a comparison holds only when the task-level
    test is significant however the slot counts fall over the exams, and is otherwise not computable from the evidence.
    A comparison with more uncounted slots than the registered 2% bound is excluded. The interval is Newcombe's for a
    difference of two proportions: it uses neither the pairing nor the exams the attempts belong to (descriptive)."""
    rows = []
    for c in paper_evidence.finish(paper_evidence.protocol_b(rerun, model)):
        if c["purpose"] != "exam":
            continue
        a, b = c["candidate"], c["baseline"]
        lo, hi = c["attempt_interval"]
        rows.append({"label": f"{c['generation']} vs {c['against'].split()[-1]}", "after": (a["passed"], a["counted"]),
                     "before": (b["passed"], b["counted"]), "diff": 100 * paper_evidence.rate_diff(c), "lo": 100 * lo,
                     "hi": 100 * hi, "outcome": c["outcome"], "excluded": int(c["excluded"]),
                     "holds": int(c["outcome"] == "improvement supported"),
                     "decidable": int(c["excluded"] or c["task_p_high"] <= ALPHA or c["task_p_low"] > ALPHA)})
    return rows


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
    for r in registry["ledger"]:
        facts[f"ledger/{r['claim']}"] = r["status"]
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
                                          "yes" if c["registered"] else "no", c["status"]] for c in registry["claims"]])
    write_rows(out, "ledger.tex", [[r["capability"], r["status"], Tex(f"\\texttt{{{r['claim']}}}")] for r in registry["ledger"]])

    def pair(s):
        return f"{s['passed']}/{s['counted']}"

    def task_p(c):
        if c["task_p"] is not None:
            return fmt_p(c["task_p"])
        return "none" if c["task_p_high"] is None else Tex(f"{fmt_p(c['task_p_low'])} to {fmt_p(c['task_p_high'])}")

    kinds = {"target": "own held-out tasks", "retention": "earlier held-out tasks", "exam": "exams"}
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
    for name, (header, rows) in iterative_figures(cs).items():
        write_csv(os.path.join(out, name), header, rows)

    by_file: dict[str, dict] = {}
    for c in cs:
        if c["wins"] is not None:
            e = by_file.setdefault((c["evidence"], c["unit"]), {"n": 0, "meta": c["metadata_test"]})
            e["n"] += 1
    how = {paper_evidence.TASK: "recorded", paper_evidence.SLOT: "bounds only",
           paper_evidence.POOLED: "no (shared tasks and champion)"}
    write_rows(out, "unit-audit.tex", [[Tex(f"\\nolinkurl{{{f.split('data/')[-1]}}}"), e["n"], unit, e["meta"] or "not stated",
                                        how[unit]] for (f, unit), e in sorted(by_file.items())])

    names = {"lua/step1": "Generation 1 vs base", "lua/step2": "Generation 2 vs 1", "lua/step3": "Generation 3 vs 2",
             "lua/step4": "Generation 4 vs 3", "lua/gen4-over-base": "Generation 4 vs base",
             "lua/gen4-over-base/new-families": Tex("\\quad never-examined families")}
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
        table.append(f"{LABEL[a]} & {comp['train_records']} & {s['passes']} ({per_seed}) & "
                     f"{s['tasks_solved']} & {s['base_passes']}/{s['base_attempts']} & {cell(pr, True)} & "
                     f"{cell(vf, False)} \\\\")
    open(os.path.join(out, "vim-transfer-table.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(table) + "\n")

    sec_rows = []
    for k, r in sec["secondary"].items():
        x, y = k.split("-vs-")
        sec_rows.append(f"{LABEL[x]} vs {LABEL[y]} & {r['wins']}/{r['losses']} & {fmt_p(r['p_two_sided'])} & "
                        f"${r['diff']:+.3f}$ [${r['ci95'][0]:+.3f}$, ${r['ci95'][1]:+.3f}$] \\\\")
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
        t1.append(f"{LABEL[a]} & {r['tasks']} & {s1['passes']}/{s1['attempts']} ({s1['pass_rate']:.3f}) & "
                  f"{s1['base_passes']}/{s1['base_attempts']} & {test} & "
                  f"${r['diff']:+.3f}$ [${r['ci95'][0]:+.3f}$, ${r['ci95'][1]:+.3f}$] \\\\")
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
    fwd = [["sections", st["sections"]["items"]],
           ["proposal sets", st["proposed"]["items"] + st["proposed-b"]["items"] + st["proposed-c"]["items"]],
           ["candidate tasks", fw["admission"]["candidates"]],
           ["admitted", fw["admission"]["admitted"]],
           ["oracle solved", fw["attempts"]["oracle"]["tasks_solved"]],
           ["teacher solved", fw["attempts"]["teacher-attempts"]["tasks_solved"]],
           ["student solved", fw["attempts"]["student-attempts"]["tasks_solved"]]]
    bst = bw["stages"]
    bwd = [["sections", bst["sections"]["items"]],
           ["proposal sets", bst["proposed"]["items"]],
           ["candidate tasks", bw["proposals"]["proposed"]],
           ["to reproduce", bw["proposals"]["admitted"]],
           ["reached", bw["attempts"]["reproduce-attempts"]["tasks_solved"]],
           ["replayable", bst["describe-items"]["items"]],
           ["admitted", bw["admission"]["admitted"]],
           ["oracle solved", bw["attempts"]["oracle"]["tasks_solved"]],
           ["teacher solved", bw["attempts"]["teacher-attempts"]["tasks_solved"]],
           ["student solved", bw["attempts"]["student-attempts"]["tasks_solved"]]]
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
            f"{mode[m]} & {model[w]} & {n} & {r:.3f} & {t} & {sv} \\\\" for m, w, n, _, r, t, sv in rates) + "\n")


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
                # the registered comparison with the base, or for the control its exploratory one
                r = d["primary"].get(a) or sd.get("exploratory", {}).get(f"{a}-vs-base")
                rate = d["arms"][a]["pass_rate"]
                lo, hi = r["ci95"]
                base = d["arms"][a]["base_passes"] / d["arms"][a]["base_attempts"]
                pooled.append([name, LABEL[a], ARMS.index(a) + 1, rate, base, max(0.0, base + lo), base + hi])  # a rate is >= 0
    write_csv(os.path.join(out, "vim-transfer-pooled.csv"), ["eval", "arm", "x", "rate", "base", "lo", "hi"], pooled)

    # The Lua run's registered comparisons with the examiner's 95% intervals (percentage points).
    comp = json.load(open(os.path.join(data, "rsi5-groups-G.json")))["comparisons"]
    steps = [("1 vs base", comp["step1"]), ("2 vs 1", comp["step2"]), ("3 vs 2", comp["step3"]), ("4 vs 3", comp["step4"]),
             ("4 vs base", comp["gen4-over-base"]), ("new families", comp["gen4-over-base"]["strata"]["family_set:v2"])]
    write_csv(os.path.join(out, "lua-steps.csv"), ["x", "label", "diff", "lo", "hi", "holds"],
              [[i + 1, lab, 100 * c["difference"], 100 * c["interval"][0], 100 * c["interval"][1],
                1 if c["interval"][0] > 0 else 0] for i, (lab, c) in enumerate(steps)])

    # The Vim loop rerun's exam pass rate by generation per size, like the Lua run's items right by generation.
    reps = json.load(open(os.path.join(ev, "loop", "seed-replicates.json")))
    vim_gen = []
    for size in ("4B", "8B"):
        rerun = json.load(open(os.path.join(ev, "loop", f"rerun-{size.lower()}.json")))
        vim_gen += [[size, r["generation"], r["kind"], r["passes"], r["attempts"], r["pct"], r["promoted"]]
                    for r in vim_generations(size, rerun, reps)]
    write_csv(os.path.join(out, "vim-generations.csv"),
              ["size", "generation", "kind", "passes", "attempts", "pct", "promoted"], vim_gen)

    # ... and its registered comparisons per size, for the figure and the table that mirror the Lua run's.
    vim_cmp, vim_tab = [], []
    for size in ("4B", "8B"):
        rerun = json.load(open(os.path.join(ev, "loop", f"rerun-{size.lower()}.json")))
        vim_tab.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{Qwen3-{size}}}}} \\\\")
        for x, r in enumerate(vim_steps(rerun, size), start=1):
            vim_cmp.append([size, x, r["label"], r["diff"], r["lo"], r["hi"], r["holds"], r["excluded"]])
            gen, before = r["label"].split(" vs ")
            pct = lambda kn: f"{100 * kn[0] / kn[1]:.2f}\\%"
            verdict = ("excluded$^\\dagger$" if r["excluded"] else "holds" if r["holds"] else
                       "does not hold" if r["decidable"] else "not computable$^\\ddagger$")
            vim_tab.append(f"\\quad Generation {gen} vs {before} & {pct(r['after'])} & {pct(r['before'])} & "
                           f"${r['diff']:+.2f}$ [${r['lo']:+.2f}$, ${r['hi']:+.2f}$] & {verdict} \\\\")
    write_csv(os.path.join(out, "vim-steps.csv"), ["size", "x", "label", "diff", "lo", "hi", "holds", "excluded"], vim_cmp)
    open(os.path.join(out, "vim-steps.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(vim_tab) + "\n")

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
                    100 * rate, 100 * max(0.0, lo), 100 * hi, d["arms"][a]["passes"], d["arms"][a]["attempts"]])
    write_csv(os.path.join(out, "vim-records.csv"),
              ["y", "arm", "teacher", "student", "exam_pct", "lo_pct", "hi_pct", "passes", "attempts"], rec)

    # The headline: exam pass rate per generation of the loop, per model size, and the teacher's level for reference. A
    # generation examined in one seed carries the Wilson 95% interval over its attempts; one examined in several seeds
    # (the champion and its replicates) carries the mean over seeds and their range, and its seeds are plotted too.
    # Generation 0 is the base, pooled over the paired base runs of that generation's seeds.
    loop = json.load(open(os.path.join(ev, "loop", "loop.json")))
    lrows, srows = [], []
    crows = []
    for size, allgens in loop["sizes"].items():
        gens = [e for e in allgens if e.get("against") != "champion"]
        # a later generation's candidate, measured against the standing champion: plotted on its own (open if it
        # was not promoted), with the champion's measurement in the same stage beside it
        for e in (e for e in allgens if e.get("against") == "champion"):
            x = e["exam"]
            for who, k, n in (("candidate", x["passes"], x["attempts"]), ("champion", x["champion_passes"], x["champion_attempts"])):
                lo, hi = wilson(k, n)
                crows.append([size, e["generation"], who, int(e["promoted"]), k, n, 100 * k / n, 100 * lo, 100 * hi])
        first = [gens[0]] + gens[0]["replicates"]
        k0, n0 = sum(e["base_passes"] for e in first), sum(e["base_attempts"] for e in first)
        lo, hi = wilson(k0, n0)
        lrows.append([size, 0, k0, n0, 100 * k0 / n0, 100 * lo, 100 * hi, 1])
        for e in gens:
            seeds = [e] + e["replicates"]
            rates = [100 * x["passes"] / x["attempts"] for x in seeds]
            k, n = sum(x["passes"] for x in seeds), sum(x["attempts"] for x in seeds)
            if len(seeds) == 1:
                lo, hi = wilson(k, n)
                lo, hi = 100 * lo, 100 * hi
            else:
                lo, hi = min(rates), max(rates)
            lrows.append([size, e["generation"], k, n, sum(rates) / len(rates), lo, hi, len(seeds)])
            srows += [[size, e["generation"], r] for r in rates]
    write_csv(os.path.join(out, "loop.csv"), ["size", "generation", "passes", "attempts", "pct", "lo", "hi", "seeds"], lrows)
    write_csv(os.path.join(out, "loop-seeds.csv"), ["size", "generation", "pct"], srows)
    write_csv(os.path.join(out, "loop-candidates.csv"),
              ["size", "generation", "who", "promoted", "passes", "attempts", "pct", "lo", "hi"], crows)
    g2 = next(e for e in loop["sizes"]["4B"] if e.get("against") == "champion" and e["generation"] == 2)
    e2 = next(e for e in loop["sizes"]["8B"] if e.get("against") == "champion" and e["generation"] == 2)
    teacher = loop["teacher_exam"]
    g1 = loop["sizes"]["4B"][0]
    e1 = loop["sizes"]["8B"][0]
    cal = loop["base_calibration"]
    s_only = only["arms"]["s"]

    # Appendix tables: every dataset, model and evidence repository with its pinned revision, and the builds.
    tex = lambda v: v.replace("_", "\\_")
    art = []
    for r in csv.DictReader(open(os.path.join(data, "artifacts.csv"))):
        art.append(f"{r['kind']} & \\href{{{r['url']}}}{{\\nolinkurl{{{r['id']}}}}} & \\texttt{{{r['revision'].split(':')[-1][:12]}}} & "
                   f"{r['holds']} & {r['used_by']} \\\\")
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

    # Retention: each generation-1-era candidate against the base on the course's hand-written practice tasks, split into
    # exercises and composites, with Wilson intervals over attempts.
    ret = json.load(open(os.path.join(ev, "retention", "retention.json")))["candidates"]
    names = {"g-s3": "4B generation 1 (outcome first, s3)", "d-s1": "4B productive actions, s1",
             "c-s1": "4B one per task, s1", "8b-s1": "8B generation 1, s1", "8b-s2": "8B generation 1, s2",
             "8b-s3": "8B generation 1, s3"}
    order = [k for k in ["g-s3", "d-s1", "c-s1", "8b-s3", "8b-s1", "8b-s2"] if k in ret]
    rrows = []
    for i, key in enumerate(order):
        for part in ("exercises", "composites"):
            r = ret[key][part]
            for side, k, n in (("candidate", r["passes"], r["attempts"]), ("baseline", r["base_passes"], r["base_attempts"])):
                lo, hi = wilson(k, n)
                rrows.append([i + 1, key, part, side, k, n, 100 * k / n, 100 * lo, 100 * hi])
    write_csv(os.path.join(out, "retention.csv"), ["y", "candidate", "part", "side", "passes", "attempts", "pct", "lo", "hi"], rrows)
    rt = []
    for key in order:
        a = ret[key]["all"]
        rt.append(f"{names[key]} & {a['passes']}/{a['attempts']} & {a['base_passes']}/{a['base_attempts']} & "
                  f"{a['task_wins']}/{a['task_losses']}, {fmt_p(a['p_one_sided'])} & "
                  f"${a['diff']:+.3f}$ [${a['ci95'][0]:+.3f}$, ${a['ci95'][1]:+.3f}$] \\\\")
    open(os.path.join(out, "retention.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n" + "\n".join(rt) + "\n")
    g1r = ret["g-s3"]["all"]
    e1r = ret["8b-s1"]["all"]

    # The loop rerun after the recipe fixes, per size: per generation step, each evaluation's two arms measured in one
    # stage (the champion it would replace and the new generation), the exam per measurement, and the completion claims
    # of generation 1's arms.
    kinds = {"target": "own held-out", "retention-g1": "gen.~1 held-out", "retention-g2": "gen.~2 held-out", "exam": "exams"}
    steps, exams, claims = [], [], []
    for size in ("8b", "4b"):
        rerun = json.load(open(os.path.join(ev, "loop", f"rerun-{size}.json")))
        row = 0
        for g in rerun["generations"]:
            for e in g["evaluations"]:
                row += 1
                for side in ("baseline", "candidate"):
                    k, n = e[side]["passed"], e[side]["counted"]
                    lo, hi = wilson(k, n)
                    steps.append([size, row, g["generation"], e["purpose"], kinds[e["purpose"]], side, k, n, 100 * k / n,
                                  100 * lo, 100 * hi, "excluded" if e["unpaired_slots"] > 0.02 * e[side]["trials"] else "counted"])
                if e["purpose"] == "exam":
                    for side, x in (("baseline", g["generation"] - 0.5), ("candidate", g["generation"])):
                        k, n = e[side]["passed"], e[side]["counted"]
                        lo, hi = wilson(k, n)
                        exams.append([size, x, g["generation"], side, k, n, 100 * k / n, 100 * lo, 100 * hi])
        for y, (stage, label) in enumerate((("eval-unseen", "own held-out"), ("eval-exam", "exams")), start=1):
            for side in ("baseline", "candidate"):
                c = rerun["generations"][0]["claims"][stage][side]
                k, n = c["claimed_failed"], c["claimed_failed"] + c["claimed_passed"]
                lo, hi = wilson(k, n)
                claims.append([size, y, label, side, k, n, 100 * k / n, 100 * lo, 100 * hi])
    write_csv(os.path.join(out, "rerun-steps.csv"),
              ["size", "y", "generation", "purpose", "kind", "side", "passes", "attempts", "pct", "lo", "hi", "claim"], steps)
    write_csv(os.path.join(out, "rerun-exam.csv"), ["size", "x", "generation", "side", "passes", "attempts", "pct", "lo", "hi"], exams)
    write_csv(os.path.join(out, "rerun-claims.csv"), ["size", "y", "set", "side", "false", "claims", "pct", "lo", "hi"], claims)

    # Counts the method diagram prints, as macros.
    macros = {"VimItems": st["sections"]["items"], "VimCandidates": fw["admission"]["candidates"],
              "VimAdmitted": fw["admission"]["admitted"], "VimOracle": fw["attempts"]["oracle"]["tasks_solved"],
              "VimBwProposals": bw["proposals"]["proposed"], "VimBwReached": bw["attempts"]["reproduce-attempts"]["tasks_solved"],
              "VimBwAdmitted": bw["admission"]["admitted"], "VimExams": 100,
              "TeacherExamPct": f"{100 * teacher['passes'] / teacher['attempts']:.0f}", "TeacherExamPasses": teacher["passes"],
              "TeacherExamAttempts": teacher["attempts"], "TeacherExamSolved": teacher["exams_solved"],
              "TeacherFirstAttempt": f"{teacher['first_attempt_rate']:.2f}",
              "LoopFourGOnePasses": g1["passes"], "LoopFourGOneAttempts": g1["attempts"],
              "LoopFourGOneBasePasses": g1["base_passes"], "LoopFourGOneBaseAttempts": g1["base_attempts"],
              "LoopFourGOneWins": g1["vs_base"]["wins"], "LoopFourGOneLosses": g1["vs_base"]["losses"],
              "LoopFourGOneP": f"{g1['vs_base']['p_one_sided']:.5f}".rstrip("0"),
              "LoopFourGOneSolved": g1["exams_solved"],
              "LoopFourGOneHeldout": f"{g1['release_heldout']['passes'] / g1['release_heldout']['attempts']:.3f}",
              "LoopFourGOneHeldoutBase": f"{g1['release_heldout']['base_passes'] / g1['release_heldout']['base_attempts']:.3f}",
              "LoopEightGOnePasses": e1["passes"], "LoopEightGOneAttempts": e1["attempts"],
              "LoopEightGOneBasePasses": e1["base_passes"], "LoopEightGOneBaseAttempts": e1["base_attempts"],
              "LoopEightGOneWins": e1["vs_base"]["wins"], "LoopEightGOneLosses": e1["vs_base"]["losses"],
              "LoopEightGOneP": fmt_p(e1["vs_base"]["p_one_sided"]), "LoopEightGOneSolved": e1["exams_solved"],
              "LoopEightRepOnePasses": e1["replicates"][0]["passes"], "LoopEightRepOneBaseAttempts": e1["replicates"][0]["base_attempts"],
              "LoopEightRepOneWins": e1["replicates"][0]["vs_base"]["wins"], "LoopEightRepOneSolved": e1["replicates"][0]["exams_solved"],
              "LoopEightRepTwoPasses": e1["replicates"][1]["passes"], "LoopEightRepTwoBaseAttempts": e1["replicates"][1]["base_attempts"],
              "LoopEightRepTwoWins": e1["replicates"][1]["vs_base"]["wins"], "LoopEightRepTwoSolved": e1["replicates"][1]["exams_solved"],
              **g2_macros("GTwo", g2), **g2_macros("GTwoEight", e2),
              "LoopEightMeanPct": f"{sum(100 * x['passes'] / x['attempts'] for x in [e1] + e1['replicates']) / 3:.1f}",
              "BaseCalFourAttempts": cal["4B"]["attempts"], "BaseCalFourPasses": cal["4B"]["passes"],
              "BaseCalEightAttempts": cal["8B"]["attempts"], "BaseCalEightPasses": cal["8B"]["passes"],
              "StudentOnlyPasses": s_only["passes"], "StudentOnlyAttempts": s_only["attempts"],
              "StudentOnlyBaseAttempts": s_only["base_attempts"],
              "RetainPasses": g1r["passes"], "RetainAttempts": g1r["attempts"], "RetainBasePasses": g1r["base_passes"],
              "RetainBaseAttempts": g1r["base_attempts"], "RetainWins": g1r["task_wins"], "RetainLosses": g1r["task_losses"],
              "RetainTasks": g1r["tasks"], "RetainEightPasses": e1r["passes"], "RetainEightBasePasses": e1r["base_passes"],
              "RetainEightBaseAttempts": e1r["base_attempts"], "RetainEightWins": e1r["task_wins"],
              "RetainEightLosses": e1r["task_losses"],
              "RetainEightMinWins": min(ret[k]["all"]["task_wins"] for k in ret if k.startswith("8b")),
              "RetainEightMaxWins": max(ret[k]["all"]["task_wins"] for k in ret if k.startswith("8b")),
              "RetainEightMinLosses": min(ret[k]["all"]["task_losses"] for k in ret if k.startswith("8b")),
              "RetainEightMaxLosses": max(ret[k]["all"]["task_losses"] for k in ret if k.startswith("8b"))}
    open(os.path.join(out, "numbers.tex"), "w").write(
        "% Generated by scripts/paper_data.py from data/; do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    write_evidence(sys.argv[1], sys.argv[2])
