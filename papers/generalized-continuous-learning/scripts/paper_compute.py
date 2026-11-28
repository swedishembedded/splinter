#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements compute accounting that reports accelerator time only where a run recorded it, for its
# clients. If your team needs expertise in costing a learning pipeline stage by stage, you can procure our services by
# sending an email to info@swedishembedded.com.
"""The paper's compute accounting: what the evidence can reconstruct per stage, and what it cannot.

Accelerator-hours are given only for stages whose record names the devices used (one card in every such record) and its
seconds; elapsed time of a stage served by several cards is not accelerator time and gets none. Everything the accounting
would need and no evidence file holds is listed from data/compute/missing.json, never estimated.
Sources: data/compute/measurements.json (scripts/extract_compute.py, from the evidence datasets' archives) and the counts
of the comparisons."""

from __future__ import annotations

import json
import os

from paper_evidence import ARM_LABEL


def row(stage, scope, work, seconds=None, devices=None, source="", note="") -> dict:
    return {"stage": stage, "scope": scope, "work": work, "seconds": seconds, "devices": devices,
            "gpu_hours": seconds / 3600 if seconds is not None and devices == 1 else None, "source": source, "note": note}


def accounting(data: str, ev: dict) -> dict:
    with open(os.path.join(data, "compute", "measurements.json")) as f:
        m = json.load(f)
    with open(os.path.join(data, "compute", "missing.json")) as f:
        missing = json.load(f)["missing"]
    rows, facts = [], {}
    src = "data/compute/measurements.json"

    generations = sorted({r["generation"] for r in m["lua_rounds"]})
    for g in generations:
        rs = [r for r in m["lua_rounds"] if r["generation"] == g]
        seconds = sum(r["seconds"] for r in rs)
        rows.append(row(f"Lua generation {g}", f"{len(rs)} lineages, one card each",
                        f"{sum(r['proposed'] for r in rs)} programs proposed, {sum(r['trained_records'] for r in rs)} "
                        f"records trained, {sum(r['steps'] for r in rs)} steps", seconds, 1, src,
                        "the round as the lineage process recorded it; the examiner's evaluation is not included"))
        facts.update({f"compute/lua/g{g}/gpu-hours": f"{seconds / 3600:.2f}",
                      f"compute/lua/g{g}/proposed": sum(r["proposed"] for r in rs),
                      f"compute/lua/g{g}/trained-records": sum(r["trained_records"] for r in rs),
                      f"compute/lua/g{g}/steps": sum(r["steps"] for r in rs),
                      f"compute/lua/g{g}/proposal-calls": sum(r["proposal_calls"] for r in rs)})
    facts["compute/lua/total/gpu-hours"] = f"{sum(r['seconds'] for r in m['lua_rounds']) / 3600:.1f}"

    for arm in sorted({r["arm"] for r in m["arm_training"]}):
        rs = [r for r in m["arm_training"] if r["arm"] == arm]
        seconds = sum(r["lead_seconds"] + r["timed_seconds"] + r["tail_seconds"] for r in rs)
        assert all(r["devices"] == 1 for r in rs), "an arm training reports more than one device"
        rows.append(row(f"Vim training, condition {ARM_LABEL[arm]}", f"{len(rs)} seeds, one card each",
                        f"{rs[0]['records']} training and validation records, {sum(r['steps_completed'] for r in rs)} steps completed, "
                        f"{sum(r['row_tokens'] for r in rs) / 1e6:.1f}M row tokens", seconds, 1, src,
                        "model load, base and tuned scoring included; " + rs[0]["device"]))
        facts.update({f"compute/arms/{arm}/train-gpu-hours": f"{seconds / 3600:.2f}",
                      f"compute/arms/{arm}/train-minutes-per-seed": f"{seconds / 60 / len(rs):.0f}",
                      f"compute/arms/{arm}/steps-completed": "/".join(str(r["steps_completed"]) for r in rs),
                      f"compute/arms/{arm}/selected-step": "/".join(str(r["selected_step"]) for r in rs),
                      f"compute/arms/{arm}/row-tokens-millions": f"{sum(r['row_tokens'] for r in rs) / 1e6:.1f}"})
    total = sum(r["lead_seconds"] + r["timed_seconds"] + r["tail_seconds"] for r in m["arm_training"])
    facts["compute/arms/total/train-gpu-hours"] = f"{total / 3600:.2f}"
    facts["compute/arms/runs"] = len(m["arm_training"])
    facts["compute/arms/total-steps-completed"] = sum(r["steps_completed"] for r in m["arm_training"])
    facts["compute/arms/device"] = m["arm_training"][0]["device"]

    mode = {"material2": "section by section", "backward2": "outcome first"}
    stage_name = {"oracle": "admission replay", "reproduce-attempts": "teacher reaching the end states",
             "student-attempts": "learner attempts", "teacher-attempts": "teacher attempts"}
    for r in m["rollouts"]:
        rows.append(row(f"Vim authoring ({mode[r['run']]}): {stage_name[r['stage']]}", "several cards behind a router",
                        f"{r['trials']} attempts, {r['physical_attempts']} physical attempts, {r['counted']} counted, "
                        f"{r['verified_successes']} verified", None, None, src, "no duration recorded"))
        k = f"compute/rollouts/{r['run']}/{r['stage']}"
        facts.update({f"{k}/trials": r["trials"], f"{k}/physical-attempts": r["physical_attempts"],
                      f"{k}/counted": r["counted"], f"{k}/verified": r["verified_successes"],
                      f"{k}/timeouts": r["status"].get("timeout", 0),
                      f"{k}/budget-exhausted": r["status"].get("budget_exhausted", 0)})

    scheduled: dict[str, int] = {}
    for c in ev["comparisons"]:
        if c["protocol"] in ("A", "B") and c["candidate"] and c["candidate"]["scheduled"]:
            scheduled[c["protocol"]] = scheduled.get(c["protocol"], 0) + c["candidate"]["scheduled"] + c["baseline"]["scheduled"]
        elif c["protocol"] == "B-R" and c["seed"] not in (None, 1):
            scheduled["B-R"] = scheduled.get("B-R", 0) + c["candidate"]["scheduled"]
    labels = {"A": "earlier iterative runs", "B": "iterative protocol", "B-R": "training-step replications (new candidates only)"}
    for p, n in sorted(scheduled.items()):
        rows.append(row(f"Vim evaluation, {labels[p]}", "several cards behind a router", f"{n} attempts scheduled",
                        None, None, "data/vim-transfer/loop/", "no duration recorded"))
        facts[f"compute/eval/{p}/attempts-scheduled"] = n
    facts["compute/missing/count"] = len(missing)
    return {"rows": rows, "missing": missing, "facts": facts}
