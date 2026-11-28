#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements compute accounting for training experiments from the records the runs themselves
# wrote, for its clients. If your team needs expertise in measuring what a learning pipeline costs per stage, you can
# procure our services by sending an email to info@swedishembedded.com.
"""The compute measurements the published evidence archives hold, as data/compute/measurements.json.

Read from the unpacked archives of the two evidence datasets, nothing estimated:
  ARM_RUNS   runs/arm-runs.tar.zst of swedishembedded/source-to-transfer-evidence: each arm-seed's training report
             (lora/report.json: steps, timed seconds, tokens, the devices it ran on);
  MATERIAL   material/material-manifests.tar.zst of the same dataset: the rollout stages' attempt reports;
  LUA        records/rsi5-lineages.tar.xz of swedishembedded/generalized-continuous-learning-evidence: every lineage's
             rounds.jsonl (seconds of each generation's round, on the one card its process locked) and waves.jsonl.
No timestamps are copied.

usage: extract_compute.py ARM_RUNS_DIR MATERIAL_DIR LUA_DIR > data/compute/measurements.json"""

import glob
import json
import os
import re
import sys


def arm_training(root: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "arm-*", "lora", "report.json"))):
        run = path.split(os.sep)[-3]
        r = json.load(open(path))
        curve, speed = r["curve"], r["curve"]["speed"]
        devices = curve["parallel"]["reported"]["devices"]
        rows.append({"run": run, "arm": run.split("-")[1], "seed": int(run.rsplit("-s", 1)[1]), "records": r["records"],
                     "steps_budget": curve["steps"], "steps_completed": curve["steps_completed"],
                     "selected_step": curve["selected_step"], "steps_timed": speed["steps_timed"],
                     "timed_seconds": round(speed["seconds"], 1), "lead_seconds": round(speed["lead_seconds"], 1),
                     "tail_seconds": round(speed["tail_seconds"], 1), "row_tokens": speed["row_tokens"],
                     "devices": len(devices), "device": devices[0]["name"]})
    return rows


def rollouts(root: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "report.md"))):
        run, stage = path.split(os.sep)[-3:-1]
        text = open(path).read()
        head = dict(re.findall(r"^\| (trials|physical attempts|counted|verified successes) \| (\d+) \|$", text, re.M))
        status = dict(re.findall(r"^\| (budget_exhausted|graded|timeout|error|refused) \| (\d+) \|$", text, re.M))
        rows.append({"run": run, "stage": stage, **{k.replace(" ", "_"): int(v) for k, v in head.items()},
                     "status": {k: int(v) for k, v in status.items()}})
    return rows


def lua_rounds(root: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "lineages", "g*", "rounds.jsonl"))):
        lineage = path.split(os.sep)[-2]
        calls = {}
        for line in open(os.path.join(os.path.dirname(path), "waves.jsonl")):
            w = json.loads(line)
            calls[w["generation"]] = calls.get(w["generation"], 0) + w["calls"]
        for line in open(path):
            r = json.loads(line)
            rows.append({"lineage": lineage, "generation": r["generation"], "seconds": round(r["seconds"], 1),
                         "proposed": r["proposed"], "mispredicted": r["mispredicted"],
                         "trained_records": r["trained_records"], "steps": r["trained"]["steps"],
                         "proposal_calls": calls.get(r["generation"]), "devices": 1})
    return rows


if __name__ == "__main__":
    arm_dir, material_dir, lua_dir = sys.argv[1:4]
    json.dump({"schema": "paper.compute-measurements/1", "arm_training": arm_training(arm_dir),
               "rollouts": rollouts(material_dir), "lua_rounds": lua_rounds(lua_dir)}, sys.stdout, indent=1)
    print()
