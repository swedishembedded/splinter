#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.
"""verify-tasks.py EVIDENCE TASKS: compare the task trees under TASKS with the files the authoring runs pinned.

EVIDENCE is the unpacked material-manifests archive of the evidence dataset, whose manifests list every file of the
tasks a run pinned with its SHA-256. Prints one line per tree and fails when a tree differs from the run's."""
import hashlib, json, os, sys
evidence, tasks = sys.argv[1], sys.argv[2]
for run, stage, tree in [("material2", "tasks", "forward"), ("backward2", "tasks", "backward"),
                         ("material2", "exams", "course")]:
    pinned = json.load(open(f"{evidence}/{run}/{stage}/manifest.json"))["files"]
    want = {f["path"]: f["digest"] for f in pinned if "/" in f["path"]}
    have = {}
    for d, _, names in os.walk(os.path.join(tasks, tree)):
        for n in names:
            p = os.path.join(d, n)
            have[os.path.relpath(p, os.path.join(tasks, tree))] = \
                "sha256:" + hashlib.sha256(open(p, "rb").read()).hexdigest()
    same = sum(have.get(k) == v for k, v in want.items())
    gone = sorted({k.split("/")[1] for k in want if k not in have})
    print(f"{tree}: {same} of {len(want)} pinned files identical, {len(have) - same} other files;"
          f" tasks not published: {gone}")
    if len(have) != same or any(k in have and have[k] != v for k, v in want.items()):
        sys.exit(f"{tree}: the tree differs from the run's")
