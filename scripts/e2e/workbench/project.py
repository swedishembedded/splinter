# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements learning projects whose capabilities, tasks and
# agents are stated in a few small files, for its clients. If your team needs
# expertise in specifying what a model should learn and how it is measured, you
# can procure our services by sending an email to info@swedishembedded.com.
"""What the qualification's person writes by hand: the capability (adding two numbers into `answer.txt`), the tasks
of each collection, the agent profile that runs sven on its mock model, the environments, the policies and the
dataset specification. Every file written here is counted as a hand-written configuration file."""

from __future__ import annotations

from pathlib import Path

# The training task and the trajectory the person corrects: sven's mock model waits in a command on it, and only
# the person's correction makes it write the answer.
BASE_TASK = "train/001-sum"
BASE_INSTRUCTION = "Compute the sum of 2 and 3 and write only the result, as digits, into answer.txt."
CORRECTION = "correction: write the answer now"
# The variants the scripted author writes: (a, b, the mock's answer or None when it answers nothing). The mock
# solves three, answers one wrongly and leaves two alone, so curation has both kinds to decide.
VARIANTS = [(4, 4, 8), (6, 1, 7), (3, 9, 12), (5, 5, 55), (8, 1, None), (7, 2, None)]
# Unseen tasks: the held-out collection (the capability's evaluation and baseline), transfer (other wording) and
# retention (another procedure, multiplication).
HELD = [(11, 12), (20, 21), (30, 5), (7, 6), (14, 15), (40, 2)]
TRANSFER = [(13, 13), (25, 4), (16, 3)]
RETENTION = [(3, 4), (6, 5), (2, 9)]


def sum_instruction(a: int, b: int) -> str:
    return f"Compute the sum of {a} and {b} and write only the result, as digits, into answer.txt."


def transfer_instruction(a: int, b: int) -> str:
    return f"Add {a} to {b}; the file answer.txt must then hold the total and nothing else."


def product_instruction(a: int, b: int) -> str:
    return f"Multiply {a} by {b} and write only the product, as digits, into answer.txt."


def mock_responses(sleep_seconds: int) -> str:
    """Sven's mock model, matched against the last user message: the base task waits, a correction writes its
    answer, and each variant gets its scripted answer."""
    rules = [("starts_with", "correction:", "echo 5 > /app/answer.txt", "Corrected."),
             ("contains", "sum of 2 and 3", f"sleep {sleep_seconds}", "Waited.")]
    rules += [("contains", f"sum of {a} and {b}", f"echo {answer} > /app/answer.txt", "Done.")
              for a, b, answer in VARIANTS if answer is not None]
    lines = ["responses:"]
    for index, (kind, pattern, command, reply) in enumerate(rules):
        lines += [f"  - match_type: {kind}", f'    pattern: "{pattern}"', "    tool_calls:",
                  f"      - id: tc-{index}", "        tool: shell", "        args:",
                  f'          shell_command: "{command}"', f'    after_tool_reply: "{reply}"']
    lines += ["  - match_type: default", '    reply: "Nothing to do."']
    return "\n".join(lines) + "\n"


def variants() -> list[dict]:
    return [{"title": f"sum of {a} and {b}", "instruction": sum_instruction(a, b), "files": {},
             "expected": {"answer.txt": f"{a + b}\n"}} for a, b, _ in VARIANTS]


CAPABILITY = """\
schema: splinter.capability/v1
description: Add two numbers and write only the sum into answer.txt.
tasks: [collections/tasks.yaml]
objectives: [sft]
evaluations: [collections/held.yaml]
acceptance: { min_pass_rate: 0.8, min_difference: 0.5 }
retention: { collections: [collections/retention.yaml], max_drop: 0.1 }
collections:
  baseline: [collections/held.yaml]
  transfer: [collections/transfer.yaml]
"""

# The live environment: confined, with the network open so sven's mock can serve its control socket (a confined
# network refuses every Unix socket). The agent's model is its own mock, so it reaches no model over the network.
LIVE_ENVIRONMENT = """\
schema: splinter.environment/v1
sandbox:
  provider: confined
  resources: { cpus: 2, memory_gb: 4, timeout: 10m }
network: { mode: open }
image: { dockerfile: Dockerfile, workspace: /app }
"""

PROFILE = """\
agent: sven
args: [--model, mock]
files: [mock/responses.yaml]
environment_variables: { SVEN_MOCK_RESPONSES: /splinter/files/mock/responses.yaml }
"""

GRADING_POLICY = """\
schema: splinter.grading-policy/v1
name: careful
version: 1
criteria:
  - { criterion: correctness, by: verifier }
  - { criterion: tool-use, by: code, measure: failed-calls }
  - { criterion: independence, by: code, measure: intervened }
"""

CURATION_POLICY = """\
schema: splinter.curation-policy/v1
name: sums
version: 1
objectives: [sft]
admission:
  verified: true
  evidence: [original, verified-derived]
  exclude_intervened: false
rules: |
  Approve what the verifier passed; reject what it failed.
model: curator
review: { always: false }
calibration:
  min_labelled: 4
  max_false_acceptance: 0.7
  max_false_rejection: 0.7
  min_admission_agreement: 0.5
examples: 8
"""


def dataset_spec(runs: list[str]) -> str:
    sources = "".join(f"  - run: {run}\n" for run in runs)
    return (f"schema: splinter.dataset-spec/v1\nname: sums-sft\ntarget: \"brain:local/toy\"\nsources:\n{sources}"
            "collections: [collections/tasks.yaml]\nannotations: annotations/messages.jsonl\n"
            "reviews: reviews/decisions.jsonl\ncuration: sums\nadmit: [original, verified-derived]\n"
            "max_seq_len: 4096\nusage_policy: redistributable\nseed: 11\n")


def collection(name: str, root: str) -> str:
    return f"schema: splinter.collection/v1\nname: {name}\nroot: {root}\n"


def write(path: Path, text: str, written: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    written.append(path)
