# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements learning projects whose capabilities, tasks and
# agents are stated in a few small files, for its clients. If your team needs
# expertise in specifying what a model should learn and how it is measured, you
# can procure our services by sending an email to info@swedishembedded.com.
"""What the qualification's person writes by hand, for one of two scenarios over the same procedure:

* `toy()`: sven on its mock model as the base agent and a toy base brain trains on the CPU; the capability is adding
  two numbers into `answer.txt`, and the mock's scripted answers decide which attempts pass;
* `served(model)`: sven on a model brain serves as the base agent and as the evaluated candidate; the capability is
  writing a sum in a ledger format the held-out tasks name and never define (`2+3->5`), which the base does not know
  and the training tasks that define it teach.

Every file written here is counted as a hand-written configuration file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# The training task and the trajectory the person corrects: the agent waits in a command on it, and the person's
# correction tells it what to write.
BASE_TASK = "train/001-sum"

# The environment the base agent attempts tasks in: confined, with the network open so sven can serve its control
# socket to the person (a confined network refuses every Unix socket).
LIVE_ENVIRONMENT = """\
schema: splinter.environment/v1
sandbox:
  provider: confined
  resources: { cpus: 2, memory_gb: 4, timeout: 10m }
network: { mode: open }
image: { dockerfile: Dockerfile, workspace: /app }
"""


@dataclass(frozen=True)
class Task:
    """A task the person writes with `splinter tasks new`: its id, collection (None: the project's task collection),
    instruction, family and the content `answer.txt` must hold."""

    id: str
    collection: str | None
    instruction: str
    family: str
    expected: str


@dataclass(frozen=True)
class Variant:
    """A variant the scripted author writes: its instruction, the answer it expects, and whether the person corrects
    the base agent's attempt at it when the attempt fails."""

    instruction: str
    expected: str
    corrected: bool = False

    def authored(self, title: str) -> dict:
        return {"title": title, "instruction": self.instruction, "files": {}, "expected": {"answer.txt": self.expected}}


@dataclass(frozen=True)
class Training:
    """The training budget: optimiser steps, learning rate, adapter rank, how often brain checkpoints, and the step
    at which the controller is killed."""

    steps: int
    learning_rate: str
    rank: int
    checkpoint_every: int
    kill_at_step: int


@dataclass(frozen=True)
class Scenario:
    """The content of one qualification: the base model brain serves, the agent, the capability and its tasks, the
    variants, and the budgets."""

    model: str
    description: str
    base_task: Task
    correction: str
    evaluations: list[Task]
    variants: list[Variant]
    agent: tuple[str, ...]
    training: Training
    eval_turns: int
    # The variants the agent is scripted to solve; None when a served model decides.
    scripted_passes: int | None
    agent_files: dict[str, str] = field(default_factory=dict)
    # Whether the agent brings its own model (sven's mock) rather than being given the one brain serves.
    brings_model: bool = False
    @property
    def target(self) -> str:
        return f"brain:{self.model}"

    @property
    def solution(self) -> str:
        return f"printf '%s' '{self.base_task.expected}' > answer.txt\n"

    def capability(self) -> str:
        return (f"schema: splinter.capability/v1\ndescription: {self.description}\n"
                "tasks: [collections/tasks.yaml]\nobjectives: [sft]\nevaluations: [collections/held.yaml]\n"
                "acceptance: { min_pass_rate: 0.8, min_difference: 0.5 }\n"
                "retention: { collections: [collections/retention.yaml], max_drop: 0.1 }\n"
                "collections:\n  baseline: [collections/held.yaml]\n  transfer: [collections/transfer.yaml]\n")

    def authored_variants(self) -> list[dict]:
        return [variant.authored(f"variant {index}") for index, variant in enumerate(self.variants, start=1)]


def sum_instruction(a: int, b: int) -> str:
    return f"Compute the sum of {a} and {b} and write only the result, as digits, into answer.txt."


def evaluation_tasks(rows: dict[str, list[tuple[int, int]]], instruction, expected, family) -> list[Task]:
    """The held-out, transfer and retention tasks, `eval/NNN-COLLECTION`, of `rows` by collection."""
    return [Task(f"eval/{index:03d}-{collection}", f"collections/{collection}.yaml",
                 instruction[collection](a, b), family[collection], expected[collection](a, b))
            for collection, pairs in rows.items() for index, (a, b) in enumerate(pairs, start=1)]


# -- the toy scenario: sven's mock model, a toy base on the CPU ----------------------------------------------------

# How long the mock waits in its command on the base task, so the person has time to follow and correct it.
MOCK_WAIT_SECONDS = 25

MOCK_PROFILE = """\
agent: sven
args: [--model, mock]
files: [mock/responses.yaml]
environment_variables: { SVEN_MOCK_RESPONSES: /splinter/files/mock/responses.yaml }
"""


def mock_responses(answers: list[tuple[int, int, int | None]], sleep_seconds: int) -> str:
    """Sven's mock model, matched against the last user message: the base task waits, a correction writes its
    answer, and each variant `(a, b, answer)` gets its scripted answer (None: it answers nothing)."""
    rules = [("starts_with", "correction:", "echo 5 > /app/answer.txt", "Corrected."),
             ("contains", "sum of 2 and 3", f"sleep {sleep_seconds}", "Waited.")]
    rules += [("contains", f"sum of {a} and {b}", f"echo {answer} > /app/answer.txt", "Done.")
              for a, b, answer in answers if answer is not None]
    lines = ["responses:"]
    for index, (kind, pattern, command, reply) in enumerate(rules):
        lines += [f"  - match_type: {kind}", f'    pattern: "{pattern}"', "    tool_calls:",
                  f"      - id: tc-{index}", "        tool: shell", "        args:",
                  f'          shell_command: "{command}"', f'    after_tool_reply: "{reply}"']
    lines += ["  - match_type: default", '    reply: "Nothing to do."']
    return "\n".join(lines) + "\n"


def toy() -> Scenario:
    # The mock solves three variants, answers one wrongly and leaves two alone, so curation has both kinds to decide.
    answers = [(4, 4, 8), (6, 1, 7), (3, 9, 12), (5, 5, 55), (8, 1, None), (7, 2, None)]
    variants = [Variant(sum_instruction(a, b), f"{a + b}\n") for a, b, _ in answers]
    rows = {"held": [(11, 12), (20, 21), (30, 5), (7, 6), (14, 15), (40, 2)],
            "transfer": [(13, 13), (25, 4), (16, 3)], "retention": [(3, 4), (6, 5), (2, 9)]}
    evaluations = evaluation_tasks(
        rows,
        {"held": sum_instruction,
         "transfer": lambda a, b: f"Add {a} to {b}; the file answer.txt must then hold the total and nothing else.",
         "retention": lambda a, b: f"Multiply {a} by {b} and write only the product, as digits, into answer.txt."},
        {"held": lambda a, b: f"{a + b}\n", "transfer": lambda a, b: f"{a + b}\n",
         "retention": lambda a, b: f"{a * b}\n"},
        {"held": "sums", "transfer": "totals", "retention": "products"})
    return Scenario(
        model="local/toy", description="Add two numbers and write only the sum into answer.txt.",
        base_task=Task(BASE_TASK, None, sum_instruction(2, 3), "sums", "5\n"),
        correction="correction: write the answer now", evaluations=evaluations, variants=variants,
        agent=("--agent", "mock"),
        # Long enough on the CPU toy for the controller to be killed while brain trains.
        training=Training(steps=2000, learning_rate="0.02", rank=16, checkpoint_every=20, kill_at_step=60),
        eval_turns=4, scripted_passes=3,
        agent_files={"mock/responses.yaml": mock_responses(answers, MOCK_WAIT_SECONDS),
                     "profiles/mock.yaml": MOCK_PROFILE},
        brings_model=True)


# -- the served scenario: sven on a model brain serves -------------------------------------------------------------

LEDGER_DEFINITION = ("both numbers joined by a plus sign, then an arrow ->, then their sum, on one line ending with "
                     "a newline, for example 1+2->3")


def ledger(a: int, b: int) -> str:
    return f"{a}+{b}->{a + b}\n"


def ledger_instruction(a: int, b: int) -> str:
    return f"Record the sum of {a} and {b} in answer.txt in the ledger format."


def served(model: str) -> Scenario:
    # Variants that name the ledger format, which the base agent does not know: the person corrects six of its
    # attempts (the action that wrote the answer replaced by the right one, verified by a replay) and leaves three, so
    # curation has both kinds to decide. Plain sums the base solves are kept beside them, so what it knew is trained
    # on too.
    corrected = [(14, 23), (31, 8), (25, 17), (9, 36), (42, 15), (18, 27)]
    left = [(12, 9), (26, 6), (33, 14)]
    plain = [(5, 9), (13, 4), (22, 6), (17, 8)]
    variants = [Variant(ledger_instruction(a, b), ledger(a, b), corrected=True) for a, b in corrected]
    variants += [Variant(ledger_instruction(a, b), ledger(a, b)) for a, b in left]
    variants += [Variant(sum_instruction(a, b), f"{a + b}\n") for a, b in plain]
    rows = {"held": [(11, 12), (20, 21), (30, 5), (7, 6), (14, 15), (40, 2)],
            "transfer": [(13, 13), (25, 4), (16, 3)],
            "retention": [(3, 4), (6, 5), (2, 9), (12, 7), (8, 8), (21, 9)]}
    evaluations = evaluation_tasks(
        rows,
        {"held": ledger_instruction,
         "transfer": lambda a, b: f"Log the total of {a} and {b} in answer.txt as a ledger line.",
         "retention": sum_instruction},
        {"held": ledger, "transfer": ledger, "retention": lambda a, b: f"{a + b}\n"},
        {"held": "ledger", "transfer": "ledger-lines", "retention": "sums"})
    return Scenario(
        model=model, description="Record the sum of two numbers in answer.txt in the ledger format.",
        base_task=Task(BASE_TASK, None, "Run sleep 30 first, so the ledger is unlocked; then record the sum of 2 "
                                        "and 3 in answer.txt in the ledger format.", "ledger", ledger(2, 3)),
        correction=f"correction: the ledger format is {LEDGER_DEFINITION}; overwrite answer.txt with write_file so "
                   "that it holds exactly the line 2+3->5 followed by a newline",
        evaluations=evaluations, variants=variants,
        agent=("--agent", "sven", "--model", f"policy=brain:{model}"),
        training=Training(steps=40, learning_rate="0.0002", rank=16, checkpoint_every=10, kill_at_step=6),
        eval_turns=8, scripted_passes=None)


# -- what every scenario writes ------------------------------------------------------------------------------------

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


def dataset_spec(target: str, runs: list[str]) -> str:
    sources = "".join(f"  - run: {run}\n" for run in runs)
    return (f"schema: splinter.dataset-spec/v1\nname: sums-sft\ntarget: \"{target}\"\nsources:\n{sources}"
            "collections: [collections/tasks.yaml]\nannotations: annotations/messages.jsonl\n"
            "reviews: reviews/decisions.jsonl\ncuration: sums\nadmit: [original, verified-derived]\n"
            "max_seq_len: 4096\nusage_policy: redistributable\nseed: 11\n")


def collection(name: str, root: str) -> str:
    return f"schema: splinter.collection/v1\nname: {name}\nroot: {root}\n"


def write(path: Path, text: str, written: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    written.append(path)
