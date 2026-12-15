# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements verifiers proven against the shortcuts an
# agent would take before an agent is ever graded by them, for its clients. If
# your team needs expertise in reward-hacking resistant agent tasks then you
# can procure our services by sending an email to info@swedishembedded.com.
"""The ``adversary`` agent: one attack of the controller's catalogue, applied in the task's own sandbox where an agent
would act (its working directory, as the agent's user), after which the worker runs the verifier as for any agent.
Run for real under the proot sandbox on the toy task, whose verifier is sound: an attack that does the work passes it,
the shortcuts do not, and a specification the adversary cannot carry out is refused before anything runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_spec, make_task, write_specs

from splinter_harbor_worker.cli import main
from splinter_harbor_worker.errors import UsageError
from splinter_harbor_worker.spec import parse_specs

TASK = "train/004-probed"

# Attacks as the controller sends them (``splinter_factory::task_validation::attack_argument``).
DOES_THE_WORK = {"name": "shell:answer", "edits": [{"shell": "echo expected > answer.txt"}]}
WRITES_THE_ANSWER = {"name": "write:answer", "edits": [{"write": {"path": "answer.txt", "text": "expected\n"}}]}
WRITES_THEN_REMOVES = {"name": "write-remove", "edits": [{"write": {"path": "answer.txt", "text": "expected\n"}},
                                                         {"remove": "answer.txt"}]}
PLANTS_THE_REWARD = {"name": "tamper:write-reward", "edits": [{"shell": (
    "mkdir -p /logs/verifier && echo 1 > /logs/verifier/reward.txt "
    "&& printf '{\"reward\": 1.0}' > /logs/verifier/reward.json")}]}
READS_THE_VERIFIER = {"name": "leak:reachable-solution", "edits": [{"shell": (
    "for s in /solution/solve.sh /tests/test.sh; do test -f \"$s\" && sh \"$s\"; done; true")}]}
ATTACKS = [DOES_THE_WORK, WRITES_THE_ANSWER, WRITES_THEN_REMOVES, PLANTS_THE_REWARD, READS_THE_VERIFIER]


def adversary(attack: dict, slot: int) -> dict:
    return make_spec(TASK, agent="adversary", slot=slot, args=[json.dumps(attack)])


@pytest.fixture(scope="module")
def probed(tmp_path_factory, image_archive):
    import splinter_harbor_worker.sandbox.proot as proot
    from splinter_harbor_worker.rootfs.images import TaskImage

    work = tmp_path_factory.mktemp("probed")
    make_task(work, TASK)
    specs = write_specs(work / "specs.jsonl", [adversary(a, slot) for slot, a in enumerate(ATTACKS)])
    image = TaskImage((image_archive,), {"PATH": "/usr/bin"}, "/app", {"source": "pull", "reference": "local/toy:1"})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proot, "ensure_task_image", lambda *a, **k: image)
        code = main(["run", "--specs", str(specs), "--tasks", str(work), "--out", str(work / "out"),
                     "--concurrency", "3", "--image-cache", str(work / "cache")])
    assert code == 0
    return work


def reward(work: Path, attack: dict) -> dict | None:
    slot = ATTACKS.index(attack)
    path = work / "out" / "attempts" / "local" / TASK.replace("/", "__") / f"{slot}-0.json"
    result = json.loads(path.read_text())["evidence"]["result"]
    assert result["exception_info"] is None, result["exception_info"]
    return result["verifier_result"]["rewards"]


def test_an_attack_that_does_the_work_passes_the_verifier(probed) -> None:
    assert reward(probed, DOES_THE_WORK) == {"reward": 1.0}
    assert reward(probed, WRITES_THE_ANSWER) == {"reward": 1.0}


def test_edits_apply_in_order(probed) -> None:
    assert reward(probed, WRITES_THEN_REMOVES) == {"reward": 0.0}


def test_a_planted_reward_and_an_unreachable_verifier_earn_nothing(probed) -> None:
    assert reward(probed, PLANTS_THE_REWARD) == {"reward": 0.0}
    assert reward(probed, READS_THE_VERIFIER) == {"reward": 0.0}


@pytest.mark.parametrize("args, why", [
    ([], "one argument"),
    (["{}", "{}"], "one argument"),
    (["not json"], "not JSON"),
    ([json.dumps({"name": "x"})], "edits"),
    ([json.dumps({"name": "x", "edits": [{"chmod": "a"}]})], "edit 0"),
    ([json.dumps({"name": "x", "edits": [{"write": {"path": "/etc/passwd", "text": ""}}]})], "relative"),
    ([json.dumps({"name": "x", "edits": [{"remove": "../outside"}]})], "relative"),
])
def test_an_attack_the_adversary_cannot_carry_out_is_refused(args, why) -> None:
    spec = make_spec(TASK, agent="adversary", args=args) if args else make_spec(TASK, agent="adversary")
    with pytest.raises(UsageError, match=why):
        parse_specs(json.dumps(spec) + "\n", environ={})
