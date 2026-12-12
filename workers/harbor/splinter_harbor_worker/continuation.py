# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements the loop from a failed agent attempt to a verified corrected one, for its clients. If
# your team needs expertise in turning agent failures into training data then you can procure our services by sending an
# email to info@swedishembedded.com.
"""What a continued conversation was handed, told apart from what it did.

An agent that continues a conversation (a fork correction) writes the whole of it back as its own trajectory: the steps
it was handed, then the turn that was added and what it did after. The steps it was handed are another trial's: the model
answered them there, and this trial's request log holds no request they answer. ``mark_copied_context`` marks them as ATIF
does a step copied from another trajectory (``is_copied_context``), so whatever reads the trajectory takes them as
context and never as this trial's actions.
"""

from __future__ import annotations

COPIED = "is_copied_context"


def _said(step: dict) -> tuple:
    """What a step said and called: the same in the conversation handed over and in the one written back, whatever the
    calls returned when they ran again."""
    calls = [(call.get("function_name"), call.get("arguments")) for call in step.get("tool_calls") or []]
    return step.get("source"), step.get("message"), calls


def mark_copied_context(trajectory: dict, handed: dict) -> int:
    """Mark the agent steps of ``trajectory`` that ``handed`` (the conversation it continues) already held; returns how many.

    Raises ``ValueError`` when the trajectory does not begin with the steps it was handed: then it is not that
    conversation continued, and no step of it can be told apart."""
    earlier = handed.get("steps") or []
    steps = trajectory.get("steps") or []
    if len(steps) < len(earlier):
        raise ValueError(f"the trajectory holds {len(steps)} steps and was handed {len(earlier)}")
    marked = 0
    for step, was in zip(steps, earlier):
        if step.get("step_id") != was.get("step_id") or _said(step) != _said(was):
            raise ValueError(f"step {step.get('step_id')} is not the step the conversation was handed")
        if step.get("source") == "agent":
            step[COPIED] = True
            marked += 1
    return marked
