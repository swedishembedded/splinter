#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements claim registries in which the status of every published statement is computed from the
# evidence behind it, for its clients. If your team needs expertise in keeping a paper's claims no stronger than its
# measurements, you can procure our services by sending an email to info@swedishembedded.com.
"""The claim registry of the paper (data/claims.json): every claim's status computed from the evidence.

A claim names its question, protocol, unit of analysis, the comparisons (paper_evidence ids) or facts it rests on and
the rule that combines them. This module computes `status`, `observed`, `basis` and `eligible_for_abstract`, and the
status of every row of the achievement ledger from the claims behind it (the weakest of them decides); the committed
file must equal the computed one (the build and `make verify` fail otherwise; `make claims` rewrites it). Nobody types
a status.

Rules:
  all improvement   every comparison is improvement supported
  registered arms   the arms' registered rule: an arm of {all verified, one per task, productive actions} beats the base
                    in the Holm family and the same arm beats the shuffled-request control
  all retention     every comparison is retention supported (non-inferiority against the margin)
  eligible improvement, eligible retention
                    the same over the claim's eligible evaluations: an evaluation above the bound on uncounted attempts is
                    excluded and named in the basis, and the others decide; excluded when none is eligible
  needs measurements  inconclusive while any quantity it needs is in data/compute/missing.json
  exercised         an engineering capability: every fact it names is a positive count in the evidence
A claim resting on an excluded comparison is excluded; one with a supported regression is a regression; otherwise a
claim that is not fully supported is inconclusive. `observed` says only that every point difference has the claimed
sign: a description, never support.

usage: paper_claims.py DATA_DIR [--write]"""

from __future__ import annotations

import copy
import json
import os
import sys

import paper_compute
import paper_evidence

ENGINEERING = ("exercised", "not exercised")
SUPPORTED = ("improvement supported", "retention supported", "exercised")
ARMS_WITH_CONTENT = ("b", "c", "d")


def combine(outcomes: list[str], wanted: str) -> str:
    if "excluded" in outcomes:
        return "excluded"
    if "regression supported" in outcomes:
        return "regression supported"
    return wanted if outcomes and all(o == wanted for o in outcomes) else "inconclusive"


def status_of(claim: dict, by_id: dict, facts: dict, missing: set[str]) -> tuple[str, bool, list[str]]:
    rule = claim["rule"]
    members = [by_id[c] for c in claim.get("comparisons", [])]
    basis = [f"{c['id']}: {c['outcome']}" for c in members]
    if rule == "exercised":
        values = {k: facts[k] for k in claim["facts"]}
        ok = all(isinstance(v, int) and v > 0 for v in values.values())
        return ("exercised" if ok else "not exercised"), ok, [f"{k} = {v}" for k, v in values.items()]
    if rule == "needs measurements":
        absent = sorted(set(claim["needs"]) & missing)
        return ("inconclusive" if absent else "improvement supported"), False, [f"not measured: {q}" for q in absent]
    if rule in ("eligible improvement", "eligible retention"):
        eligible = [c for c in members if not c["excluded"]]
        wanted = "improvement supported" if rule == "eligible improvement" else "retention supported"
        observed = all(c["diff"] > (0 if rule == "eligible improvement" else -paper_evidence.MARGIN) for c in eligible)
        return (combine([c["outcome"] for c in eligible], wanted) if eligible else "excluded"), observed, basis
    if rule == "all retention":
        observed = all(c["diff"] >= -paper_evidence.MARGIN for c in members)
        return combine([c["outcome"] for c in members], "retention supported"), observed, basis
    observed = all(c["diff"] > 0 for c in members)
    if rule == "all improvement":
        return combine([c["outcome"] for c in members], "improvement supported"), observed, basis
    if rule == "registered arms":
        holds = any(by_id[f"arms/{a}/exam"]["outcome"] == by_id[f"arms/{a}/exam-vs-control"]["outcome"]
                    == "improvement supported" for a in ARMS_WITH_CONTENT)
        outcomes = [c["outcome"] for c in members]
        status = "excluded" if "excluded" in outcomes else "improvement supported" if holds else "inconclusive"
        return status, observed, basis
    raise ValueError(f"{claim['id']}: unknown rule {rule!r}")


def eligibility(claim: dict, status: str) -> str:
    if not claim.get("abstract"):
        return "no"
    if status in SUPPORTED or status == "regression supported":
        return "as confirmed"
    return "descriptive only" if status == "excluded" else "as not established"


def evaluate(registry: dict, ev: dict) -> dict:
    """The registry with every computed field recomputed from the evidence."""
    out = copy.deepcopy(registry)
    acc = paper_compute.accounting(ev["data"], ev)
    facts = paper_evidence.facts(ev, acc)
    by_id = {c["id"]: c for c in ev["comparisons"]}
    missing = {m["quantity"] for m in acc["missing"]}
    claims = {}
    for claim in out["claims"]:
        status, observed, basis = status_of(claim, by_id, facts, missing)
        claim.update(status=status, observed=observed, basis=basis, eligible_for_abstract=eligibility(claim, status))
        claims[claim["id"]] = claim
    for r in out.get("ledger", []):
        behind = [claims[c] for c in r["claims"]]
        r["status"] = (r["when_supported"] if all(c["status"] in SUPPORTED for c in behind) else
                       r["when_observed"] if all(c["observed"] for c in behind) and r.get("when_observed") else
                       "not established")
    return out


def main(data: str, write: bool = False) -> int:
    path = os.path.join(data, "claims.json")
    with open(path) as f:
        registry = json.load(f)
    computed = evaluate(registry, paper_evidence.load(data))
    if write:
        with open(path, "w") as f:
            json.dump(computed, f, indent=1, ensure_ascii=False)
            f.write("\n")
    elif computed != registry:
        stale = [c["id"] for c, d in zip(registry["claims"], computed["claims"]) if c != d]
        print(f"data/claims.json is not what the evidence gives (claims {stale}); run `make claims`", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--write" in sys.argv[2:]))
