#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements evaluation statistics that keep the unit of analysis of every test explicit, for its
# clients. If your team needs expertise in deciding what a paired model comparison supports, you can procure our
# services by sending an email to info@swedishembedded.com.
"""The statistics of the paper: exact sign tests, Holm, intervals of proportions, the bounds a task-level sign test can
take when the evidence holds only tests over paired attempt slots, what a paired comparison of a given size can detect,
and the five outcomes a comparison can have.

Observation hierarchy: lineage > training seed and generation > task family > task > attempt. Attempts of one task are not
independent observations, so a test over attempt slots is not the registered task-level test and its p-value is not used
for an outcome; task_sign_bounds gives what the task-level test can be, from the slot counts alone."""

from __future__ import annotations

import functools
import math
from statistics import NormalDist

OUTCOMES = ("improvement supported", "retention supported", "regression supported", "inconclusive", "excluded")
ALPHA = 0.05
Z = 1.959963984540054


def sign_p(wins: int, losses: int) -> float:
    """The exact one-sided sign test: P(Binomial(wins + losses, 1/2) >= wins); 1 with no discordant unit."""
    n = wins + losses
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def holm(ps: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm's step-down rejections of a family of p-values at level alpha, in the order given."""
    reject = [False] * len(ps)
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        if ps[i] > alpha / (len(ps) - rank):
            break
        reject[i] = True
    return reject


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval of a binomial proportion k/n. It treats the n attempts as independent."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (0.0 if k == 0 else max(0.0, c - h), min(1.0, c + h))


def newcombe(k1: int, n1: int, k0: int, n0: int) -> tuple[float, float]:
    """Newcombe's 95% interval of the difference k1/n1 - k0/n0 from the two Wilson intervals. It uses neither the pairing
    nor the tasks the attempts belong to: descriptive, not the interval of a task-level comparison."""
    p1, p0 = k1 / n1, k0 / n0
    (l1, u1), (l0, u0) = wilson(k1, n1), wilson(k0, n0)
    d = p1 - p0
    return (d - math.hypot(p1 - l1, u0 - p0), d + math.hypot(u1 - p1, p0 - l0))


def paired_detectable(discordant_share: float, pairs: int, alpha: float = ALPHA, power: float = 0.8) -> float:
    """The smallest true difference of two pass rates that a one-sided paired comparison over `pairs` pairs detects at
    level alpha with the given power, when `discordant_share` of the pairs differ: (z_alpha + z_power) standard errors
    of the paired difference, sqrt(discordant_share / pairs), by the normal approximation of McNemar's test. The pairs
    are taken as independent. Attempts of one task are not, so for attempt slots the true figure is larger."""
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    return z * math.sqrt(discordant_share / pairs)


def pairs_needed(discordant_share: float, difference: float, alpha: float = ALPHA, power: float = 0.8) -> int:
    """The fewest pairs at which paired_detectable is no larger than `difference`, at the same discordant share."""
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    n = math.ceil(discordant_share * (z / difference) ** 2)
    while n > 1 and paired_detectable(discordant_share, n - 1, alpha, power) <= difference:
        n -= 1
    while paired_detectable(discordant_share, n, alpha, power) > difference:
        n += 1
    return n


def task_sign_bounds(tasks: int, attempts: int, wins: int, losses: int) -> dict:
    """The smallest and largest p the one-sided task-level sign test can take, given only that `wins` paired attempt
    slots were won and `losses` lost over `tasks` tasks of `attempts` slots each.

    A task's difference in passes is its slot wins minus its slot losses, so the task-level counts depend on how the
    discordant slots fall over the tasks, which counts do not say. A task that wins has d = w - l >= 1 with l = m
    balanced pairs (d + 2m <= attempts), a tied task has m of each (2m <= attempts). With M balanced pairs in all, the
    winning tasks carry wins - M and the losing tasks losses - M; (W, L) is possible when some M fits."""
    if wins + losses > tasks * attempts:
        raise ValueError(f"{wins} + {losses} discordant slots exceed {tasks} tasks of {attempts} slots")

    @functools.lru_cache(maxsize=None)
    def room(n: int, total: int) -> int:
        """The most balanced pairs n tasks can hold beside net differences >= 1 summing to total; -1 if impossible."""
        if n == 0:
            return 0 if total == 0 else -1
        if not n <= total <= n * attempts:
            return -1
        best = -1
        for d in range(1, min(attempts, total - (n - 1)) + 1):
            rest = room(n - 1, total - d)
            if rest >= 0:
                best = max(best, rest + (attempts - d) // 2)
        return best

    def possible(w_tasks: int, l_tasks: int) -> bool:
        ties = tasks - w_tasks - l_tasks
        for m in range(min(wins, losses) + 1):
            won, lost = room(w_tasks, wins - m), room(l_tasks, losses - m)
            if won >= 0 and lost >= 0 and m <= won + lost + ties * (attempts // 2):
                return True
        return False

    ps, w_range, l_range = [], [], []
    for w_tasks in range(min(tasks, wins) + 1):
        for l_tasks in range(min(tasks - w_tasks, losses) + 1):
            if possible(w_tasks, l_tasks):
                ps.append(sign_p(w_tasks, l_tasks))
                w_range.append(w_tasks)
                l_range.append(l_tasks)
    return {"p_low": min(ps), "p_high": max(ps), "task_wins": (min(w_range), max(w_range)),
            "task_losses": (min(l_range), max(l_range))}


def improvement_outcome(*, p_low: float, p_high: float, reverse_p_high: float, alpha: float, excluded: bool) -> str:
    """The outcome of a one-sided superiority comparison whose task-level p lies in [p_low, p_high] (equal when the
    task-level test is in the evidence); reverse_p_high bounds the test of the opposite direction. An excluded
    evaluation supports nothing, whatever it measured."""
    if excluded:
        return "excluded"
    if p_high <= alpha:
        return "improvement supported"
    if reverse_p_high <= alpha:
        return "regression supported"
    return "inconclusive"


def interval_outcome(interval: tuple[float, float] | None, excluded: bool) -> str:
    """The outcome of a superiority comparison decided by its registered interval of the difference."""
    if excluded:
        return "excluded"
    if interval is None:
        return "inconclusive"
    if interval[0] > 0:
        return "improvement supported"
    return "regression supported" if interval[1] < 0 else "inconclusive"


def retention_outcome(*, interval: tuple[float, float] | None, margin: float, excluded: bool) -> str:
    """Retention as non-inferiority: supported when the task-level interval of the pass-rate difference lies above
    -margin; a regression when it lies below zero; inconclusive otherwise, and whenever no task-level interval exists.
    The absence of a significant loss is not retention."""
    if excluded:
        return "excluded"
    if interval is None:
        return "inconclusive"
    if interval[1] < 0:
        return "regression supported"
    return "retention supported" if interval[0] > -margin else "inconclusive"
