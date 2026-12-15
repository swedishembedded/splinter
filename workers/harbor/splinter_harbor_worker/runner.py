# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements execution backends that survive a crash
# without losing a finished attempt or repeating one, for its clients. If your
# team needs expertise in resumable, idempotent batch execution then you can
# procure our services by sending an email to info@swedishembedded.com.
"""The worker's two commands: ``run`` and ``reconcile``.

``run`` refuses what it cannot honour, stages the tasks, starts the model gateway and runs the specifications as ONE
native Harbor job under ``OUT/harbor/job``. Harbor's public job API takes the cross product of tasks, agents and
attempts; the worker's attempts are an arbitrary list of (slot, attempt) pairs, so the job is created with exactly the
trials the specifications name (``_init_trial_configs``, Harbor's one hook for it, pinned by the exact Harbor version).
Each finished attempt gets its report at once; a report is a pure function of the trial directory, so ``reconcile``
rebuilds the identical one after a crash without running anything.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from harbor.job import Job
from harbor.trial.hooks import TrialEvent, TrialHookEvent

from splinter_harbor_worker import runtime
from splinter_harbor_worker.errors import UsageError, WorkerError
from splinter_harbor_worker.events import EventLog
from splinter_harbor_worker import live
from splinter_harbor_worker.evidence import build_report, finished_trial
from splinter_harbor_worker.gateway import REQUEST_LOG, GatewayServer, ModelGateway, Upstream, processes_for
from splinter_harbor_worker.host import HostTools
from splinter_harbor_worker.process_environment import cache_home
from splinter_harbor_worker.plan import (
    resolve_sandboxes,
    JOB_NAME, GatewayAddress, Guided, job_config, preflight, report_path, stage_task, stage_tools,
    staged_task_dir, trial_config, trial_name, unenforced_limits,
)
from splinter_harbor_worker.rootfs.layers import remove_tree
from splinter_harbor_worker.spec import ExecutionSpec, load_specs, read_key, with_machine_paths

_log = logging.getLogger(__name__)

SPECS_COPY = "specs.jsonl"
DEFAULT_CONCURRENCY = 4


def default_image_cache() -> Path:
    return cache_home() / "splinter-harbor-worker" / "images"


class NewestText:
    """A file a thread of its own keeps at the newest text ``put`` gave it: a text superseded before the thread reached
    it is never written, and ``put`` never waits. ``flush`` returns once the newest text is written."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._changed = threading.Condition()
        self._pending: str | None = None
        self._writing = False

    def put(self, text: str) -> None:
        with self._changed:
            self._pending = text
            if not self._writing:
                self._writing = True
                threading.Thread(target=self._drain, name="job-progress", daemon=True).start()

    def flush(self) -> None:
        with self._changed:
            self._changed.wait_for(lambda: not self._writing)

    def _drain(self) -> None:
        while True:
            with self._changed:
                text, self._pending = self._pending, None
                if text is None:
                    self._writing = False
                    self._changed.notify_all()
                    return
            try:
                self._write(text)
            except OSError as exc:  # progress only: the job's final write still reports its own failure
                _log.warning("the job's progress could not be written to %s: %s", self._path, exc)

    def _write(self, text: str) -> None:
        self._path.write_text(text)


def _planned_job(trial_configs):
    class PlannedJob(Job):
        """A Harbor job whose trials are the given ones, not the cross product of its tasks and agents.

        Harbor rewrites the job's progress file on every trial's start and end while holding the one lock all of them
        take, and waits for a thread to write it: every trial's start then queued behind every other trial's
        bookkeeping, one turn of a busy event loop each. Here the progress is serialized at once and handed to a
        writer of its own (``NewestText``), so the lock is never held across a wait; the job's final write waits for
        that writer and then writes as Harbor does."""

        def _init_trial_configs(self) -> None:
            self._trial_configs = [c.model_copy(update={"job_id": self._id}, deep=True) for c in trial_configs]

        def _progress_file(self) -> NewestText:
            if not hasattr(self, "_progress"):
                self._progress = NewestText(self._job_result_path)
            return self._progress

        def _write_job_result(self, *, exclude_trial_results: bool = False) -> None:
            self._progress_file().flush()
            super()._write_job_result(exclude_trial_results=exclude_trial_results)

        async def _write_job_result_async(self, *, exclude_trial_results: bool = False) -> None:
            exclude = {"trial_results"} if exclude_trial_results else None
            self._progress_file().put(self._job_result.model_dump_json(indent=4, exclude=exclude))

    return PlannedJob


def trial_dir(out: Path, spec: ExecutionSpec) -> Path:
    return out / "harbor" / JOB_NAME / trial_name(spec)


def write_report(out: Path, spec: ExecutionSpec, events: EventLog | None = None) -> bool:
    """Write the report of ``spec``'s trial if Harbor finished it; whether one was written. The write is atomic and
    the content depends only on the trial directory, so writing it again changes nothing."""
    trial = trial_dir(out, spec)
    if not finished_trial(trial):
        return False
    attempt = build_report(out, trial, spec.slot.as_json(), spec.attempt, staged_task_dir(out, spec),
                           sandbox=spec.sandbox.provider)
    path = report_path(out, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(json.dumps(attempt.report, indent=1, sort_keys=True) + "\n")
    partial.replace(path)
    if events is not None:
        for warning in attempt.warnings:
            events.emit("error", slot=spec.slot.as_json(), attempt=spec.attempt, detail=warning)
    return True


def _announce_finished(events: EventLog, spec: ExecutionSpec, **detail) -> None:
    events.emit("attempt_finished", slot=spec.slot.as_json(), attempt=spec.attempt,
                detail={"trial": trial_name(spec), "report": report_path_relative(spec), **detail})


def report_path_relative(spec: ExecutionSpec) -> str:
    return report_path(Path("."), spec).as_posix().removeprefix("./")


@dataclass
class Outcome:
    reported: list[ExecutionSpec]
    unreported: list[ExecutionSpec]


def sweep(out: Path, specs: list[ExecutionSpec], events: EventLog, origin: str) -> Outcome:
    """A report for every spec whose trial Harbor finished and that has none yet; one already on disk is kept. Each
    report written here is announced (``origin`` says why it was not written when the trial ended)."""
    reported, unreported = [], []
    for spec in specs:
        if report_path(out, spec).is_file():
            reported.append(spec)
        elif write_report(out, spec, events):
            reported.append(spec)
            _announce_finished(events, spec, origin=origin)
        else:
            unreported.append(spec)
    return Outcome(reported, unreported)


def _register_models(gateway: ModelGateway, specs: list[ExecutionSpec], out: Path) -> None:
    for spec in specs:
        if spec.model is None:
            continue
        token = read_key(Path(spec.model.token_file)) if spec.model.token_file else None
        upstream = Upstream(spec.model.url, spec.model.model, spec.model.protocol, token,
                            tuple(spec.model.drop_headers))
        gateway.register(trial_name(spec), upstream, trial_dir(out, spec) / "gateway" / REQUEST_LOG)


def _copy_specs(out: Path, specs_path: Path, specs: list[ExecutionSpec]) -> None:
    """Keep the specifications beside the results, each with the sandbox it runs on here, so ``reconcile`` needs
    nothing else and reports the provider that ran; a directory that already holds another run's is refused rather
    than mixed. The copy already there is this run's when it is the input itself (a caller that writes its
    specifications into the output directory) or the input's resolution (a rerun)."""
    target = out / SPECS_COPY
    text = "".join(spec.model_dump_json(by_alias=True) + "\n" for spec in specs)
    if target.is_file() and target.read_text() not in (text, specs_path.read_text()):
        raise UsageError(f"{out} already holds the results of different specifications; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def run(specs_path: Path, tasks_root: Path, out: Path, *, concurrency: int = DEFAULT_CONCURRENCY,
        files_root: Path | None = None, image_cache: Path | None = None,
        machine_mounts: dict[str, Path] | None = None, tools: HostTools = HostTools()) -> int:
    """Run the specifications; the exit code: 0 when every attempt has a report, 1 when the worker failed or an
    attempt has none, 2 for a refused specification or arguments."""
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    events = EventLog(out / "events.jsonl")
    try:
        specs = with_machine_paths(load_specs(specs_path), machine_mounts or {})
        tasks_root = tasks_root.resolve()
        files_root = (files_root or tasks_root).resolve()
        image_cache = (image_cache or default_image_cache()).resolve()
        if not tasks_root.is_dir():
            raise UsageError(f"--tasks {tasks_root} is not a directory")
        if concurrency < 1:
            raise UsageError("--concurrency must be at least 1")
        specs = resolve_sandboxes(specs, tools=tools)
        checked = preflight(specs, tasks_root, files_root, tools)
        _copy_specs(out, specs_path, specs)
        return asyncio.run(run_job(specs, tasks_root, files_root, out, concurrency, image_cache, checked, events,
                                   tools=tools))
    except WorkerError as exc:
        events.emit("error", detail=str(exc))
        print(f"splinter-harbor-worker: {exc}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:  # the worker itself failed: say so in the event log too
        events.emit("error", detail=f"{type(exc).__name__}: {exc}")
        raise


async def run_job(specs, tasks_root, files_root, out, concurrency, image_cache, checked, events,
                  guided: Guided | None = None, tools: HostTools = HostTools()) -> int:
    """Stage and run ``specs`` as the one Harbor job; ``guided`` makes every trial one a person plays."""
    (out / "staged").mkdir(exist_ok=True)
    staged = {spec.key: stage_task(out, tasks_root, spec) for spec in specs}
    stage_tools(out, checked.binaries)
    by_trial = {trial_name(spec): spec for spec in specs}
    events.emit("started", detail={"attempts": len(specs), "concurrency": concurrency,
                                   "unenforced_limits": {s.slot.label(): lim for s in specs
                                                         if (lim := unenforced_limits(s))}})
    server = None
    gateway = None
    if any(spec.model is not None for spec in specs):
        gateway = ModelGateway()
        _register_models(gateway, specs, out)
        server = GatewayServer(gateway, host=checked.gateway_host, processes=processes_for(concurrency))
        server.start()
    runtime.publish_gateway(gateway)
    address = GatewayAddress(checked.gateway_host, server.port) if server else None
    try:
        configs = [trial_config(spec, out=out, staged=staged[spec.key], files_root=files_root, image_cache=image_cache,
                                gateway=address, tools=tools, guided=guided) for spec in specs]
        job = await _planned_job(configs).create(job_config(out, list(staged.values()), concurrency))
        # A trial Harbor finished before a crash keeps its result and is not run again; its report may be missing.
        sweep(out, specs, events, "resumed")

        async def started(event: TrialHookEvent) -> None:
            spec = by_trial[event.trial_name]
            events.emit("started", slot=spec.slot.as_json(), attempt=spec.attempt, detail={"trial": event.trial_name})

        async def ended(event: TrialHookEvent) -> None:
            spec = by_trial[event.trial_name]
            live.remove_socket_dir(trial_dir(out, spec))  # the sandbox is gone, and its socket with it
            if await asyncio.to_thread(write_report, out, spec, events):
                _announce_finished(events, spec)

        async def verifying(event: TrialHookEvent) -> None:
            await asyncio.to_thread(clear_verifier_output, trial_dir(out, by_trial[event.trial_name]))

        job.add_hook(TrialEvent.START, started)
        job.add_hook(TrialEvent.VERIFICATION_START, verifying)
        job.add_hook(TrialEvent.END, ended)
        await job.run()
    finally:
        runtime.publish_gateway(None)
        if server is not None:
            server.stop()
    outcome = sweep(out, specs, events, "swept")
    events.emit("finished", detail={"reported": len(outcome.reported),
                                    "unreported": [s.slot.label() + f"#{s.attempt}" for s in outcome.unreported]})
    return 0 if not outcome.unreported else 1


def clear_verifier_output(trial: Path) -> None:
    """Empty the trial's verifier directory before its verifier runs. Every sandbox mounts it at ``/logs/verifier``,
    where the agent can write too, and Harbor reads ``reward.json`` before ``reward.txt``: a reward the agent planted
    there would otherwise stand for the verifier's. An entry that cannot be removed fails the trial (the hook's error is
    the trial's), never leaves a planted reward to be read."""
    directory = trial / "verifier"
    if directory.is_dir():
        for entry in directory.iterdir():
            remove_tree(entry)


def remove_sandboxes(trial: Path) -> None:
    """Remove what the sandboxes of a trial left in its directory (each ``sandbox-<session>``: an image copy, an
    overlay with directories it made unreadable, links into the host directories it mounted), which a killed worker
    could not; the trial's own records stay."""
    if trial.is_dir():
        for sandbox in trial.glob("sandbox-*"):
            remove_tree(sandbox)
    live.remove_socket_dir(trial)  # a killed agent's socket, outside the trial directory


def reconcile(out: Path) -> int:
    """Write the missing reports for every trial Harbor already finished in ``out``, running nothing, and say which
    attempts have no finished trial. Idempotent. Exit 0 whenever that worked: an attempt with no finished trial is
    what an interrupted run leaves, and the caller runs it again (it is listed under ``missing``); a failure to read
    ``out`` is an error with its own exit code. What the sandboxes of such a trial left in its directory is removed,
    so the caller can keep ``out`` as it is: of a trial that never finished, and of one a worker killed after the trial
    ended but before its sandbox was taken down. No worker runs in ``out`` while it is reconciled."""
    out = out.resolve()
    copy = out / SPECS_COPY
    if not copy.is_file():
        raise UsageError(f"{out} holds no {SPECS_COPY}: it is not the output of a run")
    specs = load_specs(copy, environ={}, check_environment=False)
    events = EventLog(out / "events.jsonl")
    outcome = sweep(out, specs, events, "reconciled")
    for spec in specs:
        remove_sandboxes(trial_dir(out, spec))
    missing = [{"slot": s.slot.as_json(), "attempt": s.attempt} for s in outcome.unreported]
    print(json.dumps({"reported": len(outcome.reported), "missing": missing}, sort_keys=True))
    return 0
