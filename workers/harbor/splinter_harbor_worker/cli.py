# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for running coding agents over many
# tasks in reproducible sandboxes for its clients. If your team needs expertise
# in agent execution infrastructure then you can procure our services by
# sending an email to info@swedishembedded.com.
"""``splinter-harbor-worker run|reconcile|play|import``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from splinter_harbor_worker.errors import WorkerError
from splinter_harbor_worker.host import CONFINE_PROGRAM, HostTools
from splinter_harbor_worker.plan import AGENT_BINARIES
from splinter_harbor_worker.importer import import_jobs
from splinter_harbor_worker.play import play
from splinter_harbor_worker.runner import DEFAULT_CONCURRENCY, reconcile, run


def _version() -> str:
    from importlib.metadata import version

    return f"splinter-harbor-worker {version('splinter-harbor-worker')} (harbor {version('harbor')})"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="splinter-harbor-worker", description=__doc__)
    # The controller names its rollouts' implementation by this line: the worker's and Harbor's versions.
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser(
        "run", help="run ExecutionSpecs as one Harbor job and write an AttemptReport for each finished attempt")
    run_parser.add_argument("--specs", type=Path, required=True, help="ExecutionSpecs, one JSON object per line")
    run_parser.add_argument("--tasks", type=Path, required=True, metavar="TASK_ROOT",
                            help="the directory every spec's task_dir is relative to")
    run_parser.add_argument("--out", type=Path, required=True, metavar="OUT_DIR",
                            help="results: harbor/ (harbor view OUT_DIR/harbor), attempts/, events.jsonl")
    run_parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="trials at once")
    run_parser.add_argument("--mount", action="append", default=[], type=_machine_mount, metavar="NAME=DIR",
                            help="where this machine keeps the toolchain a spec's machine mount names (repeatable)")
    run_parser.add_argument("--files", type=Path, metavar="FILES_ROOT",
                            help="where agent files, system prompts and mount sources are found (default TASK_ROOT)")
    run_parser.add_argument("--image-cache", type=Path, metavar="DIR",
                            help="the userns and proot providers' image cache (default ~/.cache/splinter-harbor-worker)")

    _add_host_arguments(run_parser)

    play_parser = commands.add_parser(
        "play", help="run one ExecutionSpec with a person driving the agent on this terminal, then grade it")
    play_parser.add_argument("--spec", type=Path, required=True, metavar="SPEC.json",
                             help="one ExecutionSpec (a single JSON object); the agent must be sven or claude-code (codex cannot be played)")
    play_parser.add_argument("--tasks", type=Path, required=True, metavar="TASK_ROOT",
                             help="the directory the spec's task_dir is relative to")
    play_parser.add_argument("--out", type=Path, required=True, metavar="OUT_DIR",
                             help="a new directory: harbor/, attempts/, events.jsonl as for run")
    play_parser.add_argument("--files", type=Path, metavar="FILES_ROOT",
                             help="where agent files, system prompts and mount sources are found (default TASK_ROOT)")
    play_parser.add_argument("--image-cache", type=Path, metavar="DIR",
                             help="the userns and proot providers' image cache (default ~/.cache/splinter-harbor-worker)")
    play_parser.add_argument("--mount", action="append", default=[], type=_machine_mount, metavar="NAME=DIR",
                             help="where this machine keeps the toolchain the spec's machine mount names (repeatable)")
    play_parser.add_argument("--continue", dest="continue_from", type=Path, metavar="TRIAL_DIR",
                             help="go on with the conversation of this earlier played sven trial "
                                  "(OUT_DIR/harbor/job/<trial>) as a new attempt; the earlier trial is not modified")

    _add_host_arguments(play_parser)

    reconcile_parser = commands.add_parser(
        "reconcile", help="after a crash, write the reports of the trials Harbor finished; runs nothing")
    reconcile_parser.add_argument("--out", type=Path, required=True, metavar="OUT_DIR")

    import_parser = commands.add_parser(
        "import", help="report the trials of Harbor jobs run elsewhere as attempts of the tasks given; runs nothing")
    import_parser.add_argument("--pass", dest="pass_", required=True, metavar="PASS",
                               help="the pass whose slots the trials fill")
    import_parser.add_argument("--tasks", type=Path, required=True, metavar="TASK_ROOT",
                               help="the directory the task ids are relative to")
    import_parser.add_argument("--task-list", type=Path, required=True, metavar="TASKS.jsonl",
                               help="the tasks a trial may be of, one JSON object with an id per line")
    import_parser.add_argument("--job", type=Path, action="append", required=True, metavar="JOB_DIR",
                               help="a Harbor job directory; repeat for more, in order")
    import_parser.add_argument("--out", type=Path, required=True, metavar="OUT_DIR",
                               help="a new directory: harbor/<job>/<trial>, attempts/, refused.jsonl")
    return parser


def _add_host_arguments(parser: argparse.ArgumentParser) -> None:
    """The machine's facts a command needs: where the agents' executables and the launcher are, and the gateway host.
    Each is what ``PATH`` or the defaults give when not named."""
    for program in AGENT_BINARIES.values():
        parser.add_argument(f"--{program}-bin", type=Path, metavar="FILE",
                            help=f"the {program} executable (default: the first on PATH)")
    parser.add_argument("--confine-bin", type=Path, metavar="FILE",
                        help=f"the {CONFINE_PROGRAM} launcher (default: the first on PATH)")
    parser.add_argument("--gateway-host", metavar="HOST",
                        help="the address the model gateway listens on and the sandboxes reach it at (default "
                             "127.0.0.1; a gateway-only network on docker needs one named)")


def _host_tools(arguments: argparse.Namespace) -> HostTools:
    return HostTools(sven=arguments.sven_bin, claude=arguments.claude_bin, codex=arguments.codex_bin,
                     confine=arguments.confine_bin, gateway_host=arguments.gateway_host)


def _machine_mount(value: str) -> tuple[str, Path]:
    name, equals, path = value.partition("=")
    if not (name and equals and path):
        raise argparse.ArgumentTypeError(f"{value!r} is not NAME=DIR")
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "run":
            return run(arguments.specs, arguments.tasks, arguments.out, concurrency=arguments.concurrency,
                       files_root=arguments.files, image_cache=arguments.image_cache,
                       machine_mounts=dict(arguments.mount), tools=_host_tools(arguments))
        if arguments.command == "play":
            return play(arguments.spec, arguments.tasks, arguments.out, files_root=arguments.files,
                        image_cache=arguments.image_cache, continue_from=arguments.continue_from,
                        machine_mounts=dict(arguments.mount), tools=_host_tools(arguments))
        if arguments.command == "import":
            return import_jobs(arguments.pass_, arguments.tasks, arguments.task_list, arguments.job, arguments.out)
        return reconcile(arguments.out)
    except WorkerError as exc:
        print(f"splinter-harbor-worker: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
