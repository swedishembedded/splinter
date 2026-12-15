#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements end-to-end qualification of learning systems on
# their real components, for its clients. If your team needs expertise in proving
# a training workflow from an empty project to a served model, you can procure our
# services by sending an email to info@swedishembedded.com.
"""The interactive learning workbench's end-to-end procedure, on real components: an empty project to a published
release, through the `splinter` command line (the workbench's actions are the same SDK calls) and the workbench itself
on a pseudo-terminal where a person would look. The components: the execution worker with its `confined` sandbox,
sven as the agent, and brain serving and training the base. Two scenarios run the same procedure:

* without --model: sven on its mock model as the base agent, and a toy base brain trains on the CPU (no GPU);
* with --model: sven on that model of the store, served by brain on --device, as the base agent and as the evaluated
  candidate, so the capability's gate can promote a verified improvement; the card hours are measured.

Every mandatory check is asserted as the procedure goes; the first that fails stops it, and the report says which
step and why. The product measurements are taken as it runs. Everything is written under OUT, never into the
repository: the project, the state, brain's store (the served model's files linked into it, the store never written),
the logs, and `report.json` with `report.md`.

Run: python3 -I scripts/e2e/workbench/qualify.py --out DIR --splinter BIN --brain BIN --sven BIN --worker BIN
     --confine BIN (--qwen3 BIN | --model Qwen/Qwen3-4B --device gpu0 --backend cuda)   (make test/e2e/workbench,
     make test/e2e/workbench/served)
Exit 0 when every mandatory check passed, 1 when one failed, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import project  # noqa: E402
from procedure import Procedure  # noqa: E402
from stack import Binaries, Failed, Hardware  # noqa: E402

# Where `brain pull` keeps models: the store --model names one of.
DEFAULT_STORE = Path.home() / ".local/share/brain/models"
BINARIES = ("splinter", "brain", "sven", "worker", "confine")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new or empty directory for everything it writes")
    for name in BINARIES:
        parser.add_argument(f"--{name}", type=Path, required=True, help=f"the {name} executable")
    parser.add_argument("--qwen3", type=Path, help="brain's qwen3 sample, which writes the toy base (without --model)")
    parser.add_argument("--seed", type=int, help="the toy base's seed (drawn and printed when not given)")
    parser.add_argument("--model", help="a model of the store (`Qwen/Qwen3-4B`): sven on it served by brain is the "
                        "base agent and the candidate, in place of the mock and the toy")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_STORE,
                        help=f"the model store --model is read from, never written (default: {DEFAULT_STORE})")
    parser.add_argument("--device", default="cpu", help="where brain computes, in brain's grammar (default: cpu)")
    parser.add_argument("--backend", default="cpu", help="how brain drives it: cpu, cuda, vulkan, wgpu (default: cpu)")
    parser.add_argument("--max-batch", type=int, default=4,
                        help="the sequences brain decodes at once, and the attempts asked of it at once (default: 4)")
    args = parser.parse_args()
    if args.model is None and args.qwen3 is None:
        parser.error("give --qwen3 for the toy base, or --model for a model of the store")
    if args.max_batch < 1:
        parser.error("--max-batch must be at least 1")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty: give a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    binaries = Binaries(**{name: getattr(args, name).resolve() for name in BINARIES},
                        qwen3=None if args.model else args.qwen3.resolve())
    scenario = project.served(args.model) if args.model else project.toy()
    store = args.models_dir.resolve() if args.model else None
    hardware = Hardware(device=args.device, backend=args.backend, max_batch=args.max_batch)
    procedure = Procedure(out, binaries, scenario, hardware, store, args.seed)
    try:
        binaries.check()
        procedure.run()
    except Failed as failure:
        procedure.failed(str(failure))
    except Exception as error:  # noqa: BLE001 - an answer the procedure did not expect stops it, said in the report
        procedure.failed(f"{type(error).__name__}: {error}")
        raise
    finally:
        procedure.finish()
    print(f"report: {out / 'report.md'}")
    return 0 if procedure.passed() else 1


if __name__ == "__main__":
    sys.exit(main())
