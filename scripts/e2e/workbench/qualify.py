#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements end-to-end qualification of learning systems on
# their real components, for its clients. If your team needs expertise in proving
# a training workflow from an empty project to a served model, you can procure our
# services by sending an email to info@swedishembedded.com.
"""The interactive learning workbench's end-to-end procedure, on real components and no GPU: an empty project to a
published release, through the `splinter` command line (the workbench's actions are the same SDK calls) and the
workbench itself on a pseudo-terminal where a person would look. The components: the execution worker with its
`confined` sandbox, sven on its mock model as the base agent, and brain serving and training a toy base on the CPU.

Every mandatory check is asserted as the procedure goes; the first that fails stops it, and the report says which
step and why. The product measurements are taken as it runs. Everything is written under OUT, never into the
repository: the project, the state, brain's store, the logs, and `report.json` with `report.md`.

Run: python3 -I scripts/e2e/workbench/qualify.py --out DIR --splinter BIN --brain BIN --qwen3 BIN --sven BIN
     --worker BIN --confine BIN   (make test/e2e/workbench)
Exit 0 when every mandatory check passed, 1 when one failed, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from procedure import Procedure  # noqa: E402
from stack import Binaries, Failed  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new or empty directory for everything it writes")
    for name in ("splinter", "brain", "qwen3", "sven", "worker", "confine"):
        parser.add_argument(f"--{name}", type=Path, required=True, help=f"the {name} executable")
    parser.add_argument("--seed", type=int, help="the toy base's seed (drawn and printed when not given)")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty: give a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    binaries = Binaries(**{name: getattr(args, name).resolve() for name in
                           ("splinter", "brain", "qwen3", "sven", "worker", "confine")})
    procedure = Procedure(out, binaries, args.seed)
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
