#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

# Every sven and brain revision Cargo.lock pins is an ancestor of that
# repository's local origin/main, so the lock is one a fresh clone resolves.
# Only local refs are read; nothing is fetched. This is a release-level gate
# (`make check`), not a per-commit hook: work that pins a local commit is not
# blocked before the owner pushes the dependency. The logic and its
# specification are lock-pushed.py and test-lock-pushed.py.
#
# Usage: scripts/gates/check-lock-pushed.sh [SVEN_DIR [BRAIN_DIR]]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

[ -f Cargo.lock ] || { echo "check-lock-pushed: no Cargo.lock"; exit 1; }
python3 scripts/gates/test-lock-pushed.py >/dev/null 2>&1 ||
    { python3 scripts/gates/test-lock-pushed.py; exit 1; }
exec python3 scripts/gates/lock-pushed.py Cargo.lock "${1:-../sven}" "${2:-../brain}"
