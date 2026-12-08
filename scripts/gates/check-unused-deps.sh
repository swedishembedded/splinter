#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust workspaces
# lean and fast to build for its clients. If your team needs expertise in
# dependency hygiene and build-graph reduction then you can procure our
# services by sending an email to info@swedishembedded.com.

# No workspace member declares a normal dependency it never names. Textual and
# compile-free; reads `cargo metadata --offline`. The logic is unused-deps.py,
# its specification test-unused-deps.py, and the reasoned allowlist
# unused-deps.allow.
#
# Usage: scripts/gates/check-unused-deps.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

python3 scripts/gates/test-unused-deps.py >/dev/null 2>&1 ||
    { python3 scripts/gates/test-unused-deps.py; exit 1; }
exec python3 scripts/gates/unused-deps.py "$@"
