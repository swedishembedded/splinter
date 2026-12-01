#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

# Only two modules read or write the process environment: splinter-orchestrator's
# config module (Rust) and the execution worker's process_environment module
# (Python).
#
# A setting read deep inside a library is a hidden input: a test cannot set
# it without mutating process state that parallel tests share, and a second
# campaign in the same process cannot differ from the first. Everything
# below the configuration takes its settings as values, and the worker is
# told its settings on its command line. Samples are standalone programs and
# resolve their own inputs.
#
# Usage: scripts/gates/check-env-reads.sh [file ...]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

RUST_ALLOWED=crates/orchestrator/src/config.rs
PYTHON_ALLOWED=workers/harbor/splinter_harbor_worker/process_environment.py
# `env::var(...)` after `use std::env`, as well as the spelled-out path.
RUST_PATTERN='\benv::(var|var_os|vars|vars_os|set_var|remove_var)\b'
PYTHON_PATTERN='\bos\.(environ|getenv|getenvb|putenv|unsetenv)\b|\bfrom os import[^#]*\b(environ|getenv)\b'

if [ "$#" -gt 0 ]; then
    files=("$@")
else
    mapfile -t files < <(git ls-files --cached --others --exclude-standard 'crates/*.rs' 'workers/harbor/splinter_harbor_worker/*.py')
fi

rust=()
python=()
for f in "${files[@]}"; do
    [ -f "$f" ] || continue
    case "$f" in
    "$RUST_ALLOWED" | "$PYTHON_ALLOWED") ;;
    crates/*.rs) rust+=("$f") ;;
    workers/harbor/splinter_harbor_worker/*.py) python+=("$f") ;;
    esac
done

hits=""
if [ "${#rust[@]}" -gt 0 ]; then hits+=$(grep -nE "$RUST_PATTERN" "${rust[@]}" 2>/dev/null)$'\n'; fi
if [ "${#python[@]}" -gt 0 ]; then hits+=$(grep -nE "$PYTHON_PATTERN" "${python[@]}" 2>/dev/null)$'\n'; fi
hits=$(printf '%s' "$hits" | sed '/^$/d')
if [ -n "$hits" ]; then
    echo "check-env-reads: the environment is read outside $RUST_ALLOWED and $PYTHON_ALLOWED:"
    echo "$hits" | sed 's/^/  /'
    echo
    echo "Add the setting to Config (a flag of the command line) and pass it down as a value;"
    echo "the worker is told it with an argument of its own."
    exit 1
fi
[ "$#" -eq 0 ] && echo "check-env-reads: OK"
exit 0
