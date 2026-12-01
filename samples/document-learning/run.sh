#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements learning pipelines that take a model from a
# folder of documents to a measured, released candidate, for its clients. If
# your team needs expertise in teaching models what your documents say and
# proving that they learned it, you can procure our services by sending an
# email to info@swedishembedded.com.

# The document-learning sample: the one command, on the sample's corpus.
#
#   run.sh smoke [--splinter BIN] [--out DIR]
#       Scripted services, no model, no device, no network: the corpus is
#       prepared, tasks are proposed and answered, and every dataset and
#       export is made (train=false). It proves the path works, and claims
#       nothing about learning.
#
#   run.sh learn --student MODEL --teacher MODEL --judge MODEL
#                [--splinter BIN] [--out DIR] [--seed N] [-- GLOBAL FLAGS...]
#       Real services: the connections of the machine's configuration reach
#       the three models, and a brain server with training takes the student
#       (`--brain-endpoint URL`, a global flag of splinter, among the flags after `--`, or `brain` on PATH).
#       The run trains a candidate, measures it against the student on
#       held-out tasks of the trained documents, on documents it never saw and
#       on retention tasks, and prints what the run's own evaluations say.
#
# --seed N states the run's seed; without it the seed is drawn and printed by
# splinter. A model is CONNECTION:NAME, as `--model` takes it.
#
# Exit status: 0 the run completed (learn: and its numbers are printed);
# 1 the run failed; 2 a usage error; 3 a prerequisite is missing, in which
# case nothing was run and nothing is claimed.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
corpus=$here/corpus

missing() {
    echo "run.sh: prerequisite missing, nothing was run and nothing is claimed: $*" >&2
    exit 3
}

usage() {
    sed -n '/^# The document-learning sample/,/^set -uo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//' >&2
    exit 2
}

[ "$#" -ge 1 ] || usage
mode=$1
shift
splinter=${SPLINTER_BIN:-splinter}
out=
seed=
student=
teacher=
judge=
while [ "$#" -gt 0 ]; do
    case $1 in
    --splinter) splinter=${2:?--splinter needs a path}; shift 2 ;;
    --out) out=${2:?--out needs a directory}; shift 2 ;;
    --seed) seed=${2:?--seed needs a number}; shift 2 ;;
    --student) student=${2-}; shift 2 ;;
    --teacher) teacher=${2-}; shift 2 ;;
    --judge) judge=${2-}; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
    esac
done
seed_args=()
[ -z "$seed" ] || seed_args=(--param "seed=$seed")

splinter=$(command -v "$splinter") || missing "no splinter binary (give --splinter PATH)"
splinter=$(realpath "$splinter")
command -v python3 >/dev/null || missing "python3 is not installed"
[ -d "$corpus" ] || missing "the corpus $corpus is not there"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/document-learning.XXXXXX")
service=
cleanup() {
    [ -z "$service" ] || kill "$service" 2>/dev/null
    rm -rf "$scratch"
}
trap cleanup EXIT
[ -n "$out" ] || out=$scratch/run
out=$(realpath -m "$out")

# What a finished run says, from the run's own files: the datasets made, and
# for a trained run each evaluation's arms and decision and the release.
summary() {
    python3 -I - "$out" "$1" <<'PY'
import json
import sys
from pathlib import Path

run, trained = Path(sys.argv[1]), sys.argv[2] == "true"
report = {"datasets": {}}
for name in ("sft", "cpt", "preference", "policy"):
    train = run / f"datasets.{name}" / "train.jsonl"
    if train.is_file():
        report["datasets"][name] = sum(1 for line in train.open(encoding="utf-8") if line.strip())
report["exports"] = sorted(p.parent.name.removeprefix("datasets.") for p in run.glob("datasets.*_export/export.json"))
if trained:
    for purpose in ("target", "transfer", "retention"):
        result = run / f"assessment.{purpose}" / "result.json"
        if result.is_file():
            data = json.loads(result.read_text(encoding="utf-8"))
            report[purpose] = {
                "baseline": data["baseline"]["pass_rate"],
                "candidate": data["candidate"]["pass_rate"],
                "decision": data["decision"],
                "statistics": data["statistics"],
            }
    release = run / "release" / "release.json"
    if release.is_file():
        report["promoted"] = json.loads(release.read_text(encoding="utf-8")).get("promoted")
print(json.dumps(report, indent=2))
PY
}

case $mode in
smoke)
    port_file=$scratch/port
    python3 -I "$here/scripted_services.py" --facts "$here/facts.json" --port-file "$port_file" &
    service=$!
    for _ in $(seq 100); do
        [ -s "$port_file" ] && break
        sleep 0.1
    done
    [ -s "$port_file" ] || { echo "run.sh: the scripted services did not start" >&2; exit 1; }
    mkdir -p "$scratch/home/.config/splinter"
    cat >"$scratch/home/.config/splinter/config.yaml" <<EOF
schema: splinter.config/v1
connections:
  hosted: { protocol: openai, url: "http://127.0.0.1:$(cat "$port_file")/v1" }
EOF
    env -i HOME="$scratch/home" PATH="$PATH" "$splinter" run std:learning.documents@1 \
        --input "documents=$corpus" \
        --model student=hosted:scripted/student --model teacher=hosted:scripted/teacher \
        --model judge=hosted:scripted/judge \
        --param train=false --param practice=true "${seed_args[@]}" --out "$out" || exit 1
    summary false
    ;;
learn)
    [ -n "$student" ] && [ -n "$teacher" ] && [ -n "$judge" ] ||
        missing "name the three models: --student, --teacher and --judge (each CONNECTION:NAME)"
    case " $* " in
    *" --brain-endpoint "*) ;;
    *) command -v brain >/dev/null || missing "no brain server to train on: give --brain-endpoint URL after --, or put brain on PATH" ;;
    esac
    models=(--model "student=$student" --model "teacher=$teacher" --model "judge=$judge")
    checked=$("$splinter" "$@" validate std:learning.documents@1 --input "documents=$corpus" "${models[@]}" 2>&1) ||
        missing "the models are not reachable from this machine's connections: $checked"
    "$splinter" "$@" run std:learning.documents@1 --input "documents=$corpus" "${models[@]}" \
        "${seed_args[@]}" --out "$out" || { echo "run.sh: the run failed; \`splinter resume $out\` continues it" >&2; exit 1; }
    summary true
    ;;
*)
    usage
    ;;
esac
