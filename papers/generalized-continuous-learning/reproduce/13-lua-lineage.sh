#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [lua] One lineage of the Lua experiment: four generations of the learning cycle, one process per generation, with
# the settings of the registration (prereg/rsi5.md). This is the launch script of the recorded runs (its digest is in
# prereg/rsi5-launch.md) with the machine's paths as variables and the per-card lock removed. The cycle is the
# `lineage` program of the controller's repository (samples/campaign-lua), which starts its own model server from the
# Brain binary and asks it for every proposal, prediction and training job.
#
#   13-lua-lineage.sh NAME SEED GENERATOR_SEED
#
# NAME            the lineage's name (the recorded ones: g0, g1, g2, g3)
# SEED            the lineage's seed, and GENERATOR_SEED the seed of the learner's own development generator: both are
#                 listed in the registration
# Variables: LUA51 (a Lua 5.1.5 interpreter; the recorded one is pinned by sha256 in the materials and is not
# published), LUA_MANUAL_PAGES (the pages of sections 5.4, 5.5 and 5.6 of the Lua 5.1 reference manual, three files),
# BRAIN_BIN (default: brain on PATH), MODEL_DIR (the directory holding Qwen/Qwen3-4B), CARD (default 0), FROM (the
# generation to start at, default 1: a lineage continues from its journals) and CAP4 (the request cap of the fourth
# generation, default 40000 as registered; the recorded lineages that spent it were continued with 80000, a recorded
# deviation).
#
# Build first, in a checkout of the controller at $LINEAGE_REV: cargo build --release -p splinter-campaign-lua --bin
# lineage, and set LINEAGE to the binary. Not run for this paper in this form, and not built from the public
# repository for it: the recorded lineages are the ones the evidence holds. The examiner's side (drawing an
# examination, examining the handed-off candidates, the group verdict) is the reproduction materials' and is described
# in their README.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
if [ $# -ne 3 ]; then
  sed -n '/^#   13-lua-lineage.sh/,/^# SEED/p' "$0" >&2
  exit 2
fi
name=$1 seed=$2 generator_seed=$3
: "${LINEAGE:?set LINEAGE to the lineage binary built at $LINEAGE_REV}"
: "${LUA51:?set LUA51 to a Lua 5.1.5 interpreter}"
: "${LUA_MANUAL_PAGES:?set LUA_MANUAL_PAGES to the three pages of sections 5.4 to 5.6 of the Lua 5.1 manual}"
read -r -a pages <<< "$LUA_MANUAL_PAGES"
model_dir=${MODEL_DIR:-$REPRO/brain-data/models}
out=$REPRO/lua
# New programs wanted per generation, so that the pool doubles (1000, 2000, 4000, 8000 records), and the cap on
# proposal requests, ten times the target.
targets=(1000 1000 2000 4000)
caps=(10000 10000 20000 "${CAP4:-40000}")
mkdir -p "$out/lineages/$name" "$out/adapters" "$out/handoff" "$TMPDIR/lua-state"

for g in 1 2 3 4; do
  [ "$g" -ge "${FROM:-1}" ] || continue
  BRAIN_BACKEND=cuda "$LINEAGE" \
    --server-device "gpu${CARD:-0}" --model "$model_dir/Qwen/Qwen3-4B" --base-name Qwen/Qwen3-4B \
    --models-dir "$model_dir" --brain "${BRAIN_BIN:-brain}" \
    --out "$out/lineages/$name" --lineage "$name" --handoff "$out/handoff" --kept-adapters "$out/adapters" \
    --proposer-state "$TMPDIR/lua-state/$name" \
    --manual "${pages[0]}" --manual "${pages[1]}" --manual "${pages[2]}" \
    --lua "$LUA51" --seed "$seed" --generator-seed "$generator_seed" \
    --generations 4 --rounds 1 --run-generations 1 --slots 64 --dev-generator 100 --keep-generator 150 \
    --dev-proposals 300 --keep-proposals 150 --held-out-calls 1400 --proposals-per-round 300 --proposal-calls 800 \
    --proposal-parallel 64 --target-effect 0.09 --discordance 0.2 --retention-margin 0.05 \
    --steps 40 --lr 1e-4 --rank 16 --records-per-step 8 --replay-share 0 --correct-share 0 --min-free-inodes 300 \
    --train-from base-cumulative --cumulative-epochs 2 \
    --frontier-samples 4 --frontier-temperature 1.0 \
    --frontier-target "${targets[$((g - 1))]}" --frontier-request-cap "${caps[$((g - 1))]}" \
    --splinter-commit "$LINEAGE_REV" --sven-commit 6f4b1716c1559460808f9dcb08b0efa7a86fd1d6 \
    --brain-commit 796871647e854a68089631c98842c027cd5c9c7a
done
