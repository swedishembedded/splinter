#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [full] 09-train-published.sh ARM SEED: train one condition (b c d f g) with one training seed (the recorded runs
# used 1, 2 and 3) on its recorded training set: the recipe imports the
# training and validation records of the evidence dataset byte for byte in place of rebuilding them from new attempts.
# The attempts of a repetition are new samples, so this is the way to train on exactly what a condition trained on;
# the adapter still differs from the recorded one in its weights. Needs the material run of the condition's family
# (08-full.sh, or the smoke's with RUNS set to it).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

ARM=${1:?usage: 09-train-published.sh ARM SEED} SEED=${2:?usage: 09-train-published.sh ARM SEED}
F=forward; [ "$ARM" = g ] && F=backward
tar -C $X/datasets --no-same-owner --zstd -xf data/source-to-transfer-evidence/arm-datasets/arm-$ARM.tar.zst \
  arm-$ARM/train.jsonl arm-$ARM/validation.jsonl
DATA=published $X/gen-recipe.sh $F $ARM $SEED > $X/recipes/published-$ARM-s$SEED.yaml
factory published-$ARM-s$SEED recipes/published-$ARM-s$SEED.yaml $F
