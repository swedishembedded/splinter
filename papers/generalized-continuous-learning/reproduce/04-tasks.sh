#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [setup] Lay out the task repository Splinter runs the recipes in ($X), with the run's environment files laid over
# the published examination tasks, and check every task file against what the recorded runs pinned. The task
# identifiers must be the run's (train/manual-..., train/backward-..., eval/exam-...), since the hold-out of the
# held-out generated tasks is a hash of a seed and the task identifier. Prints three lines, one per task tree.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

mkdir -p $X/tasks/forward $X/tasks/backward $X/tasks/course $X/collections $X/eval \
  $X/environments/vim $X/presets $X/prompts $X/recipes $X/datasets
cp -r data/vim-headless-mastery-manual/train-forward $X/tasks/forward/train
cp -r data/vim-headless-mastery-manual/train-backward $X/tasks/backward/train
cp -r data/vim-headless-mastery/eval $X/tasks/course/eval
env_src=$X/tasks/forward/train/manual-0007c64a-update-menu-docs/environment
for exam in $X/tasks/course/eval/*/; do
  cp $env_src/Dockerfile $env_src/vim_mcp.py $env_src/sven.yaml "$exam/environment/"
done
for name in forward backward course; do
  printf 'schema: splinter.collection/v1\nname: %s\nroot: tasks/%s\n' $name $name \
    > $X/collections/$name.yaml
done

# Every task file byte-identical to what the runs pinned.
mkdir -p $REPRO/evidence && tar -C $REPRO/evidence --no-same-owner --zstd \
  -xf data/source-to-transfer-evidence/material/material-manifests.tar.zst
python3 -I "$HERE/verify-tasks.py" "$REPRO/evidence" "$X/tasks"
