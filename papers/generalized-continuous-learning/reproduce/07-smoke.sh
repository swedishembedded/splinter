#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [smoke] A handful of tasks through every stage, in minutes: six section-by-section tasks and two of their held-out
# tasks, three outcome-first tasks and one of its held-out, and four examination tasks; two learner attempts and one
# "teacher" attempt (the learner's model) per task; the training sets of all five conditions; condition B trained for
# four steps and evaluated once per examination and held-out task against the base; then condition B again, four
# steps on its recorded training set. The counts printed are samples and vary. A run stopped at any point is continued
# by running this script again: every committed stage is reused and only lost attempts are run again.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

smoke_coll() { # NAME ROOT ID...
  local name=$1 root=$2; shift 2
  { printf 'schema: splinter.collection/v1\nname: %s\nroot: %s\ninclude:\n' $name $root
    printf '  - %s\n' "$@"; } > $X/collections/$name.yaml
}
smoke_coll smoke-forward tasks/forward train/manual-044db1d4-clean-the-log-header \
  train/manual-0c9875ff-remove-trailing-spaces \
  train/manual-10df275c-strip-trailing-spaces-from-log \
  train/manual-18ebaac5-replace-tabs-with-spaces \
  train/manual-2d97698f-remove-first-line-of-notes-md train/manual-2fe2f268-update-navigation-help \
  train/manual-023bed0c-fix-log-timestamps train/manual-11a434a1-fix-config-indentation
smoke_coll smoke-backward tasks/backward train/backward-3a1b4802-reformat-netrw-help-tabs \
  train/backward-b05f6cc7-sort-log-lines-by-timestamp \
  train/backward-f827e63d-remove-trailing-whitespace-in-config-fil \
  train/backward-0570782d-clean-up-vim-plugin-configs
smoke_coll smoke-course tasks/course eval/exam-001-shopping-list eval/exam-002-sensor-readings \
  eval/exam-003-release-checklist eval/exam-004-request-builder
for f in forward backward; do SMOKE=1 $X/gen-recipe.sh $f datasets > $X/recipes/smoke-$f.yaml; done
SMOKE=1 $X/gen-recipe.sh forward b 1 > $X/recipes/smoke-arm-b.yaml
tar -C $X/datasets --no-same-owner --zstd -xf data/source-to-transfer-evidence/arm-datasets/arm-b.tar.zst \
  arm-b/train.jsonl arm-b/validation.jsonl
SMOKE=1 DATA=published $X/gen-recipe.sh forward b 1 > $X/recipes/smoke-published-b.yaml
mkdir -p $REPRO/smoke-runs
( export RUNS=$REPRO/smoke-runs   # the smoke's runs, apart from the experiment's
  factory forward recipes/smoke-forward.yaml
  factory backward recipes/smoke-backward.yaml
  factory arm-b-s1 recipes/smoke-arm-b.yaml forward
  factory published-b-s1 recipes/smoke-published-b.yaml forward )
for r in arm-b-s1 published-b-s1; do grep -A4 '^| arm ' $REPRO/smoke-runs/$r/report.md; done
