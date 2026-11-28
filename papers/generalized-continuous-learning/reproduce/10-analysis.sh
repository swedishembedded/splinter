#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [analysis] The registered decision and the secondary comparisons of this repetition's runs (RUNS, default
# $REPRO/runs), with the evidence dataset's own analysis code; then the paper's tables and figures rebuilt from the
# evidence revision its data/artifacts.csv names, and the paper. PAPER_REV is the revision of the paper to build
# (default: the main branch; set it to the commit of the version you are reading to pin it). An empty status at the
# end means the paper's data equal the published evidence byte for byte. To typeset a repetition's own results, copy
# its decision and secondary files over $REPRO/paper-evidence/decision/ before `make vim-data`.
PAPER_REV=${PAPER_REV:-main}
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

A=$REPRO/analysis && mkdir -p $A/results && cp data/source-to-transfer-evidence/analysis/*.py $A/
sed -i "s|glob.glob(\"[^\"]*/runs/arm-\*\")|glob.glob(\"${RUNS:-$REPRO/runs}/arm-*\")|" \
  $A/export-results.py
python3 -I $A/export-results.py
for ev in eval-exam eval-unseen; do
  python3 -I $A/decide.py $A/results $ev > $A/decision-$ev.json
  python3 -I $A/secondary.py $A/results $ev > $A/secondary-$ev.json
done

git -C splinter fetch -q origin "$PAPER_REV"
git -C splinter worktree add -q --detach $REPRO/paper FETCH_HEAD
P=$REPRO/paper/papers/generalized-continuous-learning
rev=$(awk -F, '$2 == "swedishembedded/source-to-transfer-evidence" { print $4 }' $P/data/artifacts.csv)
hfclone datasets/swedishembedded/source-to-transfer-evidence $rev $REPRO/paper-evidence
make -C $P vim-data EVIDENCE=$REPRO/paper-evidence
make -C $REPRO/paper papers/generalized-continuous-learning/pdf
git -C $REPRO/paper status --short papers/generalized-continuous-learning/data
