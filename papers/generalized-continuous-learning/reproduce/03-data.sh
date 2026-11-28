#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [setup] Fetch the five data repositories at the pinned revisions into $REPRO/data. Three of them are private: this
# needs `hf auth login` with read access granted by the author.
#   vim-headless-mastery             the hand-written course; its eval/ side is the examination (public)
#   vim-headless-mastery-manual      the authored tasks (train-forward/, train-backward/)
#   vim-headless-mastery-sft-manual  the same trajectories as chat records; not needed by the scripts below
#   source-to-transfer-evidence      the training sets as trained, the runs' recipes and manifests, the analysis code
#   vim-manual-transfer-adapters     the recorded adapters with their training reports
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

mkdir -p data && cd data
hfclone datasets/swedishembedded/vim-headless-mastery \
  "$COURSE_REV" vim-headless-mastery
hfclone datasets/swedishembedded/vim-headless-mastery-manual \
  "$TASKS_REV" vim-headless-mastery-manual
hfclone datasets/swedishembedded/vim-headless-mastery-sft-manual \
  "$TRAJECTORIES_REV" vim-headless-mastery-sft-manual
hfclone datasets/swedishembedded/source-to-transfer-evidence \
  "$EVIDENCE_REV" source-to-transfer-evidence
hfclone swedishembedded/vim-manual-transfer-adapters \
  "$ADAPTERS_REV" vim-manual-transfer-adapters
cd "$REPRO"
