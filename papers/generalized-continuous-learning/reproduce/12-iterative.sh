#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [iterative] The iterative protocol: three generations of the outcome-first loop, each one recipe of the reproduction
# materials, run in order. A generation authors its tasks from the manual, collects the attempts, trains a candidate,
# evaluates it beside the champion and applies the release rule; the next generation's recipe names this one's run
# directory (runs/loop-g1, runs/loop-g2) as its champion. This script only calls the materials' scripts/run-recipe.sh,
# which configures one `splinter run`; Splinter orchestrates every stage.
#
# Needs: 11-materials.sh, the model servers (06-serve.sh; BRAIN_* of env.sh) with the author model and the learner.
# The three recipes name the 4B learner; the materials hold no separate recipes for the 8B learner, and this script
# runs the 4B loop only. FROM is the generation to start at (default 1), to continue after a finished generation.
# Not run for this paper: the recorded runs are the ones the evidence holds; the first generation's recipe was
# validated (11-materials.sh), and the later ones validate only once the earlier generation's run exists.
FROM=${FROM:-1}
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$M"

for g in 1 2 3; do
  [ "$g" -ge "$FROM" ] || continue
  RUNS=runs scripts/run-recipe.sh "loop-g$g" "recipes/vim-manual/loop/vim-manual-loop-g$g.yaml"
done
