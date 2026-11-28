#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [full] The experiment: the material of both authoring modes, every condition's training set, then the fifteen
# adapters (five conditions, three seeds) as forks, each trained and evaluated on the examination and on the held-out
# generated tasks against the base. The adapters are independent: the recorded run started each on its own card
# (BRAIN_TRAIN_URL that card's server), all at once; this loop runs them one after another. Each run directory's
# report.md gives every stage's counts. This script was not run in the test of the procedure; every recipe it uses
# passed `splinter validate`.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

factory forward recipes/forward.yaml
factory backward recipes/backward.yaml
factory forward-datasets recipes/forward-datasets.yaml forward
factory backward-datasets recipes/backward-datasets.yaml backward
for a in b c d f g; do for s in 1 2 3; do
  parent=forward; [ $a = g ] && parent=backward
  factory arm-$a-s$s recipes/arm-$a-s$s.yaml $parent
done; done
