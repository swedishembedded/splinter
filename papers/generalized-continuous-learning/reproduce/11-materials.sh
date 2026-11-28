#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [materials] Clone the reproduction materials at the commit the paper pins into $REPRO/materials, put their inputs
# where the recipes name them, and have Splinter validate every recipe that needs no earlier run: the two authoring
# recipes, the base and teacher examinations, the 21 training-material recipes (conditions and course-exercise forks)
# and the first generation of the iterative protocol. Its later generations name the earlier generation's finished run
# as their champion and are validated by 12-iterative.sh when that run exists.
#
# Needs: the built controller (01-build.sh), the course dataset (03-data.sh), and MANUAL_MD, the Vim 9.1 user manual as
# one Markdown file with a heading per chapter and section (the materials' environments/vim/manual_headings.py makes
# the headings from the manual's text). This script was run for this paper on a machine without accelerators, with the
# materials cloned from a local copy at the pinned commit and a controller built from the repository's main branch:
# all 26 recipes it names validated. Nothing here starts a run.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
: "${MANUAL_MD:?set MANUAL_MD to the Vim 9.1 user manual as Markdown with chapter and section headings}"

[ -d "$M/.git" ] || git clone -q "$MATERIALS_GIT" "$M"
git -C "$M" -c advice.detachedHead=false checkout -q "$MATERIALS_REV"
mkdir -p "$M/data/vim-manual" "$M/tasks/course"
install -m 644 "$MANUAL_MD" "$M/data/vim-manual/manual.md"
# The course as the public dataset lays it out: eval/ is the examination, train/ the published course exercises.
for side in eval train; do
  rm -rf "$M/tasks/course/$side" && cp -r "$REPRO/data/vim-headless-mastery/$side" "$M/tasks/course/$side"
done

cd "$M"
valid=0
for recipe in recipes/vim-manual/transfer.yaml recipes/vim-manual/backward.yaml recipes/vim-manual/exam-base.yaml \
    recipes/vim-manual/exam-teacher.yaml recipes/vim-manual/transfer-arms/*.yaml \
    recipes/vim-manual/loop/vim-manual-loop-g1.yaml; do
  splinter validate "$recipe" > /dev/null || { echo "invalid: $recipe" >&2; exit 1; }
  valid=$((valid + 1))
done
echo "$valid recipes valid at $(git rev-parse HEAD)"
