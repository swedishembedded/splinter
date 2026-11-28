#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [setup] Clone Brain, Sven and Splinter at the pinned commits and build Sven, Splinter and its execution worker. CPU
# only. Brain is built by 02-build-brain.sh on the machine with the GPUs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

git clone -q "$BRAIN_GIT" brain && git -C brain -c advice.detachedHead=false checkout -q $BRAIN_REV
git clone -q "$SVEN_GIT" sven && git -C sven -c advice.detachedHead=false checkout -q $SVEN_REV
git clone -q "$SPLINTER_GIT" splinter
git -C splinter -c advice.detachedHead=false checkout -q $SPLINTER_REV
make -C sven build/release JOBS=$CARGO_BUILD_JOBS
make -C splinter build
make -C splinter worker/install
