#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [serve] Pull the two models at the revisions the run's store held, make an API key, and start one Brain server per
# card (ports 8810 and up) behind a router on port 8990 that the attempts and evaluations use; training jobs go to one
# card's server directly (BRAIN_TRAIN_URL; a router does not route jobs). Servers run without speculative decoding, as
# in the recorded runs. GPUS is the number of cards (default 4, one node of the recorded run); with GPUS=1 set
# BRAIN_TRAIN_URL=http://127.0.0.1:8810/v1 before sourcing env.sh. The weights take 7.5 GiB (Qwen3-4B) and 28.8 GiB
# (Qwen3.8-27B-FP8) on disk; serving both from one card was not tried. This script was not run as a whole in the test
# of the procedure, which used servers that were already running; its two `brain pull` lines were.
GPUS=${GPUS:-4}
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

S=$REPRO/brain-data && mkdir -p $S $BRAIN_ARTIFACTS $BRAIN_ADAPTERS
brain pull --brain-data-dir $S \
  https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c
brain pull --brain-data-dir $S \
  https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81
[ -s "$BRAIN_KEY_FILE" ] || (umask 077 && head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' \
  > "$BRAIN_KEY_FILE")
for n in $(seq 0 $((GPUS - 1))); do
  mkdir -p $S/rt-$n && chmod 700 $S/rt-$n && rm -f $S/ready-$n
  setsid brain serve --openai 127.0.0.1:$((8810 + n)) --device gpu$n --backend cuda --max-batch 64 \
    --speculative off --api-key-file "$BRAIN_KEY_FILE" --training \
    --artifact-store $BRAIN_ARTIFACTS --serve-adapters $BRAIN_ADAPTERS --adapter-targets all \
    --models-dir $S/models --ready-file $S/ready-$n --runtime-dir $S/rt-$n \
    --cache-dir $S/cache-$n > $S/serve-$n.log 2>&1 < /dev/null &
  echo http://127.0.0.1:$((8810 + n))
done > $S/upstreams
mkdir -p $S/rt-router && chmod 700 $S/rt-router
CUDA_VISIBLE_DEVICES= setsid brain serve --openai 127.0.0.1:8990 --upstreams-file $S/upstreams \
  --upstream-key-file "$BRAIN_KEY_FILE" --api-key-file "$BRAIN_KEY_FILE" --models-dir $S/models \
  --runtime-dir $S/rt-router --ready-file $S/ready-router > $S/router.log 2>&1 < /dev/null &
ready() { local n; for n in $(seq 0 $((GPUS - 1))) router; do [ -e "$S/ready-$n" ] || return 1; done; }
until ready; do sleep 5; done
