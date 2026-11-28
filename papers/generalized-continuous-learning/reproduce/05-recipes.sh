#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# [setup] Write the sandbox's environment, the evaluation plans, the agent's preset and prompt and the machine's
# connection into the task repository, generate every recipe with gen-recipe.sh and have Splinter validate them.
# The system prompt's file is byte-identical to the run's: the narration is appended to the agent's own prompt in every
# attempt and every evaluation, and the training records carry it.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
. "$HERE/env.sh"
cd "$REPRO"

cat > $X/environments/vim/environment.yaml <<'EOF'
schema: splinter.environment/v1
isolation: confined
sandbox:
  resources: { cpus: 2, memory_gb: 4, timeout: 10m }
network:
  mode: model-gateway-only
EOF
for side in exam:eval unseen:train; do
  cat > $X/eval/vim-${side%%:*}-transfer.yaml <<EOF
schema: splinter.evalplan/v1
split: ${side##*:}
environment: environments/vim/environment.yaml
attempts: 4
concurrency: 64
seed: 20261126   # the evaluation plans' sampling seed: an arbitrary integer, the one the recorded runs used
decision: { alpha: 0.05, min_difference: 0.0 }
EOF
  sed 's/^attempts: 4$/attempts: 1/; s/^concurrency: 64$/concurrency: 8/' \
    $X/eval/vim-${side%%:*}-transfer.yaml > $X/eval/smoke-${side%%:*}.yaml
done
cat > $X/presets/sven-no-thinking.yaml <<'EOF'
providers:
  gateway:
    driver_options:
      chat_template_kwargs:
        enable_thinking: false
model:
  sampling_best_effort: true
EOF
echo 'Before each tool call, state in one or two short sentences what you observed and what you' \
  'will do next. No long deliberation.' > $X/prompts/narrate-before-each-call.md
printf 'connections:\n  brain: { protocol: openai, url: "http://127.0.0.1:8990/v1" }\n' \
  > $X/connections.yaml
printf 'connections:\n  brain: { protocol: openai, url: "%s", token: "env:SPLINTER_BRAIN_KEY" }\n' \
  "$BRAIN_CHAT_URL" > $REPRO/machine.yaml

install -m 755 "$HERE/gen-recipe.sh" "$X/gen-recipe.sh"
mkdir -p $REPRO/runs
for f in forward backward; do
  $X/gen-recipe.sh $f material > $X/recipes/$f.yaml
  $X/gen-recipe.sh $f datasets > $X/recipes/$f-datasets.yaml
done
for a in b c d f g; do for s in 1 2 3; do
  f=forward; [ $a = g ] && f=backward
  $X/gen-recipe.sh $f $a $s > $X/recipes/arm-$a-s$s.yaml
done; done
(cd $X && for r in recipes/*.yaml; do splinter validate "$r" --config "$REPRO/machine.yaml" \
  >/dev/null || exit 1; done && echo "every recipe valid")
