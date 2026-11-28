#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# gen-recipe.sh FAMILY PART [SEED]: write one Splinter recipe of the Vim training-material experiment to stdout.
#   FAMILY  forward (tasks authored section by section) or backward (outcome first)
#   PART    material (the pinned tasks, admission, learner and teacher attempts, the hold-out), datasets (material and
#           the training set of every condition of the family), or a condition letter with its SEED: b all verified,
#           c one per task, d productive actions, f shuffled requests (forward); g outcome first (backward)
# One generator writes every recipe, so the stages a fork shares with its parent are the same text and are reused.
# The `oracle` stage is admission by re-execution: the oracle agent runs each task's reference solution.
# SMOKE=1 shrinks every count and binds the teacher role to the learner's model. DATA=published makes a condition
# train on its recorded training set (datasets/arm-LETTER) instead of one rebuilt from the attempts.
# STUDENT_CONCURRENCY and TEACHER_CONCURRENCY are how many attempts run at once (default: the recorded run's 512 and
# 384 over sixteen cards; a card of that run served 64 requests at once, so lower them to what your servers hold).
set -euo pipefail
family=$1 part=$2 seed=${3:-1}
if [ "${SMOKE:-0}" = 1 ]; then
  coll=smoke-$family exams=smoke-course author=brain:Qwen/Qwen3-4B
  s_att=2 t_att=1 steps=4 every=2 plan=smoke
else
  coll=$family exams=course author=brain:Qwen/Qwen3.8-27B-FP8
  s_att=8 t_att=4 steps=800 every=40 plan=vim
fi
student_args='[--config, presets/sven-no-thinking.yaml, --temperature, "0.7",
            --top-p, "0.8", --top-k, "20"]'
agent="agent: sven
    system_prompt: prompts/narrate-before-each-call.md
    budget: { completion_tokens: 16384, turns: 60 }"
attempts() { # ID MODEL ATTEMPTS CONCURRENCY SEED [ARGS]
  echo "- id: $1
  uses: attempt.collect
  inputs: { tasks: \$stages.tasks.tasks, solved_by: [\$stages.oracle.attempts] }
  with:
    $agent
    model: $2
    environment: environments/vim/environment.yaml
    attempts: $3
    concurrency: $4
    seed: $5"
  [ -z "${6:-}" ] || echo "    args: $6
    files: [presets/sven-no-thinking.yaml]"
}
dataset() { # ID OPTIONS
  echo "- id: $1
  uses: dataset.project
  inputs:
    attempts: [\$stages.student-attempts.attempts, \$stages.teacher-attempts.attempts]
    tasks: \$stages.practice.tasks
  with:
    projection: native-sft
    target: student
    max_block: 16384
    validation: { group_by: task, percent: 10 }
    seed: 4"
  [ -z "${2:-}" ] || echo "$2"   # the condition's own options, after the dataset's seed
}
options() { case $1 in   # what distinguishes a condition's training set from all verified (b, g: nothing)
  c) printf '    per_task: 1\n    prefer: fewest-actions' ;;
  d) printf '    supervise: productive' ;;
  f) printf '    control: shuffled-requests' ;;
esac; }
course=""; [ "$part" = material ] || [ "$part" = datasets ] ||
  course="
  course: { kind: files, path: collections/$exams.yaml }"
[ "${DATA:-attempts}" = attempts ] || course="$course
  records: { kind: files, path: datasets/arm-$part }"
cat <<EOF
schema: splinter.recipe/v2
name: vim-manual-$family-$part-s$seed
inputs:
  tasks: { kind: files, path: collections/$coll.yaml }$course
models:
  author: $author
  student: brain:Qwen/Qwen3-4B
stages:
- id: tasks
  uses: tasks.pin
  inputs: { collection: \$inputs.tasks }
  with: { split: train }
- id: oracle
  uses: attempt.collect
  inputs: { tasks: \$stages.tasks.tasks }
  with: { agent: oracle, environment: environments/vim/environment.yaml, attempts: 1,
          seed: 1, concurrency: 64 }
$(attempts student-attempts student $s_att "${STUDENT_CONCURRENCY:-512}" 21 "$student_args")
$(attempts teacher-attempts author $t_att "${TEACHER_CONCURRENCY:-384}" 22)
- id: practice
  uses: tasks.pin
  inputs: { collection: \$inputs.tasks }
  with: { split: train, holdout: { percent: 10, seed: 41, side: kept } }
- id: unseen
  uses: tasks.pin
  inputs: { collection: \$inputs.tasks }
  with: { split: train, holdout: { percent: 10, seed: 41, side: held } }
EOF
case $part in
  material) ;;
  datasets) if [ $family = forward ]; then arms="b c d f"; else arms=g; fi
    for a in $arms; do dataset sft-$a "$(options $a)"; done ;;
  *) if [ "${DATA:-attempts}" = attempts ]; then dataset sft "$(options $part)"
    else printf -- '- id: sft\n  uses: dataset.import\n  inputs: { records: $inputs.records }\n'
      printf '  with: { target: student, max_block: 16384 }\n'; fi
    cat <<EOF
- id: lora
  uses: model.train
  inputs: { dataset: \$stages.sft.dataset }
  with:
    base: student
    method: lora
    seed: $seed
    params: { rank: 16, alpha: 32, steps: $steps, grad_accum: 4, learning_rate: 0.0002,
              weight_decay: 0, max_block: 16384, base_precision: bf16,
              eval_every: $every, patience: 4 }
- id: exams
  uses: tasks.pin
  inputs: { collection: \$inputs.course }
  with: { split: eval }
EOF
    for ev in exam:exams unseen:unseen; do cat <<EOF
- id: eval-${ev%%:*}
  uses: evaluation
  inputs: { candidate: \$stages.lora.model, tasks: \$stages.${ev##*:}.tasks }
  with:
    plan: eval/$plan-${ev%%:*}$( [ $plan = vim ] && echo -transfer ).yaml
    $agent
    baseline: student
    args: $student_args
    files: [presets/sven-no-thinking.yaml]
    comparisons: 1
EOF
    done ;;
esac
