# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible training and evaluation runs of tool-using language models for its
# clients. If your team needs expertise in repeating a published learning experiment from pinned code and data, you can
# procure our services by sending an email to info@swedishembedded.com.

# The settings every script of this directory shares: where everything goes, the pinned revisions of the code and of
# the data, where the model servers are, and three helper functions. Sourced by the other scripts; source it yourself
# (`. reproduce/env.sh`) to work in the same environment. Nothing here starts a process.
#
# REPRO is the directory the whole reproduction lives in (default ~/repro). A machine whose model servers are
# elsewhere sets the BRAIN_* variables before sourcing.
export REPRO=${REPRO:-$HOME/repro}
mkdir -p "$REPRO/tmp" "$REPRO/cache" && chmod 700 "$REPRO"
export TMPDIR=$REPRO/tmp CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-48}
X=$REPRO/experiment   # the task repository the recipes run in
SPLINTER_GIT=${SPLINTER_GIT:-https://github.com/swedishembedded/splinter.git}
# The commit this procedure was tested with: later than the controllers of the recorded runs (cc5581333 for the
# authoring runs, f6661e34 for the conditions), and holding every option the conditions used.
SPLINTER_REV=bde8e09f94bb584796acfd9e792db788ba54d263
SVEN_GIT=${SVEN_GIT:-https://github.com/swedishembedded/sven.git}
SVEN_REV=01eabb507058cb37d0254a0340cb4dfe87073576
BRAIN_GIT=https://github.com/swedishembedded/brain.git
# The public history's copy of b726c045b, the build every server of the recorded run ran.
BRAIN_REV=d6bd3baaff537ed69b9fdb23b2f0c702b43f7658
# The reproduction materials (task environments, authoring prompts, schemas, operators and recipes, the Lua prediction
# environment and the examiner) at the commit the paper pins, for 11-materials.sh and 12-iterative.sh.
MATERIALS_GIT=${MATERIALS_GIT:-https://github.com/swedishembedded/continuous-learning-materials.git}
MATERIALS_REV=3b1f8a406092841f9b69bf6b4bd6649029921c55
M=$REPRO/materials   # where 11-materials.sh puts them
# The controller commit the Lua lineages ran (the launch record of the Lua registration names it), for 13-lua-lineage.sh.
LINEAGE_REV=793bb9cef89770bfc58a5a4282cb75ccd9013113
# The model servers of [serve]; a machine that has servers elsewhere sets these first.
export BRAIN_KEY_FILE=${BRAIN_KEY_FILE:-$REPRO/brain.key}
export BRAIN_CHAT_URL=${BRAIN_CHAT_URL:-http://127.0.0.1:8990/v1}
export BRAIN_TRAIN_URL=${BRAIN_TRAIN_URL:-http://127.0.0.1:8813/v1}
export BRAIN_CA_FILE=${BRAIN_CA_FILE:-}
export BRAIN_ARTIFACTS=${BRAIN_ARTIFACTS:-$REPRO/brain-store/artifacts}
export BRAIN_ADAPTERS=${BRAIN_ADAPTERS:-$REPRO/brain-store/adapters}
# What the builds below make, on PATH; the worker starts the agent from SPLINTER_SVEN_BIN.
export PATH=$REPRO/splinter/target/release:$REPRO/splinter/workers/harbor/.venv/bin:$PATH
export PATH=$REPRO/brain/target/release:$PATH SPLINTER_SVEN_BIN=$REPRO/sven/target/release/sven

# The data repositories at the revisions this procedure was tested with. For the authored tasks, the evidence and the
# adapters these are earlier than the revisions the paper's artefact table lists: the later ones add the tasks of the
# later generations, the records of the later experiments and further adapters.
COURSE_REV=ff83d49b1b7d8636300eef73bcc61377af8829b1
TASKS_REV=3636839122fe6369d023e8d959576f30074a0373
TRAJECTORIES_REV=bc55f91f923fc5bdc02b398e1eeebb75da421360
EVIDENCE_REV=413259d233569d0144154e1e2e5198e99095fdc4
ADAPTERS_REV=96e33e51d1e456b104e9c142d11f03ceb8e4ca3d
export COURSE_REV TASKS_REV TRAJECTORIES_REV EVIDENCE_REV ADAPTERS_REV X SPLINTER_GIT SPLINTER_REV SVEN_GIT SVEN_REV \
  BRAIN_GIT BRAIN_REV MATERIALS_GIT MATERIALS_REV M LINEAGE_REV

# hfclone REPOSITORY REVISION DIRECTORY: clone a Hub repository with git at one revision. The task datasets hold tens
# of thousands of small files; a git clone fetches each in seconds, where per-file downloads run into the Hub's request
# limit. The credential helper hands git the `hf` login's token without writing it anywhere.
hfgit() { git -c credential.helper= -c 'credential.helper=!f() { echo username=hf;
  echo "password=$(hf auth token 2>/dev/null)"; }; f' \
  -c filter.lfs.process='git-lfs filter-process' -c filter.lfs.required=true "$@"; }
hfclone() { hfgit clone -q --no-checkout "https://huggingface.co/$1" "$3" &&
  hfgit -C "$3" -c advice.detachedHead=false checkout -q "$2"; }

# factory NAME RECIPE [PARENT]: run a recipe (or fork PARENT's run) into $RUNS/NAME (default $REPRO/runs). This only
# configures one `splinter run` or `splinter fork`; Splinter orchestrates every stage.
factory() {
  local runs=${RUNS:-$REPRO/runs} verb=(run "$2")
  [ -z "${3:-}" ] || verb=(fork "$runs/$3" --recipe "$2")
  ( cd "$X" && export XDG_CACHE_HOME=$REPRO/cache SPLINTER_BRAIN_KEY=$(cat "$BRAIN_KEY_FILE")
    splinter "${verb[@]}" \
      --out "$runs/$1" --state "$runs/.state/$1" --config "$REPRO/machine.yaml" \
      --brain-endpoint "$BRAIN_TRAIN_URL" ${BRAIN_CA_FILE:+--brain-ca-file "$BRAIN_CA_FILE"} \
      --brain-key-file "$BRAIN_KEY_FILE" --brain-artifact-store "$BRAIN_ARTIFACTS" \
      --brain-adapter-dir "$BRAIN_ADAPTERS" --cluster off --job-launcher local )
}
