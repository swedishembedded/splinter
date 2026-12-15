# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements self-improving agent systems for its
# clients. If your team needs expertise in continual learning or agent
# evaluation, you can procure our services by sending an email to
# info@swedishembedded.com.

SHELL := bash

# Local checkouts, for `make deps/local` and `make deps/lock` only. A plain build uses
# the remotes pinned in Cargo.lock.
SVEN_DIR ?= ../sven
VEMU ?= vemu
BRAIN_DIR ?= ../brain

# The binaries and model store `make test/e2e/...` runs against.
BRAIN_BIN ?= $(BRAIN_DIR)/target/release/brain
# brain's qwen3 sample (`qwen3 toy` writes the toy base `make test/online` trains).
QWEN3_BIN ?= $(BRAIN_DIR)/target/release/sample-models-qwen3
# Where and on which port `make test/online` runs (outside the shared servers' 8788-8791).
ONLINE_WORK ?= $(CURDIR)/target/online-cpu
ONLINE_PORT ?= 8813
ESTIMATOR ?= clipped
# The small Qwen3 checkpoint (brain's store layout), port and work directory of `make test/contract/brain/session`.
BRAIN_SESSION_MODEL ?= $(MODELS_DIR)/Qwen/Qwen3-0.6B
BRAIN_SESSION_PORT ?= 8910
BRAIN_SESSION_WORK ?= $(CURDIR)/target/brain-session
SVEN_BIN ?= $(SVEN_DIR)/target/release/sven
SPLINTER_BIN ?= target/release/splinter
MODELS_DIR ?= $(HOME)/.local/share/brain/models

CARGO ?= cargo

# The tests a `make test` runs at once. Each one writes scratch directories and starts runtimes, and the default (one per
# core) exhausts the disk quota and starves the timing assertions on a many-core shared node.
TEST_THREADS ?= 16
# The tests run brain in process (the timeline models train and serve there), and brain picks its
# devices from its environment: left alone it opens every GPU on the machine, and on a node whose cards
# another job has filled a device that cannot be created fails or wedges and the test never ends.
# The test tiers need no GPU, so they say so.
CPU_ONLY := BRAIN_DEVICE=cpu BRAIN_BACKEND=cpu

# Shared-node lease kit (scripts/lease). One root holds the lane worktrees, the
# per-lane cargo targets and the lock files: this user's state directory unless
# a shared node names the root its users share (`make lease/... LEASE_ROOT=DIR`).
LEASE_ROOT ?= $(or $(XDG_STATE_HOME),$(HOME)/.local/state)/splinter/lease
LEASE_REPO ?= .
LEASE_LANE ?=
GPU_LOCK ?= $(LEASE_ROOT)/gpu.lock
# Release everywhere, tests included: brain's kernels are unusably slow
# unoptimised, and one profile means one set of compiled dependencies.
PROFILE := --release

# Splinter's own Rust sources: tracked or new, and present in the working
# tree (a tracked file deleted there is no longer a source file).
RUST_SOURCES = $(wildcard $(shell git ls-files --cached --others --exclude-standard '*.rs'))

# Every workspace package (crates and samples): one sed over the manifests, so
# adding a crate adds its build/crate/<package> and test/crate/<package>
# targets. The first `name =` after [package] is the package name.
CRATE_PACKAGES := $(shell sed -sn '/^\[package\]/,/^name *=/s/^name *= *"\(.*\)"/\1/p' crates/*/Cargo.toml samples/*/Cargo.toml samples/*/*/Cargo.toml)

# MAKE TARGETS (rule: .agents/rules/make-targets.md). A target is
# `make <concept>/<subconcept>/.../<action>`: concept first, verb last, one
# segment per directory level, and every prefix is itself a target so
# `make <TAB>` descends one level at a time. Where a set follows from the tree
# (gates, crates, papers) it is GENERATED as explicit targets by static pattern
# rules over a computed list - never `%` pattern rules, which bash completion
# cannot see - so adding a script, crate or paper adds a target. `make help`
# prints the tree from the ##@ section and ## doc lines;
# scripts/gates/check-make-targets.sh (check/gates/make-targets) enforces the
# naming. An area target is either the default action for its area (build,
# test, check, papers) or, where no default is safe or sensible (deps, hooks,
# samples, build/crate, test/crate), only lists its children and does nothing
# else.

# ---------------------------------------------------------------------------
##@ Build and test
## The whole workspace by default; one package on demand.

## build - default: build every package (release profile)
build:
	$(CARGO) build --locked $(PROFILE) --workspace

## build/crate - lists the per-package build targets; builds nothing
build/crate:
	@bash scripts/make-help.sh build/crate

## build/crate/<package> - build one workspace package (not part of `make build`)
BUILD_CRATE_TARGETS := $(addprefix build/crate/,$(CRATE_PACKAGES))
$(BUILD_CRATE_TARGETS): build/crate/%:
	$(CARGO) build --locked $(PROFILE) -p $*

## test - default: run every test (no model, no GPU needed)
test: deps/lua-dialects
	$(CPU_ONLY) $(CARGO) test --locked $(PROFILE) --workspace -- --test-threads=$(TEST_THREADS)
	python3 samples/adams/test_fetch.py
	python3 scripts/qualify/test_qualify.py
	python3 -I scripts/cluster/test_rank_env.py
	python3 -I scripts/e2e/workbench/test_record.py

## test/crate - lists the per-package test targets; tests nothing
test/crate:
	@bash scripts/make-help.sh test/crate

## test/crate/<package> - run one workspace package's tests (not part of `make test`)
TEST_CRATE_TARGETS := $(addprefix test/crate/,$(CRATE_PACKAGES))
test/crate/splinter-campaign-lua: deps/lua-dialects
$(TEST_CRATE_TARGETS): test/crate/%:
	$(CPU_ONLY) $(CARGO) test --locked $(PROFILE) -p $*

## test/package - the specs of the install and release publishing scripts against scratch directories, a fake make and a fake gh (bats; no build, seconds)
test/package:
	bats scripts/package/install-deb.bats scripts/package/install-worker.bats scripts/package/publish-deb.bats

## test/worker - the Harbor worker's own tests: Harbor jobs in the proot sandbox against stub models, no network, and every trajectory splinter-agent composes held to Harbor's ATIF validator (needs `make worker/install` and sven on PATH)
test/worker:
	cd workers/harbor && .venv/bin/python -m pytest
	$(CARGO) test --locked $(PROFILE) -p splinter-agent --test it -- atif_composed --ignored

## worker - lists the execution worker targets; does nothing
worker:
	@bash scripts/make-help.sh worker

## worker/install - create workers/harbor/.venv and install the pinned Harbor worker with its test dependencies (needs network)
worker/install:
	python3 -m venv workers/harbor/.venv
	workers/harbor/.venv/bin/pip install -e 'workers/harbor[test]'

## test/families - the repository task families: baselines pass identically five times, conventions hold, faults are caught (no model, no GPU, minutes)
test/families:
	python3 scripts/tasks/families.py check
	python3 scripts/tasks/families.py mutate
	python3 scripts/tasks/test_runaway.py

## test/methods - one falsifiable smoke per learning method (SFT, rejection sampling, DPO, GRPO, distillation, continued pretraining, test-time search, retrieval, self-play) on a toy model served by a built brain (BRAIN_BIN, with brain's qwen3 sample sample-models-qwen3 beside it) on the CPU, printed as a table of held-out scores before and after (no GPU, minutes; exit 3 means no brain binary or sample)
test/methods:
	bash scripts/methods/table.sh "$(CARGO)" "$(PROFILE)" "$(BRAIN_BIN)"

## test/online - train.online end to end on the real stack on the CPU (a toy qwen3 base, brain serve with training, sven rollouts), the controller and brain each killed and resumed mid-run, the products checked (needs BRAIN_BIN, QWEN3_BIN; ONLINE_WORK, ONLINE_PORT; ESTIMATOR clipped or score-centred; minutes)
test/online:
	$(CARGO) build --locked $(PROFILE) -p splinter
	bash scripts/online/cpu-stack.sh "$(or $(CARGO_TARGET_DIR),target)/release/splinter" "$(BRAIN_BIN)" "$(QWEN3_BIN)" "$(ONLINE_WORK)" "$(ONLINE_PORT)" "$(ESTIMATOR)"

## test/online/watchdog - the online watchdog on the CPU stack, both runs: a poisoned grader must be rolled back and recovered from, a clean run never rolled back (needs BRAIN_BIN, QWEN3_BIN; ONLINE_WORK, ONLINE_PORT; minutes)
test/online/watchdog: test/online/watchdog/fault test/online/watchdog/clean

## test/online/watchdog/fault - train.online with a watchdog whose training grader flips its reward for a window after a warm-up: alarm, evaluation, rollback to the anchor, recovery in a later epoch, the audit and its numbers printed
test/online/watchdog/fault:
	$(CARGO) build --locked $(PROFILE) -p splinter
	bash scripts/online/cpu-watchdog.sh "$(or $(CARGO_TARGET_DIR),target)/release/splinter" "$(BRAIN_BIN)" "$(QWEN3_BIN)" "$(ONLINE_WORK)/watchdog-fault" "$(ONLINE_PORT)" fault

## test/online/watchdog/clean - the same run with an honest grader: evaluated, never rolled back
test/online/watchdog/clean:
	$(CARGO) build --locked $(PROFILE) -p splinter
	bash scripts/online/cpu-watchdog.sh "$(or $(CARGO_TARGET_DIR),target)/release/splinter" "$(BRAIN_BIN)" "$(QWEN3_BIN)" "$(ONLINE_WORK)/watchdog-clean" "$(ONLINE_PORT)" clean

## test/online/pinned - train.online with every episode pinned to the version it started on, under publish_every 1: every rollout's span one version, every version served under its own id
test/online/pinned:
	$(CARGO) build --locked $(PROFILE) -p splinter
	bash scripts/online/cpu-watchdog.sh "$(or $(CARGO_TARGET_DIR),target)/release/splinter" "$(BRAIN_BIN)" "$(QWEN3_BIN)" "$(ONLINE_WORK)/pinned" "$(ONLINE_PORT)" pinned

## test/online/merged - train.online with every exact, append-only session merged into one record: a merged session trained, the sessions that stayed one record per call counted by why
test/online/merged:
	$(CARGO) build --locked $(PROFILE) -p splinter
	bash scripts/online/cpu-watchdog.sh "$(or $(CARGO_TARGET_DIR),target)/release/splinter" "$(BRAIN_BIN)" "$(QWEN3_BIN)" "$(ONLINE_WORK)/merged" "$(ONLINE_PORT)" merged

## test/online/bench - GPU run: train.online over a small subset of a bench environment's training task set (BENCH_TASKS: its training task folders, never exams; BENCH_ENVIRONMENT: its environment file; BENCH_BASE: the base's model id) on a served brain (BRAIN_ENDPOINT, BRAIN_KEY_FILE, BRAIN_ARTIFACTS, BRAIN_ADAPTERS), with the declared tools, the frontier selector, pinned episodes and the watchdog; prints its groups, versions, health and watchdog
test/online/bench:
	$(CARGO) build --locked $(PROFILE) -p splinter
	bash scripts/online/bench-task-set.sh "$(abspath $(or $(CARGO_TARGET_DIR),target)/release/splinter)" "$(BENCH_TASKS)" "$(BENCH_ENVIRONMENT)" "$(BENCH_BASE)" "$(ONLINE_WORK)/bench" "$(BRAIN_ENDPOINT)" "$(BRAIN_KEY_FILE)" "$(BRAIN_ARTIFACTS)" "$(BRAIN_ADAPTERS)"

## test/online/bench/prepare - the same run's repository, task subsets and recipe written, its command printed, nothing run
test/online/bench/prepare:
	bash scripts/online/bench-task-set.sh "$(abspath $(or $(CARGO_TARGET_DIR),target)/release/splinter)" "$(BENCH_TASKS)" "$(BENCH_ENVIRONMENT)" "$(BENCH_BASE)" "$(ONLINE_WORK)/bench" "$(BRAIN_ENDPOINT)" "$(BRAIN_KEY_FILE)" "$(BRAIN_ARTIFACTS)" "$(BRAIN_ADAPTERS)" prepare

## test/online/eval-servers - train.online with agent: sven on the Harbor worker and the watchdog on an evaluation server of its own (two CPU brain servers, ONLINE_PORT and the next port): every compared version served there and withdrawn afterwards, the evaluations' worker rollouts bound to it alone, the training's to the learner
test/online/eval-servers:
	$(CARGO) build --locked $(PROFILE) -p splinter
	PATH="$(CURDIR)/workers/harbor/.venv/bin:$$PATH" bash scripts/online/cpu-eval-servers.sh "$(or $(CARGO_TARGET_DIR),target)/release/splinter" "$(BRAIN_BIN)" "$(QWEN3_BIN)" "$(ONLINE_WORK)/eval-servers" "$(ONLINE_PORT)"

## test/online/tools - train.online's rollouts on the execution worker in their tasks' own environment: an agent offered exactly the MCP tool its task's image declares, graded by the task's verifier, against a scripted policy and learner (needs `make worker/install`, sven on PATH and the network to build the task image; minutes)
test/online/tools:
	PATH="$(CURDIR)/workers/harbor/.venv/bin:$$PATH" $(CARGO) test --locked $(PROFILE) -p splinter-factory --test it -- online::worker --ignored

## test/online/tools/tasks - the same on any task set that declares tools (TASKS: a directory of task folders, a handful; the first is rolled out by a policy that calls the first tool it is offered): every offered tool is one a task declares, every call answers, every rollout is graded by its task's verifier
test/online/tools/tasks:
	@test -n "$(TASKS)" || { echo "TASKS=<directory of task folders> is required" >&2; exit 2; }
	rm -rf target/online-tools/tasks && mkdir -p target/online-tools/tasks && cp -r "$(TASKS)"/. target/online-tools/tasks/
	PATH="$(CURDIR)/workers/harbor/.venv/bin:$$PATH" $(CARGO) test --locked $(PROFILE) -p splinter-factory --test it -- online::worker::any_task --ignored

## test/contract - lists the cross-project contract targets; runs nothing
test/contract:
	@bash scripts/make-help.sh test/contract

## test/contract/brain - the records Splinter's views write are the records a served brain's trainer reads: every record accepted, only the assistant's actions supervised (counted independently), sampled ids and a refused broken record, on a tokenizer-only model on the CPU (BRAIN_BIN, no weights, no GPU, seconds; exit 3 means no brain binary)
test/contract/brain:
	bash scripts/contract/brain.sh "$(CARGO)" "$(PROFILE)" "$(BRAIN_BIN)"

## test/contract/brain/session - a sven tool session served by a real brain on the CPU (a small Qwen3, BRAIN_SESSION_MODEL, f32 KV, a port in 8910-8919): every call's history append-only, each rollout merged into one record per segment, the group accepted by brain's check_dataset and every behaviour log-probability reproduced by brain's score (BRAIN_BIN; refused, never skipped, without a brain binary or the checkpoint; tens of minutes)
test/contract/brain/session:
	$(CARGO) build --locked $(PROFILE) -p splinter-brain-session
	"$(or $(CARGO_TARGET_DIR),target)/release/brain-session" --brain "$(BRAIN_BIN)" --model "$(BRAIN_SESSION_MODEL)" \
		--port "$(BRAIN_SESSION_PORT)" --work "$(BRAIN_SESSION_WORK)"

## test/conformance - the per-PR validation tier: every per-PR row of the validation map (docs/contributing/validation.md) run once and written to target/conformance/evidence.jsonl (no model, no GPU, seconds to minutes)
test/conformance:
	python3 -I scripts/conformance/evidence.py --cargo "$(CARGO)"

## test/conformance/integration - the integration validation tier: each defect of scripts/conformance/mutants.tsv applied to the source in turn with the kill rate printed; fails when a mutant survives (no model, no GPU, minutes). The map's learning row is `make test/methods`.
test/conformance/integration:
	python3 -I scripts/conformance/mutants.py --cargo "$(CARGO)"

## test/conformance/tla - the TLA+ tier: every specification under validation/tla checked by TLC and each of its one-line mutations found as a violation of its named property (TLAPLUS_DIR=<make deps/tlaplus directory>; no model, no GPU, no network)
test/conformance/tla:
	test -n "$(TLAPLUS_DIR)" || { echo "test/conformance/tla: give TLAPLUS_DIR=<directory of make deps/tlaplus>"; exit 2; }
	python3 -I scripts/conformance/tla.py --tlaplus-dir "$(TLAPLUS_DIR)"

## test/conformance/live - the live tier: the judged kinds' calibrated judge and model-assisted claim extraction against labelled sessions, on a real model (SPLINTER_LIVE_REMOTE=<a sven remote.yaml: its endpoint and token>, SPLINTER_LIVE_MODEL=<model id>; a few dozen requests)
test/conformance/live:
	test -n "$(SPLINTER_LIVE_REMOTE)" -a -n "$(SPLINTER_LIVE_MODEL)" || { echo "test/conformance/live: give SPLINTER_LIVE_REMOTE=<remote.yaml> and SPLINTER_LIVE_MODEL=<model id>"; exit 2; }
	mkdir -p target && printf 'remote: "%s"\nmodel: "%s"\n' "$(SPLINTER_LIVE_REMOTE)" "$(SPLINTER_LIVE_MODEL)" > target/live-model.yaml
	$(CARGO) test --locked -p splinter-pipelines --test it live_model -- --ignored --test-threads=1

## test/conformance/external - the frozen independent-reference fixtures regenerated by their pinned references (scipy, statsmodels, networkx, rank-bm25, the reference projector) and compared byte for byte; builds target/validation/venv from validation/references.lock.yaml first when it is missing (network for the first build; seconds after)
test/conformance/external:
	test -x target/validation/venv/bin/python || python3 -I scripts/conformance/external.py env
	python3 -I scripts/conformance/external.py check
	python3 -I scripts/conformance/test_external.py

## test/storage - lists the storage targets; runs nothing
test/storage:
	@bash scripts/make-help.sh test/storage

## test/storage/faults - the product store killed at every durability boundary and recovered, and the run state against a reference model of two controllers (no model, no GPU, seconds)
test/storage/faults:
	$(CARGO) test --locked $(PROFILE) -p splinter-store --test it -- crash:: runstate_model:: factory_products::

## test/factory - lists the factory targets; runs nothing
test/factory:
	@bash scripts/make-help.sh test/factory

## test/factory/faults - the controller interrupted, taken over and resumed, a panicking or stalled operation, and each input changed alone recomputing exactly what depends on it (fake backends, no model, no GPU, minutes)
test/factory/faults:
	$(CARGO) test --locked $(PROFILE) -p splinter-factory --test it -- factory_run:: foreach:: recompute:: reuse::

## test/environments - lists the environment plugin targets that need tools beyond the build; runs nothing
test/environments:
	@bash scripts/make-help.sh test/environments

## test/environments/firmware - the firmware-emulator plugin's specs: Cortex-M33 programs built by clang and run in vemu, admission and grading (VEMU, default `vemu` on PATH; clang; no GPU, minutes)
test/environments/firmware:
	VEMU="$(VEMU)" $(CARGO) test --locked $(PROFILE) -p splinter-knowledge --test it -- factory_firmware --ignored

## test/e2e - lists the end-to-end targets, which need built brain and sven binaries; runs nothing
test/e2e:
	@bash scripts/make-help.sh test/e2e

## test/e2e/brain-sven - brain serves a model and sven completes a tool-using task with it (BRAIN_BIN, SVEN_BIN, MODELS_DIR; CPU backend, no GPU, minutes to tens of minutes; exit 3 means a prerequisite is missing and nothing was tested)
test/e2e/brain-sven:
	bash scripts/e2e/brain-sven.sh $(BRAIN_BIN) $(SVEN_BIN) $(MODELS_DIR)

## test/e2e/workbench - the interactive learning workbench's end-to-end procedure on real components, no GPU: an empty project to a published release through the command line and the workbench on a pseudo-terminal (the execution worker's confined sandbox, sven on its mock model, brain training a toy base on the CPU), every mandatory check asserted and the product measurements written to WORKBENCH_OUT/report.md (WORKBENCH_OUT=<new directory outside the repository>; BRAIN_BIN, QWEN3_BIN, SVEN_BIN; needs `make worker/install`; tens of minutes)
test/e2e/workbench:
	test -n "$(WORKBENCH_OUT)" || { echo "test/e2e/workbench: give WORKBENCH_OUT=<a new directory outside the repository>"; exit 2; }
	$(CARGO) build --locked $(PROFILE) -p splinter -p splinter-sandbox --bins
	python3 -I scripts/e2e/workbench/qualify.py --out "$(WORKBENCH_OUT)" --splinter "$(or $(CARGO_TARGET_DIR),target)/release/splinter" --confine "$(or $(CARGO_TARGET_DIR),target)/release/splinter-confine" --worker workers/harbor/.venv/bin/splinter-harbor-worker --brain "$(BRAIN_BIN)" --qwen3 "$(QWEN3_BIN)" --sven "$(SVEN_BIN)"

WORKBENCH_MODEL ?= Qwen/Qwen3-4B
WORKBENCH_DEVICE ?= gpu0
## test/e2e/workbench/served - the same procedure with sven on a model of brain's store, served by brain on a card, as the base agent and the evaluated candidate, so the capability's gate can promote a verified improvement; card hours measured (WORKBENCH_OUT; WORKBENCH_MODEL, default Qwen/Qwen3-4B; WORKBENCH_DEVICE, default gpu0, CUDA; MODELS_DIR, read only; BRAIN_BIN, SVEN_BIN; needs `make worker/install`)
test/e2e/workbench/served:
	test -n "$(WORKBENCH_OUT)" || { echo "test/e2e/workbench/served: give WORKBENCH_OUT=<a new directory outside the repository>"; exit 2; }
	$(CARGO) build --locked $(PROFILE) -p splinter -p splinter-sandbox --bins
	python3 -I scripts/e2e/workbench/qualify.py --out "$(WORKBENCH_OUT)" --splinter "$(or $(CARGO_TARGET_DIR),target)/release/splinter" --confine "$(or $(CARGO_TARGET_DIR),target)/release/splinter-confine" --worker workers/harbor/.venv/bin/splinter-harbor-worker --brain "$(BRAIN_BIN)" --sven "$(SVEN_BIN)" --model "$(WORKBENCH_MODEL)" --models-dir "$(MODELS_DIR)" --device "$(WORKBENCH_DEVICE)" --backend cuda --max-batch 8

# ---------------------------------------------------------------------------
## schemas - default: schemas/generate
schemas: schemas/generate

## schemas/generate - regenerate schemas/factory/*.schema.json, the learning factory contracts' JSON Schemas, from their Rust types (a test fails when the committed files differ)
schemas/generate:
	cargo run --locked -q --release -p splinter-core --example factory-schemas -- schemas/factory
	cargo run --locked -q --release -p splinter-knowledge --example catalogue-schema -- schemas/factory

##@ Checks
## Every gate over the whole tree: what the hooks check per commit.

## check - default: check/gates, check/fmt, check/clippy, check/papers
check: check/gates check/fmt check/clippy check/papers

# Text gates: scripts/gates/check-<gate>.sh is the target check/gates/<gate>.
# The two Python gates are written out. A gate that needs flags would be an
# explicit override of its generated rule.
# lock-pushed reads the sibling checkouts, so it is written out below.
GATE_NAMES := $(filter-out lock-pushed,$(patsubst scripts/gates/check-%.sh,%,$(wildcard scripts/gates/check-*.sh)))
GATE_TARGETS := $(addprefix check/gates/,$(GATE_NAMES))

## check/gates - default: every text gate below (hygiene, headers, paths, file sizes,
##   citations, manifests, lock sources, repo scope, environment reads, seed literals,
##   crate layering, unused dependencies, history, make target naming, roadmap index, AGENTS.md budget and paths)
check/gates: check/gates/text-hygiene check/gates/spdx check/gates/lock-pushed $(GATE_TARGETS)

## check/gates/text-hygiene - ASCII punctuation, whitespace, line endings, parseable files
check/gates/text-hygiene:
	python3 scripts/hooks/text-hygiene.py

## check/gates/spdx - every tracked source file carries its SPDX and copyright header
check/gates/spdx:
	python3 scripts/spdx/check.py $$(git ls-files)

## check/gates/lock-pushed - every sven and brain revision Cargo.lock pins is on that checkout's local origin/main (SVEN_DIR, BRAIN_DIR; release-level, never fetches)
check/gates/lock-pushed:
	bash scripts/gates/check-lock-pushed.sh $(SVEN_DIR) $(BRAIN_DIR)

## check/gates/<gate> - run scripts/gates/check-<gate>.sh alone (one target per script)
##   Each script's header says what it enforces.
$(GATE_TARGETS): check/gates/%: scripts/gates/check-%.sh
	bash $<

## check/papers - every paper's claims ledger re-verified at its pinned commits (needs sibling sven and brain checkouts)
check/papers:
	$(MAKE) -C papers/splinter-brain-sven-flywheel verify

## check/fmt - formatting of Splinter's own sources
check/fmt:
	rustfmt --edition 2021 --check $(RUST_SOURCES)

## check/clippy - clippy on every target, warnings denied (compiler, clippy and cargo's
##   manifest lints such as `unused dependency`, which -D warnings does not promote and
##   which carry no file:line prefix, so the log is checked by scripts/gates/cargo-warnings.sh)
CLIPPY_LOG = $(or $(CARGO_TARGET_DIR),target)/clippy-warnings.log
check/clippy:
	@mkdir -p $(dir $(CLIPPY_LOG))
	@$(CARGO) clippy --locked $(PROFILE) --workspace --all-targets --message-format=short -- -D warnings >$(CLIPPY_LOG) 2>&1; st=$$?; \
	cat $(CLIPPY_LOG); [ $$st -eq 0 ] || exit $$st; \
	w=$$(scripts/gates/cargo-warnings.sh $(CLIPPY_LOG)); \
	if [ -n "$$w" ]; then echo "cargo warnings:" >&2; echo "$$w" >&2; exit 1; fi

# ---------------------------------------------------------------------------
## env - lists the environment targets; does nothing
env:
	@bash scripts/make-help.sh env

## env/measure - a served model's pass rate on environments' closed-book dev instances, recorded with `env band` (SPLINTER_BIN, STORE, ENDPOINT, MODEL, ENVS, WORK; ATTEMPTS, JOBS; serve the model first, under the card's lock)
env/measure:
	python3 scripts/env/measure.py --splinter $(SPLINTER_BIN) --store $(STORE) --endpoint $(ENDPOINT) --model $(MODEL) --work $(WORK) \
		--attempts $(or $(ATTEMPTS),8) --jobs $(or $(JOBS),8) $(ENVS)

##@ Papers and samples
## Paper PDFs, and the sample applications' own actions.

PAPER_DIRS := $(patsubst %/Makefile,%,$(wildcard papers/*/Makefile))
PAPER_TARGETS := $(addsuffix /pdf,$(PAPER_DIRS))

## papers - default: papers/pdf (every paper's PDF; see papers/paper.mk)
papers: papers/pdf

## papers/pdf - build every paper's PDF
papers/pdf: $(PAPER_TARGETS)

## papers/<name> - build that paper's PDF (same as papers/<name>/pdf)
$(PAPER_DIRS): %: %/pdf

## papers/<name>/pdf - build one paper's PDF
$(PAPER_TARGETS): papers/%/pdf:
	$(MAKE) -C papers/$*

# Papers whose Makefile builds an arXiv source archive beside the PDF.
ARXIV_DIRS := $(patsubst %/Makefile,%,$(shell grep -l '^arxiv/check:' papers/*/Makefile))
ARXIV_TARGETS := $(addsuffix /arxiv,$(ARXIV_DIRS))
ARXIV_CHECK_TARGETS := $(addsuffix /arxiv/check,$(ARXIV_DIRS))

## papers/<name>/arxiv - build that paper's arXiv source archive (built with its PDF too)
$(ARXIV_TARGETS): papers/%/arxiv:
	$(MAKE) -C papers/$* arxiv

## papers/<name>/arxiv/check - rebuild the archive and compile it in a clean room as arXiv would
$(ARXIV_CHECK_TARGETS): papers/%/arxiv/check:
	$(MAKE) -C papers/$* arxiv/check

## samples - lists the sample targets; runs nothing (build one with build/crate/<package>)
samples:
	@bash scripts/make-help.sh samples

## samples/generations - lists the generations sample's targets; runs nothing
samples/generations:
	@bash scripts/make-help.sh samples/generations

## samples/generations/anchor-200 - build the 200-question anchor suite into target/samples/generations/ (generated, gitignored)
samples/generations/anchor-200:
	python3 samples/generations/anchor200.py target/samples/generations/anchor-200.jsonl

## samples/document-learning - lists the document-learning sample's targets; runs nothing
samples/document-learning:
	@bash scripts/make-help.sh samples/document-learning

## samples/document-learning/smoke - the one workflow on the sample's corpus, run through the SDK against scripted services, no training: every dataset and export is made (no model, no GPU, no network)
samples/document-learning/smoke:
	$(CARGO) run --locked $(PROFILE) -q -p splinter-document-learning -- smoke

## samples/document-learning/learn - the one workflow on the sample's corpus against real services; exits 3 with nothing claimed when one is missing (STUDENT=, TEACHER=, JUDGE= as CONNECTION:NAME; OUT=<run directory>; ARGS=<the program's flags, such as --brain-endpoint, --brain-key-file, --brain-artifact-store, --brain-adapter-dir, --seed, --param>)
samples/document-learning/learn:
	$(CARGO) run --locked $(PROFILE) -q -p splinter-document-learning -- learn --student "$(STUDENT)" --teacher "$(TEACHER)" --judge "$(JUDGE)" --out "$(or $(OUT),target/samples/document-learning)" $(ARGS)

## samples/document-learning/corpus - write a corpus of invented documents to OUT/corpus and their facts to OUT/facts.json (the answer key stays out of the documents) (DOCUMENTS=<count>; OUT=<new or empty directory>; ARGS=<more flags, such as --seed>); generated, never committed
samples/document-learning/corpus:
	$(CARGO) run --locked $(PROFILE) -q -p splinter-document-learning -- corpus $(if $(DOCUMENTS),--documents "$(DOCUMENTS)") --out "$(or $(OUT),target/samples/document-learning/generated)" $(ARGS)

## samples/tool-syntax - lists the tool-syntax sample's targets; runs nothing
samples/tool-syntax:
	@bash scripts/make-help.sh samples/tool-syntax

## samples/tool-syntax/audit - the task catalog checks itself (no model, no GPU, no network)
samples/tool-syntax/audit:
	$(CARGO) run --locked $(PROFILE) -p splinter-tool-syntax -- audit

## samples/repo-replay - lists the repo-replay sample's targets; runs nothing
samples/repo-replay:
	@bash scripts/make-help.sh samples/repo-replay

## samples/repo-replay/audit - the gate checks itself on a fixture history with scripted models (no model, no GPU, no network)
samples/repo-replay/audit:
	$(CARGO) run --locked $(PROFILE) -p splinter-repo-replay -- audit

## samples/model-check - lists the model-check sample's targets; runs nothing
samples/model-check:
	@bash scripts/make-help.sh samples/model-check

## samples/model-check/audit - every TLA+ specification, Lua reference implementation and mutation checks itself; no model, no GPU, no network (LUA=<Lua 5.1 interpreter>, TLAPLUS_DIR=<make deps/tlaplus directory>)
samples/model-check/audit:
	test -n "$(LUA)" -a -n "$(TLAPLUS_DIR)" || { echo "samples/model-check/audit: give LUA=<interpreter> and TLAPLUS_DIR=<directory>"; exit 2; }
	$(CARGO) run --locked $(PROFILE) -p splinter-model-check -- audit --lua "$(LUA)" --tlaplus-dir "$(TLAPLUS_DIR)"

## samples/model-check/report - the mutation-detection table of every family: what the explorer and what TLC find in each mutant; no model, no GPU, no network (LUA=, TLAPLUS_DIR= as for the audit)
samples/model-check/report:
	test -n "$(LUA)" -a -n "$(TLAPLUS_DIR)" || { echo "samples/model-check/report: give LUA=<interpreter> and TLAPLUS_DIR=<directory>"; exit 2; }
	$(CARGO) run --locked $(PROFILE) -p splinter-model-check -- report --lua "$(LUA)" --tlaplus-dir "$(TLAPLUS_DIR)"

# ---------------------------------------------------------------------------
##@ Documentation
## The manual under docs/, published as Markdown pages and a PDF by the pinned publisher.
## The contributor notes under .agents/ are not published; their roadmap index is generated.

NODE ?= node
DOCS_PUBLISHER ?= tools/docs-publisher/docs-publisher.mjs
DOCS_OUT := build/docs
DOCS_PDF := build/splinter-manual.pdf
# Every page whose commands the command-line grammar must accept: the manual, the
# READMEs it includes, and the READMEs that introduce the repository and the command.
DOCS_COMMAND_PAGES = $(shell find docs -name '*.md' | sort) README.md crates/splinter/README.md \
	$(shell sed -n 's/^ *- source: //p' docs/manifest.yaml)

# The pin is verified unless DOCS_PUBLISHER is overridden on the command line.
_docs-publisher-pin:
	@$(if $(filter command line,$(origin DOCS_PUBLISHER)),true,cd tools/docs-publisher && sha256sum -c docs-publisher.mjs.sha256 >/dev/null)

## docs - default: docs/build
docs: docs/build

## docs/build - the documentation publication in build/docs (offline: compiles no Rust, loads no model)
docs/build: _docs-publisher-pin
	$(NODE) $(DOCS_PUBLISHER) build --root . --manifest docs/manifest.yaml --out $(DOCS_OUT)

## docs/check - build twice and compare, check links and coverage, then the generated command reference and every command the manual shows against the built SPLINTER_BIN
docs/check: _docs-publisher-pin docs/build
	$(NODE) $(DOCS_PUBLISHER) check --root . --manifest docs/manifest.yaml
	@test -x $(SPLINTER_BIN) || { echo "docs/check: $(SPLINTER_BIN) is missing; build it with: make build/crate/splinter" >&2; exit 1; }
	$(SPLINTER_BIN) cli-reference --check docs/reference/cli.md
	$(SPLINTER_BIN) cli-reference --check-invocations $(DOCS_COMMAND_PAGES)
	python3 scripts/docs/check-site-links.py $(DOCS_OUT) $$( (git ls-files '*.md'; find docs -name '*.md') | grep -v -e '^papers/' -e '^\.agents/' | sort -u)

## docs/screenshots - the workbench's demo views drawn at two fixed sizes as HTML pages in target/screenshots (a test; nothing is committed)
docs/screenshots:
	$(CPU_ONLY) $(CARGO) test --locked $(PROFILE) -p splinter-tui --test render screenshots -- --ignored

## docs/pdf - the manual as one PDF in the order of docs/manifest.yaml (needs pandoc and xelatex)
docs/pdf: docs/build
	python3 scripts/docs/pdf.py $(DOCS_OUT) $(DOCS_PDF)

## docs/clean - remove the generated documentation (build/docs and the PDF)
docs/clean:
	rm -rf $(DOCS_OUT) $(DOCS_PDF)

## agents - lists the contributor-notes targets; writes nothing
agents:
	@bash scripts/make-help.sh agents

## agents/roadmap - lists the roadmap targets; writes nothing
agents/roadmap:
	@bash scripts/make-help.sh agents/roadmap

## agents/roadmap/index - write .agents/roadmap/index.md from the ledgers beside it (check/gates/roadmap-index fails on drift)
agents/roadmap/index:
	python3 -I scripts/gates/roadmap-index.py

# ---------------------------------------------------------------------------
##@ Lease kit
## Wrappers for the shared leased node: build slots, the GPU lock, lane worktrees.

## lease - run the kit's specification, then print the node report
lease: lease/test lease/doctor

## lease/test - the lease kit's specification (no GPU, no network)
lease/test:
	python3 -I scripts/lease/test-lease.py

## lease/doctor - node, lease end, memory cap, disk, GPU contexts, lock holder, worktrees, target sizes
lease/doctor:
	bash scripts/lease/doctor --repo $(LEASE_REPO) --lock $(GPU_LOCK) --disk $(LEASE_ROOT) \
		--worktrees $(LEASE_ROOT)/worktrees --targets $(LEASE_ROOT)/targets

## lease/gpu - lists the GPU lock targets; does nothing
lease/gpu:
	@bash scripts/make-help.sh lease/gpu

## lease/gpu/run - run CMD under the GPU lock and record foreign contexts (EXCLUSIVE=1 refuses a busy GPU)
lease/gpu/run:
	bash scripts/lease/gpu --lock $(GPU_LOCK) $(if $(EXCLUSIVE),--exclusive) -- $(CMD)

## lease/card - lists the per-card GPU reservation targets; does nothing
lease/card:
	@bash scripts/make-help.sh lease/card

## lease/card/run - run CMD with a GB GiB VRAM reservation on one GPU (CARD=<n>|any, default any, over the cards nvidia-smi lists; blocks until the shares are free; the command sees CARD and BRAIN_DEVICE_FLAG)
lease/card/run:
	bash scripts/lease/card --lock-dir $(LEASE_ROOT)/locks --card $(or $(CARD),any) --gb $(GB) --wait -- $(CMD)

## lease/worktree - lists the lane worktree targets; does nothing
lease/worktree:
	@bash scripts/make-help.sh lease/worktree

## lease/worktree/add - create LEASE_LANE's worktree (branch <lane>-<date> from origin/main) and target
lease/worktree/add:
	bash scripts/lease/worktree add $(LEASE_LANE) --repo $(LEASE_REPO) \
		--worktrees $(LEASE_ROOT)/worktrees --targets $(LEASE_ROOT)/targets

## lease/worktree/list - lane worktrees of LEASE_REPO and the size of each lane target
lease/worktree/list:
	bash scripts/lease/worktree list --repo $(LEASE_REPO) \
		--worktrees $(LEASE_ROOT)/worktrees --targets $(LEASE_ROOT)/targets

## lease/worktree/remove - delete LEASE_LANE's worktree and target (the branch is kept)
lease/worktree/remove:
	bash scripts/lease/worktree remove $(LEASE_LANE) --repo $(LEASE_REPO) \
		--worktrees $(LEASE_ROOT)/worktrees --targets $(LEASE_ROOT)/targets

# ---------------------------------------------------------------------------
##@ Package and release
## The Debian package of the splinter command line, and the release flow:
## release/{patch,minor,major} bump and tag locally, release/publish is the one
## step that pushes and uploads. package and release only list.

# Read from Cargo.toml on every parse, so the sub-make after a version bump sees
# the new version.
VERSION := $(shell sed -n '/^\[workspace.package\]/,/^\[/s/^version *= *"\(.*\)"/\1/p' Cargo.toml)
# The git remote whose GitHub repository receives the release.
RELEASE_REMOTE ?= origin
RELEASE_DEB = target/debian/splinter_$(VERSION)_$(shell dpkg --print-architecture 2>/dev/null).deb
RELEASE_NOTES = target/release-notes-v$(VERSION).md

## package - lists the package targets; builds nothing
package:
	@bash scripts/make-help.sh package

## install - install this checkout's splinter from its Debian package; idempotent
##   As a user: builds the release package unless a current one exists and
##   unpacks it under PREFIX (default ~/.local), no sudo. Under `sudo make install`:
##   dpkg -i of the package already built, with nothing rebuilt (run it once as
##   yourself first). As root with no sudo (a container): builds it, then dpkg -i.
##   Then the learning factory's Harbor worker, in its own virtual environment under
##   PREFIX (default /usr/local as root, ~/.local otherwise), linked as
##   PREFIX/bin/splinter-harbor-worker.
install:
	@bash scripts/package/install-deb.sh --deb-dir target/debian --version $(VERSION) \
		--binary target/release/splinter --make "$(MAKE)" $(if $(PREFIX),--prefix "$(PREFIX)")
	@bash scripts/package/install-worker.sh \
		--prefix "$(or $(PREFIX),$(if $(filter 0,$(shell id -u)),/usr/local,$(HOME)/.local))"

## package/deb - default: package/deb/release (output in target/debian/)
package/deb: package/deb/release

## package/deb/release - Debian package of the release build of the splinter binary and its splinter-confine launcher
package/deb/release: build/crate/splinter build/crate/splinter-sandbox
	bash scripts/package/build-deb.sh

## package/deb/publish - sign the release package and attach it to the GitHub release of v<version> (created if missing; an earlier upload is replaced); needs gh, a GnuPG key and the tag on GitHub (RELEASE_REMOTE, default origin)
package/deb/publish: release/notes
	bash scripts/package/publish-deb.sh --check --version $(VERSION) --remote $(RELEASE_REMOTE)
	$(MAKE) package/deb/release
	bash scripts/package/publish-deb.sh --version $(VERSION) --remote $(RELEASE_REMOTE) --notes-file $(RELEASE_NOTES) $(RELEASE_DEB)

# The static checks a release runs before it bumps (minutes; a fresh checkout
# needs no prior build): a tag never carries a tree its gates refuse.
RELEASE_CHECKS ?= check/gates check/fmt check/clippy

## release - lists the release targets; does nothing (a release bumps, tags and publishes)
release:
	@bash scripts/make-help.sh release

# Everything a bump needs, checked before any file is touched.
_release/preflight:
	@command -v bump2version >/dev/null 2>&1 || \
		{ echo "error: bump2version not found - install it with 'pip install bump2version'"; exit 1; }
	@[ -z "$$(git status --porcelain --untracked-files=no)" ] || \
		{ echo "error: uncommitted changes (see git status); a release commit holds only the bump"; exit 1; }
	@grep -q '^## \[Unreleased\]$$' CHANGELOG.md || \
		{ echo "error: CHANGELOG.md has no '## [Unreleased]' section to release"; exit 1; }
	@awk '/^## \[Unreleased\]$$/ { on = 1; next } /^## \[/ { on = 0 } on && /^- / { found = 1 } END { exit !found }' CHANGELOG.md || \
		{ echo "error: CHANGELOG.md's '## [Unreleased]' section has no entries; there is nothing to release"; exit 1; }

## release/patch - bump the patch version, date the CHANGELOG section, commit and tag v<version> (local only; release/publish pushes)
release/patch: _release/preflight $(RELEASE_CHECKS)
	bump2version --no-commit --no-tag patch
	$(MAKE) _release/finalize

## release/minor - bump the minor version, date the CHANGELOG section, commit and tag v<version> (local only)
release/minor: _release/preflight $(RELEASE_CHECKS)
	bump2version --no-commit --no-tag minor
	$(MAKE) _release/finalize

## release/major - bump the major version, date the CHANGELOG section, commit and tag v<version> (local only)
release/major: _release/preflight $(RELEASE_CHECKS)
	bump2version --no-commit --no-tag major
	$(MAKE) _release/finalize

# A sub-make, so VERSION is the bumped one. The Unreleased entries become the
# version's section under a fresh, empty Unreleased heading; the lock follows the
# workspace version; the tag is made last, on the commit that holds all of it.
_release/finalize:
	$(CARGO) update --workspace
	sed -i 's/^## \[Unreleased\]$$/## [Unreleased]\n\n## [$(VERSION)] - '"$$(date -u +%F)"'/' CHANGELOG.md
	git commit -m "chore: release v$(VERSION)" -- .bumpversion.cfg Cargo.toml Cargo.lock CHANGELOG.md
	git tag -a "v$(VERSION)" -m "Release v$(VERSION)"

## release/notes - write the CHANGELOG section of v<version> to target/release-notes-v<version>.md (the GitHub release body)
release/notes:
	mkdir -p target
	awk -v head="## [$(VERSION)]" 'index($$0, "## [") == 1 { if (on) exit; on = index($$0, head) == 1; next } on' CHANGELOG.md >$(RELEASE_NOTES)
	@[ -s $(RELEASE_NOTES) ] || { echo "error: CHANGELOG.md has no section for $(VERSION)"; exit 1; }

## release/publish - push HEAD and the tag v<version> to RELEASE_REMOTE, then package/deb/publish
release/publish:
	git push $(RELEASE_REMOTE) HEAD "v$(VERSION)"
	$(MAKE) package/deb/publish

# ---------------------------------------------------------------------------
##@ Dependencies and tooling
## Local sven/brain checkouts, git hooks, formatting.

## deps - lists the dependency targets; does nothing
deps:
	@bash scripts/make-help.sh deps

## deps/local - build against local sven/brain checkouts (SVEN_DIR, BRAIN_DIR); writes the gitignored .cargo/config.toml
deps/local:
	bash scripts/local-config.sh $(SVEN_DIR) $(BRAIN_DIR)

## deps/lua - build the pinned Lua 5.1.5 into LUA_DIR/bin/lua from its checksummed source tarball; run tasks with --runtime-dir LUA_DIR/bin (LUA_DIR=<directory>)
deps/lua:
	test -n "$(LUA_DIR)" || { echo "deps/lua: give LUA_DIR=<directory to build into>"; exit 2; }
	bash scripts/deps/lua51.sh "$(LUA_DIR)"

## deps/lua-dialects - build the two counterfactual Lua 5.1.5 dialects (zero-index, plus-concat) with their generated manuals into LUA_DIALECTS_DIR/<name>/{bin/lua,manual,DIALECT.md} from the checksummed tarball (default target/lua-dialects, where the campaign-lua tests look; rebuilt only when the patches or the script change)
LUA_DIALECTS_DIR ?= target/lua-dialects
deps/lua-dialects:
	@if [ ! -f "$(LUA_DIALECTS_DIR)/.built" ] || [ -n "$$(find scripts/deps/lua51-dialects scripts/deps/lua51-dialects.sh -newer "$(LUA_DIALECTS_DIR)/.built")" ]; then \
		bash scripts/deps/lua51-dialects.sh "$(LUA_DIALECTS_DIR)" && touch "$(LUA_DIALECTS_DIR)/.built"; \
	fi

## deps/tlaplus - install the pinned TLA+ tools (tla2tools.jar) and a Temurin JRE (aarch64 or x86_64) into TLAPLUS_DIR, both sha256-checked; TLC runs as TLAPLUS_DIR/bin/tlc (TLAPLUS_DIR=<directory>)
deps/tlaplus:
	test -n "$(TLAPLUS_DIR)" || { echo "deps/tlaplus: give TLAPLUS_DIR=<directory to install into>"; exit 2; }
	bash scripts/deps/tlaplus.sh "$(TLAPLUS_DIR)"

## deps/lock - pin Cargo.lock to the HEADs of SVEN_DIR and BRAIN_DIR (push those commits before sharing the lock)
deps/lock:
	bash scripts/pin-lock.sh $(SVEN_DIR) $(BRAIN_DIR)

## qualify - lists the qualification targets; runs nothing
qualify:
	@bash scripts/make-help.sh qualify

## qualify/list - validate the qualification plan and list every check and mandatory ablation (runs nothing)
qualify/list:
	python3 scripts/qualify/qualify.py scripts/qualify/plan.toml --out "$${TMPDIR:-/tmp}/qualify-list" --list

## qualify/test - the qualification harness's own spec (no model, no GPU, seconds)
qualify/test:
	python3 scripts/qualify/test_qualify.py

## qualify/run - run the qualification matrix and the ablations once, recorded under OUT (OUT=<dir>, VARS="--var splinter=... --var card=..."; the evidence stays out of git)
qualify/run:
	test -n "$(OUT)" || { echo "qualify/run: give OUT=<directory for the evidence>"; exit 2; }
	python3 scripts/qualify/qualify.py scripts/qualify/plan.toml --out "$(OUT)" $(VARS)

## hooks - lists the hook targets; installs nothing
hooks:
	@bash scripts/make-help.sh hooks

## hooks/install - install the pre-commit, commit-msg and pre-push hooks (once per clone)
hooks/install:
	pre-commit install --install-hooks

## fmt - format Splinter's own sources, never a dependency's (the bare leaf: one action; `check/fmt` is its checking twin)
fmt:
	rustfmt --edition 2021 $(RUST_SOURCES)

## help - show every target as a tree, grouped by section
help:
	@bash scripts/make-help.sh

# Declared last so every generated list above is already defined.
.PHONY: schemas schemas/generate help build build/crate $(BUILD_CRATE_TARGETS) test test/crate $(TEST_CRATE_TARGETS) test/e2e test/e2e/brain-sven test/e2e/workbench test/e2e/workbench/served test/families test/methods test/online test/online/watchdog test/online/watchdog/fault test/online/watchdog/clean test/online/pinned test/online/merged test/online/bench test/online/bench/prepare test/online/tools test/online/tools/tasks test/contract test/contract/brain test/contract/brain/session test/package test/worker worker worker/install fmt \
	install package package/deb package/deb/release package/deb/publish release release/patch release/minor release/major release/notes release/publish _release/preflight _release/finalize \
	check check/fmt check/clippy check/papers check/gates check/gates/text-hygiene check/gates/spdx check/gates/lock-pushed $(GATE_TARGETS) \
	lease lease/test lease/doctor lease/gpu lease/gpu/run lease/card lease/card/run lease/worktree lease/worktree/add lease/worktree/list lease/worktree/remove \
	env env/measure \
	deps deps/local deps/lua deps/lua-dialects deps/tlaplus deps/lock \
	hooks hooks/install \
	qualify qualify/list qualify/test qualify/run \
	papers papers/pdf $(PAPER_DIRS) $(PAPER_TARGETS) $(ARXIV_TARGETS) $(ARXIV_CHECK_TARGETS) \
	samples samples/document-learning samples/document-learning/smoke samples/document-learning/learn samples/document-learning/corpus samples/generations samples/generations/anchor-200 samples/tool-syntax samples/tool-syntax/audit samples/repo-replay samples/repo-replay/audit samples/model-check samples/model-check/audit samples/model-check/report \
	docs docs/build docs/check docs/screenshots docs/pdf docs/clean _docs-publisher-pin \
	agents agents/roadmap agents/roadmap/index
