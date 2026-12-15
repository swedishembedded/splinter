<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Command reference

Generated from the command-line grammar; do not edit it. `splinter <command> --help`
prints the same text for one command. Worked examples are in the guides; this page
lists every command, argument and option.

## Global options

Every command takes these.

- `--device <DEVICE>`: Which compute the brain server may schedule: `gpu`, `gpu1`, `gpu0,gpu1`, `cpu0-7`, `vulkan`, ... in brain's grammar. Without it, every device the machine has.
- `--backend <BACKEND>`: How the hardware is driven: wgpu, vulkan, cuda or cpu. Without it brain picks, which on a CUDA host is not CUDA.
- `--vram-budget <VRAM_BUDGET>`: The VRAM, in GiB, this process was granted: every card the server budgets from is capped at it. Without it the whole card is budgeted.
- `--brain-endpoint <BRAIN_ENDPOINT>...`: A running `brain serve --openai` to request every local model from (its base URL, ending in `/v1`); repeat for more. Without one, a server is started from `--brain-bin`.
- `--brain-key-file <BRAIN_KEY_FILE>`: The file holding the endpoints' API key.
- `--brain-ca-file <FILE>`: A PEM file of certificate authorities the endpoints' https:// certificates may chain to (the `ca.pem` a fleet that serves TLS under its own authority publishes); added to the trusted roots, never in place of verification.
- `--brain-train-cards <N[,N...]>...`: With --brain-endpoint: the cards a data-parallel training run takes on each endpoint, in their order (`2,1`); one number for one endpoint trains on that many of its cards, several make one job over the endpoints, which needs --brain-train-job-secret and --brain-train-coordinator. Without it a run takes one card.
- `--brain-train-job-secret <FILE>`: The job secret the endpoints were started with (`brain serve --train-job-secret FILE`, 64 hex digits)
- `--brain-train-coordinator <HOST:PORT>`: The address the first endpoint's server binds as the job's coordinator (`brain serve --train-job-coordinator HOST:PORT`)
- `--brain-bin <BRAIN_BIN>`: The `brain` binary a server is started from (default: the first on `PATH`)
- `--cluster <MODE>`: Whether a Slurm allocation this process runs inside is used: `auto` (default) serves models on every usable node of a multi-node allocation and spreads a distributed job's ranks over them; `off` keeps everything on this machine.
- `--cluster-nodes <HOSTLIST>`: The nodes of the allocation this process may use, as a Slurm host list (`n[442,445]`); default: every node of the allocation. Naming nodes uses them even when only one is named.
- `--cluster-node-cards <NODE=CARDS>...`: `NODE=CARDS`: the node's brain server serves, and a training job's ranks there train on, only these of its cards, by index (`n80=0,1`), for a node that brings fewer cards than the others; the other nodes serve every card. Repeat for more nodes.
- `--cluster-exec-prefix <WORDS>`: The words a program started on a node runs under, split at spaces: a step starts on the node's host, so a container this process runs in is entered again there (`apptainer exec --nv IMAGE`, or a wrapper script that also sets the node's environment)
- `--cluster-rank-exec-prefix <WORDS>`: The words a distributed job's ranks are started under instead of --cluster-exec-prefix, split at spaces; `{local_rank}` in them is a rank's place on its node, the card a wrapper pins it to.
- `--slurm-srun <PATH>`: The `srun` program steps on the allocation's nodes are started with (default: the first on `PATH`)
- `--slurm-step-arg <ARG>...`: An argument every step passes to `srun` (`--mem=64G`); repeat for more.
- `--slurm-single-node-step-arg <ARG>...`: An argument a step on a single node passes to `srun` besides `--slurm-step-arg` (on an HPE Slingshot fabric, `--network=single_node_vni`, without which a single-node step has no fabric access); repeat for more.
- `--cluster-insecure-plaintext`: Serve plaintext HTTP between the allocation's nodes instead of TLS: only on a cluster network you trust, since the servers' key then crosses it readable. By default the servers serve TLS under a certificate authority made for them, whose key is discarded at once.
- `--cluster-stage-models <DIR|auto|off>`: Where brain stages the model store's entries on each node's own disk for the fleet's servers and a distributed job's brain ranks (the first process of a node copies an entry, verified; the others read the copy instead of the shared filesystem): `auto` (default) under the node-local scratch the site announces to every step (SLURM_TMPDIR, SNIC_TMP or LOCAL_SCRATCH), checked writable on every node, else not at all; an absolute directory there; `off` never. The directory must be bound into the container a step enters.
- `--config <FILE>`: The machine configuration file: connections and operator grants (default: `$XDG_CONFIG_HOME/splinter/config.yaml`, else `~/.config/splinter/config.yaml`). See `splinter config`.
- `--harbor-worker <FILE>`: The execution worker that runs a learning factory's agent attempts (default: the first `splinter-harbor-worker` on `PATH`)
- `--sven-bin <FILE>`: The `sven` executable the execution worker runs agents of that name with (default: the first on `PATH`)
- `--claude-bin <FILE>`: The `claude` executable the execution worker runs `claude-code` agents with (default: the first on `PATH`)
- `--codex-bin <FILE>`: The `codex` executable the execution worker runs `codex` agents with (default: the first on `PATH`)
- `--confine-bin <FILE>`: The `splinter-confine` launcher the execution worker's `confined` sandbox runs under (default: the first on `PATH`)
- `--gateway-host <HOST>`: The address the execution worker's model gateway listens on and its sandboxes reach it at (default: 127.0.0.1); a gateway-only network on docker needs one named.
- `--state <DIR>`: The state root (default: ~/.splinter)
- `--job-owner <NAME>`: The controller name recorded with each job this process submits and the claim it takes on one (default: this machine's host name)
- `--detach-on-interrupt`: On Ctrl-C (or SIGTERM), exit at once and leave the brain training jobs of the command running, instead of cancelling them through brain's API (`DELETE /v1/jobs/{id}`) first; running the same command again continues each job from its last saved state. A second Ctrl-C always exits at once.
- `--job-attempt-root <DIR>`: Where a submitted job's attempt directories are written (default: `jobs` under the state root)
- `--job-launcher <KIND>`: How each submitted job's workers are started: `local` runs them on this machine, `slurm` submits the job to Slurm's batch system, `slurm-step` runs every rank as a task of one step on the usable nodes of the allocation this process runs inside (default: `auto`, which is `slurm-step` inside an allocation that spans nodes and `local` otherwise)
- `--slurm-sbatch <PATH>`: The `sbatch` program a `slurm` job is submitted with; required when `--job-launcher slurm` is given.
- `--slurm-squeue <PATH>`: The `squeue` program that reports a `slurm` job's state; required when `--job-launcher slurm` is given.
- `--slurm-scancel <PATH>`: The `scancel` program that stops a `slurm` job; required when `--job-launcher slurm` is given.
- `--slurm-arg <ARG>...`: An argument every `slurm` submission passes to `sbatch` before the script (for example `--partition=debug`); repeat for more.
- `--models-dir <DIR>`: brain's model store, where `local:<org>/<model>` names a checkpoint (default: the store `brain pull` fills)
- `--policy-base <CHECKPOINT>`: The checkpoint the policy trains and `policy:default` serves: a path, or a name in the model store (default: Qwen/Qwen3-0.6B)
- `--assistant-model <REF>`: The model that plans a learning run, writes its tasks, teaches what the policy cannot answer and judges, when the command names none for a role (default: the strongest chat model in the model store that fits a card, else the policy)
- `--judge-model <REF>`: The model that judges answers in place of the assistant, so the judge is another model than the one that wrote what it grades.
- `--front-door-model <REF>`: The model that reads a sentence (`splinter "learn ..."`) in place of the assistant.
- `--min-calibration-controls <N>`: The fewest controls a judge is measured on before its verdicts count [default: 16]
- `--docker <PATH>`: A docker client: with --workspace-image, a project's commands run in a container with no network.
- `--workspace-image <IMAGE>`: The image, pinned by digest (`name@sha256:...`), a project's commands run in under --docker.
- `--workspace-scratch <DIR>`: Where trees are laid out for repository tasks (default: under the state root)
- `--cargo-home <DIR>`: A cargo home the commands of a Cargo project build offline from.
- `--bf16-base`: Hold the frozen base the policy trains at bf16, half the bytes of fp32: what a 7B base needs to train on one 24 GiB card. A fact about this machine, so it applies to every command that trains, a sentence's run included.
- `--gpu-contexts <N>`: The foreign GPU contexts that existed when this command started, as the GPU lease counted them; recorded with the run.
- `--json`: Print machine-readable JSON on stdout instead of text.
- `--yaml`: Print machine-readable YAML on stdout instead of text: the same value, with the same field names, that --json prints.
- `-v, --verbose`: Report more as work goes (each stage's full summary)
- `--allow-remote`: Permit models reached over the network (remote:...); without it every model runs locally.
- `--policy-context-tokens <TOKENS>`: Limit the policy model's context to this many tokens (default: the largest its checkpoint supports); for a policy too large for the card at that size. Another model is limited by its reference, `local:<checkpoint>@<tokens>`.
- `--remote-concurrency <N>`: How many requests to a model reached over an API may be in flight at once [default: 4]
- `--concurrent-stages <N>`: How many stages of a factory run may run at once; 1 runs them one at a time, in plan order [default: 3]
- `--brain-adapter-manifest <FILE>`: The release manifest the brain endpoints follow (`brain serve --adapter-manifest FILE`): an adapter they do not list, such as a release candidate, is offered by publishing it there and waited for. A manifest offers one adapter at a time.
- `--brain-adapter-dir <DIR>`: The adapter directory the brain endpoints serve (`brain serve --serve-adapters DIR`): an adapter they do not list is offered by writing it there and waited for. Every adapter written there is a model of its own, so a champion and its candidate are served at once, as an examination of the pair needs.
- `--brain-eval-endpoint <URL>...`: A brain server, apart from --brain-endpoint, that an online run's watchdog evaluates its versions on (its base URL, ending in `/v1`); repeat for more. Each serves the base with `--training` and reaches the same artifact store, and is reached with --brain-key-file's key: a version under comparison is served there from the store, and the comparison's tasks are spread over them. Without one, evaluations run on the learner's server.
- `--brain-artifact-store <DIR>`: The artifact store the brain endpoints train through (`brain serve --training --artifact-store DIR`): a directory both they and this machine reach, in which datasets are published, named by their BLAKE3 digest, and trained adapters are found. With endpoints, a supervised or policy-gradient training run is a job of the service and needs it.
- `--attempt-concurrency <N>`: How many attempts are asked of the brain server at once, in all (set to its --max-batch) [default: 16 per endpoint]
- `--solve-deadline <SECONDS>`: How many seconds one task's solve may take on the wall clock [default: 300]
- `--test-output-cap <BYTES>`: Bytes kept of each output stream of a test run [default: 1048576]
- `--allow-unconfined-workspace`: Let a project's commands (the solver's shell, the test runs) see the whole filesystem where the kernel cannot confine them to their tree. Without it such a run is refused; the environment record says when it was allowed.
- `--allow-workspace-network`: Let a project's commands (the solver's shell, the test runs) use the network. Without it they cannot connect anywhere, a model server on the loopback included; the environment record says when it was allowed.
- `--workspace-max-processes <N>`: Bound the processes and threads one project command may start. Part of the environment record, so tasks generated without it name a different environment.
- `--workspace-env <NAME=VALUE>...`: A variable every project command runs with (for example `PYTHONDONTWRITEBYTECODE=1`, so a Python project leaves no bytecode caches in the tree the solver reads); repeat for more. Part of the environment record, so tasks generated with it name a different environment than tasks generated without it.
- `--workspace-memory-gib <GIB>`: Bound the address space of each process of a project command, in GiB (32 when not given). A command that maps more fails to allocate. Part of the environment record, so tasks generated with a bound name a different environment from those without.
- `--workspace-tree-memory-gib <GIB>`: Bound the memory the processes of one project command hold together, in GiB (24 when not given); 0 names no bound, which offers the environment of the tasks stored before the bound existed (they are refused otherwise). Part of the environment record.
- `--runtime-dir <DIR>...`: A directory searched before the system's for the interpreters code runs in (`lua` is Lua 5.1 and no other: `make deps/lua` builds the pinned one); repeat for more.
- `--temperature <T>`: The sampling temperature, 0 to 2, asked of a model reached through sven's providers (the provider's own default when not given). The same flag sets the pass@k sampling of a verb that measures it; when given twice, the last wins.
- `--top-p <P>`: Nucleus sampling (`top_p`, above 0 up to 1) asked of a model reached through sven's providers; the server's own default when not given.
- `--top-k <K>`: Sampling among the K most likely tokens (`top_k`) asked of a model reached through sven's providers; the server's own default when not given.
- `--sampling-seed <SEED>`: The seed every request of a model reached through sven's providers carries, so that a sampled attempt is reproducible; recorded with the attempt. The server draws its own when not given.
- `--thinking`: Let a model reason before it answers (the request says so); without it a brain server, or an OpenAI-compatible server on this machine or a private network, is asked for no reasoning block. Covers every model the run calls, whatever its role, except where a connection's own `thinking` says otherwise. Another OpenAI-compatible server, a host of the local network addressed by name included, is sent the control only when the connection states `thinking` or this flag is given; OpenAI's own API and Anthropic connections are not controlled. Recorded with the attempt and in the run's pinned connections.
- `--thinking-budget <N>`: With --thinking: the most tokens the model may think in one response; the server closes the thought there and the model goes on to its answer. Recorded with the attempt. Unbounded when not given.
- `--coding-prompt <ID>`: The coding-agent system prompt a solver of a repository works under: `coding-agent-1` or `coding-agent-2`. The registered protocol's prompt when not given; the prompt's id and digest are recorded with each attempt.

## Commands

- [splinter corrections](#splinter-corrections) - Continue the attempts that failed or got stuck of an existing experience set with a teacher, from the state the student actually reached, and keep the continuations the task's own hidden checks verify as an experience set a dataset can be built from
- [splinter ask](#splinter-ask) - Answer a question with a model, closed-book unless --open-book
- [splinter status](#splinter-status) - Show the policy in use, recent runs and what the stores hold
- [splinter init](#splinter-init) - Write an empty project into a directory, or with --template a template, a task repository that works as written
- [splinter templates](#splinter-templates) - List the templates `init` writes
- [splinter capability](#splinter-capability) - What a model should learn
  - [splinter capability list](#splinter-capability-list) - List the project's capabilities (capabilities/NAME.yaml), each read and checked
  - [splinter capability show](#splinter-capability-show) - Show a capability as it is read
  - [splinter capability status](#splinter-capability-status) - Where capabilities stand, judged by the project's evaluations and never by a training loss
  - [splinter capability evaluate](#splinter-capability-evaluate) - Evaluate a candidate on the capability's collections (held out, transfer, retention, negative control, efficiency, baseline
- [splinter operator-sdk](#splinter-operator-sdk) - Print the operator SDK Splinter puts on every operator's import path (`import splinter_operator`), or write it into a directory, to run or test an operator outside Splinter
- [splinter workflows](#splinter-workflows) - List the standard workflows a recipe instantiates as `std:NAME@VERSION`
- [splinter validate](#splinter-validate) - Check a factory recipe and everything it names, reporting every problem at once
- [splinter plan](#splinter-plan) - Show the graph of stages a factory recipe runs and the work each does
- [splinter loop](#splinter-loop) - A loop of generations (a `splinter.lineage/v1` file) written once, run generation after generation until its stop rule says
  - [splinter loop plan](#splinter-loop-plan) - Print the recipe the lineage is after this many more generations, as each generation's run is given it
  - [splinter loop run](#splinter-loop-run) - Run generation after generation into DIR/gN, each a fork of the one before (the first of --from), until the lineage's stop rule says
- [splinter study](#splinter-study) - A study
  - [splinter study plan](#splinter-study-plan) - List a study's cells with the parameters each sets, and check each cell's recipe and everything it names
  - [splinter study run](#splinter-study-run) - Run every cell of a study (or those named) into DIR/CELL, in the study's order, each a fork of the cells already run so that what they share is computed once
- [splinter generate](#splinter-generate) - Write a factory collection's task directories with the command its file names (the task repository's own compiler)
- [splinter run](#splinter-run) - Run a factory recipe into a run directory, each stage reused when its product is already committed
- [splinter resume](#splinter-resume) - Continue a factory run from what it recorded
- [splinter cancel](#splinter-cancel) - Ask a running factory run to stop, killing the attempts it runs
- [splinter inspect](#splinter-inspect) - Show a factory run's products and reports, or open its trials
- [splinter view](#splinter-view) - Open a factory run in the browser
- [splinter tui](#splinter-tui) - Open the terminal workbench on the project's runs (the run directories below the working directory), or on one run
- [splinter repl](#splinter-repl) - Read sentences until the input ends, each handled as `splinter "<sentence>"`
- [splinter fork](#splinter-fork) - Start a factory run on a changed recipe, reusing the products of one or more earlier runs that the change leaves unchanged
- [splinter observe](#splinter-observe) - Read a factory run's generational state from its records alone
- [splinter probe](#splinter-probe) - Turn one knob a factory run's recipe declares (`knobs:`) to another value, run the recipe so changed as a fork of the run, and report whether the state variable the knob says it moves did, and whether held-out capability followed, with intervals
- [splinter derive](#splinter-derive) - Derive from a run's trials through the factory's own mechanisms, leaving the trials and their run as they are
  - [splinter derive exclude](#splinter-derive-exclude) - Exclude a trial from every later dataset that reads the project's review file (`reviews
  - [splinter derive approve](#splinter-derive-approve) - Approve a trial in the project's review file
  - [splinter derive corrections](#splinter-derive-corrections) - Continue chosen failed trials from where they went wrong, in a fork of their run
- [splinter trajectories](#splinter-trajectories) - Refine a run's recorded trajectories message by message in the working directory's project
  - [splinter trajectories list](#splinter-trajectories-list) - Every recorded trajectory of the project's runs, one per trial of a committed attempt stage
  - [splinter trajectories annotate](#splinter-trajectories-annotate) - Set messages of a trial's trajectory to a disposition (supervise, context-only, omit, restore), appended to the project's annotation file (`annotations/messages.jsonl`)
  - [splinter trajectories note](#splinter-trajectories-note) - Write a note about messages of a trial's trajectory
  - [splinter trajectories annotations](#splinter-trajectories-annotations) - A trial's trajectory's annotations
  - [splinter trajectories commit](#splinter-trajectories-commit) - Commit a trial's trajectory's dispositions, with messages replaced or added, as a derived trajectory (`trajectories/HEX.json`)
  - [splinter trajectories show](#splinter-trajectories-show) - Show a derived trajectory
  - [splinter trajectories preview](#splinter-trajectories-preview) - Project a trial's trajectory (as recorded, its draft, or a derived one) as the dataset build projects it
  - [splinter trajectories validate](#splinter-trajectories-validate) - The validation of a preview alone
  - [splinter trajectories replay](#splinter-trajectories-replay) - Replay a derived trajectory in a fork of its trial's run
  - [splinter trajectories branch](#splinter-trajectories-branch) - Branch a trial's trajectory at a message
  - [splinter trajectories transform](#splinter-trajectories-transform) - Transform a trial's trajectory into a counterfactual, then run it
  - [splinter trajectories correct](#splinter-trajectories-correct) - Generate a correction at a failed step of a failed trial
  - [splinter trajectories counterfactuals](#splinter-trajectories-counterfactuals) - A trial's counterfactuals
  - [splinter trajectories compare](#splinter-trajectories-compare) - A counterfactual beside its source
  - [splinter trajectories choose](#splinter-trajectories-choose) - Choose which side of a counterfactual trains
  - [splinter trajectories propose](#splinter-trajectories-propose) - Ask a model which counterfactuals would make one trial's trajectory a better example
  - [splinter trajectories proposals](#splinter-trajectories-proposals) - The project's counterfactual proposals (of one trial when named), each transformation with the counterfactual made when it was accepted
  - [splinter trajectories accept](#splinter-trajectories-accept) - Accept a proposal, or one transformation of it
  - [splinter trajectories batch](#splinter-trajectories-batch) - Counterfactuals over every trajectory of the project's runs that a filter keeps
- [splinter curation](#splinter-curation) - Grade and curate the working directory's project's recorded trajectories
  - [splinter curation grade](#splinter-curation-grade) - Grade trajectories under a grading policy (`policies/NAME.yaml`)
  - [splinter curation person-grade](#splinter-curation-person-grade) - Record a person's grade of a trajectory, kept apart from the model's
  - [splinter curation grades](#splinter-curation-grades) - Every grade of the project, of one trace when given
  - [splinter curation disagreements](#splinter-curation-disagreements) - Where a person's and the model's latest grades under a grading policy disagree beyond its tolerance
  - [splinter curation example](#splinter-curation-example) - Keep a person's review of a trajectory (its latest approval or rejection and its messages' dispositions) as a curation example
  - [splinter curation examples](#splinter-curation-examples) - Every curation example of the project
  - [splinter curation check](#splinter-curation-check) - Check a grading or curation policy file, every problem named
  - [splinter curation propose](#splinter-curation-propose) - Propose a decision for each selected trajectory by the curation policy's decision model
  - [splinter curation calibrate](#splinter-curation-calibrate) - Calibrate a curation policy's decision model on a labelled collection none of its examples come from
  - [splinter curation queue](#splinter-curation-queue) - The review queue of a curation policy, by group
  - [splinter curation accept](#splinter-curation-accept) - Accept a proposal, written through the review and annotation files
  - [splinter curation reject](#splinter-curation-reject) - Reject a proposal
  - [splinter curation change](#splinter-curation-change) - Change a proposal
  - [splinter curation dataset](#splinter-curation-dataset) - Project a policy's reviewed examples into chat records that train a separate decision model through brain (`dataset.import`, then `model.train`)
  - [splinter curation compare](#splinter-curation-compare) - Hold a candidate decision model's calibration to a policy's criteria beside the current model's
  - [splinter curation train-decision-model](#splinter-curation-train-decision-model) - Train a decision model for a curation policy from its examples, without a recipe written by hand
  - [splinter curation release-decision-model](#splinter-curation-release-decision-model) - Release a trained decision model as its policy's decision model
  - [splinter curation decision-models](#splinter-curation-decision-models) - The decision models a curation policy was released with, in order
- [splinter query](#splinter-query) - Read factory runs as typed, paginated data
  - [splinter query project](#splinter-query-project) - The project in a directory (default
  - [splinter query runs](#splinter-query-runs) - The run directories under the given roots (default
  - [splinter query stages](#splinter-query-stages) - A run's stages
  - [splinter query trials](#splinter-query-trials) - An attempt stage's trials, by page, filtered
  - [splinter query trial](#splinter-query-trial) - One trial with its trace read into steps
  - [splinter query records](#splinter-query-records) - A dataset stage's records, by page, each with the trial, slot and trace it was made from and which messages it supervises
  - [splinter query progress](#splinter-query-progress) - A training stage's progress
  - [splinter query evaluations](#splinter-query-evaluations) - A run's evaluations
  - [splinter query compare](#splinter-query-compare) - Two or more runs compared evaluation by evaluation
  - [splinter query compute](#splinter-query-compute) - Where a run ran, as its records say
  - [splinter query costs](#splinter-query-costs) - What each candidate of a run cost
  - [splinter query loop](#splinter-query-loop) - A loop's generations (`splinter loop run --out DIR`)
  - [splinter query study](#splinter-query-study) - A study's arms (`splinter study run STUDY --out DIR`) in its order
  - [splinter query probe](#splinter-query-probe) - A probe's result (`splinter probe RUN --out DIR`), read again from its run and the run it forked
  - [splinter query view](#splinter-query-view) - The project's saved views (views/NAME.yaml, `splinter.view/v1`)
    - [splinter query view list](#splinter-query-view-list) - Every saved view of the project, each with why it does not load when it does not
    - [splinter query view show](#splinter-query-view-show) - One saved view, as saved
    - [splinter query view run](#splinter-query-view-run) - The rows a saved view lists, by page
    - [splinter query view save](#splinter-query-view-save) - Check a view and save it as views/NAME.yaml, whole or not at all, replacing one of that name
  - [splinter query events](#splinter-query-events) - A run's event log from a line on
- [splinter report](#splinter-report) - Print a factory run's report
- [splinter export](#splinter-export) - Write a factory run's products as a portable bundle
- [splinter index](#splinter-index) - File a factory run's trials in the experience database (an optional index across runs
- [splinter play](#splinter-play) - Play one session of a factory run's interactive pass on this terminal
- [splinter attempts](#splinter-attempts) - The attempts running now
  - [splinter attempts live](#splinter-attempts-live) - The attempts running now in the given runs (else every run of the project), as their worker recorded them
  - [splinter attempts follow](#splinter-attempts-follow) - Follow one running attempt's session until its run ends
  - [splinter attempts correct](#splinter-attempts-correct) - Send a correction to one running attempt
  - [splinter attempts attach](#splinter-attempts-attach) - Hand this terminal to one running attempt's session in sven's full-screen interface (`sven attach --tui`)
- [splinter doctor](#splinter-doctor) - Check that a run can start here
- [splinter serve](#splinter-serve) - Start the brain servers (one per usable node of a multi-node allocation, else one here), print where they are and keep them until interrupted
- [splinter baseline](#splinter-baseline) - Print the `baseline-v1` record of what a registered run runs on
- [splinter source](#splinter-source) - Capture and inspect sources
  - [splinter source add](#splinter-source-add) - Capture a file (a document), a directory (a repository) or cmd:COMMAND
  - [splinter source list](#splinter-source-list) - List the stored sources
  - [splinter source show](#splinter-source-show) - Show one stored source
- [splinter env](#splinter-env) - Compile a learning objective into validated, versioned training environments
  - [splinter env classify](#splinter-env-classify) - Say how each skill of an objective could be verified (an objective check, a proxy, a calibrated judge or human evidence), with the reasons and the plugin that would build it
  - [splinter env plugins](#splinter-env-plugins) - List the environment plugins, their difficulty knobs and what each verifies by
  - [splinter env compile](#splinter-env-compile) - Compile an objective into environments
  - [splinter env list](#splinter-env-list) - List the environments in a store with their status
  - [splinter env show](#splinter-env-show) - Show one environment's admission report
  - [splinter env export](#splinter-env-export) - Write an environment's stored instances of one split as Harbor task folders, one directory each under --out, for a run that needs them on disk (`make env/measure`)
  - [splinter env band](#splinter-env-band) - Record a base policy's measured pass rate on an environment's dev instances and judge it
- [splinter objects](#splinter-objects) - Knowledge objects (rules, thresholds, deadlines, exceptions, facts, procedure steps) a model proposes from documents, admitted by code
  - [splinter objects propose](#splinter-objects-propose) - Ask a model for the typed objects each document of a directory states, one document at a time in date order
- [splinter experiment](#splinter-experiment) - Check an experiment plan
  - [splinter experiment check](#splinter-experiment-check) - Validate a plan against the catalog of families and show its schedule
- [splinter absorb](#splinter-absorb) - Learn from the sessions you held with an agent
- [splinter consolidate](#splinter-consolidate) - Take the generation the policy is in into the weights
- [splinter improve](#splinter-improve) - Choose how to improve an agent on a target capability from what each way was measured to do, net of what it costs
- [splinter session](#splinter-session) - Take in recorded agent sessions
  - [splinter session add](#splinter-session-add) - Take recorded agent sessions in as sources
  - [splinter session list](#splinter-session-list) - List the stored sessions
- [splinter withdraw](#splinter-withdraw) - Take back what was taken in
  - [splinter withdraw grant](#splinter-withdraw-grant) - Withdraw every session taken in under a grant
  - [splinter withdraw session](#splinter-withdraw-session) - Withdraw one session file, named by its path or, when the file is gone, by the sha256:
  - [splinter withdraw source](#splinter-withdraw-source) - Withdraw one stored source (a document, a repository, a command's capture or a session)
  - [splinter withdraw list](#splinter-withdraw-list) - List every withdrawal on record
  - [splinter withdraw erase](#splinter-withdraw-erase) - Erase what every withdrawal covers
  - [splinter withdraw affected](#splinter-withdraw-affected) - List every dataset, candidate and release made from the data a grant, a session file or a source covers, whether it is withdrawn or not
    - [splinter withdraw affected grant](#splinter-withdraw-affected-grant) - Everything taken in under a grant
    - [splinter withdraw affected session](#splinter-withdraw-affected-session) - One session file, by its path or the sha256:
    - [splinter withdraw affected source](#splinter-withdraw-affected-source) - One stored source
- [splinter tenancy](#splinter-tenancy) - Whose data this state root takes in
  - [splinter tenancy show](#splinter-tenancy-show) - Show the rule this state root takes data in under
  - [splinter tenancy tenant](#splinter-tenancy-tenant) - Make this state root one tenant's
  - [splinter tenancy shared](#splinter-tenancy-shared) - Make this state root the shared one
- [splinter claims](#splinter-claims) - What a person taught in sessions
  - [splinter claims extract](#splinter-claims-extract) - Have a model propose the claims each stored session teaches
  - [splinter claims gate](#splinter-claims-gate) - Rule on a claim set
  - [splinter claims forget](#splinter-claims-forget) - Forget a live claim
  - [splinter claims list](#splinter-claims-list) - List the stored claim sets
  - [splinter claims show](#splinter-claims-show) - Show a claim set
  - [splinter claims ledger](#splinter-claims-ledger) - Show the ledger
- [splinter tasks](#splinter-tasks) - Generate and inspect task sets
  - [splinter tasks new](#splinter-tasks-new) - Write a new task of the project, without a recipe
  - [splinter tasks validate](#splinter-tasks-validate) - Check a project's tasks before an agent attempts them
  - [splinter tasks run](#splinter-tasks-run) - Run chosen tasks of the project without writing a recipe
  - [splinter tasks import](#splinter-tasks-import) - Propose tasks to the project from Harbor task folders, task manifests or directories holding them, or from the committed product of a run's generator stage (a repository's history made into tasks, practice written from documents or sessions, variants of a task)
  - [splinter tasks proposals](#splinter-tasks-proposals) - List the tasks proposed to the project and waiting for a decision (with --all, also those admitted or rejected), each with its copy to inspect
  - [splinter tasks admit](#splinter-tasks-admit) - Admit a proposed task into a collection
  - [splinter tasks reject](#splinter-tasks-reject) - Reject a proposed task, with the reason, recorded in the project's records/task-proposal-decisions.jsonl
  - [splinter tasks vary](#splinter-tasks-vary) - Generate variants of a task
  - [splinter tasks history](#splinter-tasks-history) - Read tasks from a repository's history
  - [splinter tasks variants](#splinter-tasks-variants) - Write differently worded questions about each task of a task set, into a task set of their own
  - [splinter tasks combine](#splinter-tasks-combine) - Make harder tasks of the admitted single-fault tasks of a task set
  - [splinter tasks drills](#splinter-tasks-drills) - Make comprehension drills from a repository's clean snapshot
  - [splinter tasks pick](#splinter-tasks-pick) - Divide the union of task sets into a picked set and the rest, by a stable hash of the seed and the task's family (the practice exam's ranking)
  - [splinter tasks check-requests](#splinter-tasks-check-requests) - Drop the tasks whose request does not state the contract their hidden check enforces (a returned value or a raised error that no failing test's title speaks of, so the request cannot lead to the fix)
  - [splinter tasks harbor](#splinter-tasks-harbor) - Harbor tasks
    - [splinter tasks harbor discover](#splinter-tasks-harbor-discover) - List the Harbor tasks under a directory and whether each can be imported, at the revision of the checkout it is in
    - [splinter tasks harbor import](#splinter-tasks-harbor-import) - Import Harbor tasks (each a task directory) as workspace tasks in one task set
    - [splinter tasks harbor export](#splinter-tasks-harbor-export) - Write the workspace tasks of a task set as Harbor tasks, one directory each under --out, with everything needed to import them back exactly
    - [splinter tasks harbor episodes](#splinter-tasks-harbor-episodes) - Run a directory of practice task folders (or one folder) as episodes
  - [splinter tasks list](#splinter-tasks-list) - List the stored task sets
  - [splinter tasks show](#splinter-tasks-show) - Show a task set's tasks, or one task
- [splinter verify](#splinter-verify) - Check a factory run
- [splinter critique](#splinter-critique) - Critique the failed experiences of a set and retry them with it
- [splinter judge](#splinter-judge) - Measure a judge against labelled experiences
  - [splinter judge calibrate](#splinter-judge-calibrate) - Measure a judge on labelled experiences and keep the calibration `verify --judge` gates its verdicts by
  - [splinter judge measure](#splinter-judge-measure) - Measure a judge on the controls a task set's own references give
- [splinter experiences](#splinter-experiences) - Inspect experience sets and experiences
  - [splinter experiences list](#splinter-experiences-list) - List the stored experience sets
  - [splinter experiences show](#splinter-experiences-show) - Show an experience set, or one experience with its annotations
  - [splinter experiences replay](#splinter-experiences-replay) - Run an experience's code calls again in the environment it records (or every experience of a set) and compare each result with the one it observed
  - [splinter experiences ingest-harbor](#splinter-experiences-ingest-harbor) - Read the trials Harbor left for imported tasks (each a trial directory with result.json and agent/trajectory.json in ATIF) as experiences carrying Harbor's own verdict
  - [splinter experiences ingest-sessions](#splinter-experiences-ingest-sessions) - Take a developer's recorded sven sessions in as experiences to learn from
  - [splinter experiences ingest-bench](#splinter-experiences-ingest-bench) - Admit the trials of exports written by `bench export` as experiences
  - [splinter experiences diagnose](#splinter-experiences-diagnose) - Why each failed trial of bench exports failed
  - [splinter experiences capabilities](#splinter-experiences-capabilities) - A policy's competence per capability of the examiner's taxonomy, from bench exports or practice runs
  - [splinter experiences import](#splinter-experiences-import) - Import experience sets, with their experiences' annotations and trial register, from another state root
  - [splinter experiences ingest-hf](#splinter-experiences-ingest-hf) - Ingest a bundle `publish` wrote, at a pinned revision of its Hugging Face dataset repository
  - [splinter experiences compare](#splinter-experiences-compare) - Compare two experience sets of the same tasks
  - [splinter experiences compare-arms](#splinter-experiences-compare-arms) - Compare graded trials of several arms (Harbor jobs or trials files) with a reference arm
- [splinter dataset](#splinter-dataset) - Build datasets from experience sets, and export them
  - [splinter dataset conversations](#splinter-dataset-conversations) - Build a policy-gradient dataset from graded conversations with a counterpart (a client, a student)
  - [splinter dataset decision-fixtures](#splinter-dataset-decision-fixtures) - Write labelled decision fixtures (one example per labelled choice question) from the run records of an ablation benchmark output directory, split by task family and seed so that no task is in two splits
  - [splinter dataset check](#splinter-dataset-check) - Have the trainer read a stored dataset before any device is claimed
  - [splinter dataset train](#splinter-dataset-train) - Train a candidate on a dataset stage of a run, without writing a recipe
  - [splinter dataset verify-speech](#splinter-dataset-verify-speech) - Hear every recording of an audio dataset (a Hugging Face audio folder's metadata.jsonl) through a recogniser and check it says its transcript
  - [splinter dataset spec](#splinter-dataset-spec) - Dataset specifications
    - [splinter dataset spec check](#splinter-dataset-spec-check) - Check a specification on its own
    - [splinter dataset spec preview](#splinter-dataset-spec-preview) - Show what a build would make, through the dataset projection
    - [splinter dataset spec build](#splinter-dataset-spec-build) - Build an immutable snapshot under datasets/snapshots/
  - [splinter dataset snapshot](#splinter-dataset-snapshot) - The project's dataset snapshots
    - [splinter dataset snapshot list](#splinter-dataset-snapshot-list) - Every snapshot, oldest first, each verified against its files
    - [splinter dataset snapshot show](#splinter-dataset-snapshot-show) - One snapshot
    - [splinter dataset snapshot export](#splinter-dataset-snapshot-export) - Write a snapshot into a new or empty directory
    - [splinter dataset snapshot train](#splinter-dataset-snapshot-train) - Train a candidate on a snapshot without writing a recipe
  - [splinter dataset export](#splinter-dataset-export) - Copy a dataset and its manifest into a directory
- [splinter goal](#splinter-goal) - Goal-directed learning
  - [splinter goal admit](#splinter-goal-admit) - Admit documents into a selection of learning material
- [splinter release](#splinter-release) - The releases and the aliases pointing at them (a factory run's `promotion` stage makes a release)
  - [splinter release list](#splinter-release-list) - List the releases and the aliases pointing at them
  - [splinter release export](#splinter-release-export) - Write a release as a directory plain brain serves without Splinter
  - [splinter release admit](#splinter-release-admit) - Take a learning-factory run's release into the release store
  - [splinter release delete-artifact](#splinter-release-delete-artifact) - Delete the artifact (adapter or checkpoint) of a release trained on withdrawn data, as `release list` flags it
  - [splinter release merge](#splinter-release-merge) - Fold an adapter release into its base through brain's merge job
- [splinter rollback](#splinter-rollback) - Point an alias back at an earlier release
- [splinter eval](#splinter-eval) - Evaluate a factory run's candidates under another plan into a new run (`RUN --plan PLAN --out DIR`)
  - [splinter eval matrix](#splinter-eval-matrix) - The continual-learning results matrix of a lineage
- [splinter exam](#splinter-exam) - Put a candidate and the policy it continues to its held-out tasks and have a calibrated judge compare them
- [splinter select](#splinter-select) - Choose the step of a run kept with its evaluations by what each writes on the dev suite
- [splinter exam-report](#splinter-exam-report) - Analyses done after an exam from what its report kept
  - [splinter exam-report labels-export](#splinter-exam-report-labels-export) - Write a blind, stratified, shuffled sample of the exam's answers for a person to label right or wrong, and the key that says which arm gave each and what the judge said
  - [splinter exam-report labels-import](#splinter-exam-report-labels-import) - What a person's labels say of the judge
  - [splinter exam-report memorisation](#splinter-exam-report-memorisation) - How much of each arm's answers is the text the candidate was trained to produce again
- [splinter exam-set](#splinter-exam-set) - Make and show frozen exams
  - [splinter exam-set create](#splinter-exam-set-create) - Capture the sources, reserve families of them, write the exam from that text alone and freeze it
  - [splinter exam-set power](#splinter-exam-set-power) - Simulate the planned paired test to size an exam before it is paid for
  - [splinter exam-set show](#splinter-exam-set-show) - Show a frozen exam
- [splinter runs](#splinter-runs) - List, inspect and cancel runs
  - [splinter runs list](#splinter-runs-list) - List the recorded runs
  - [splinter runs show](#splinter-runs-show) - Show one run's record
  - [splinter runs cancel](#splinter-runs-cancel) - Ask a run in progress to stop
- [splinter jobs](#splinter-jobs) - Submit work that runs outside this process, list it, reconcile it after a restart, retry a failed attempt, show one job or cancel one
  - [splinter jobs submit](#splinter-jobs-submit) - Submit a program as one job and return as soon as its workers are started and detached
  - [splinter jobs list](#splinter-jobs-list) - List the submitted jobs and the state each was last seen in
  - [splinter jobs reconcile](#splinter-jobs-reconcile) - Ask each unfinished job's launcher what became of it and record the answer
  - [splinter jobs retry](#splinter-jobs-retry) - Start the next attempt of every job whose last attempt failed and whose retry policy allows another
  - [splinter jobs show](#splinter-jobs-show) - Show one job, its state and the specification it runs
  - [splinter jobs run-served](#splinter-jobs-run-served) - Run one `brain/train` action (`speech_sft`, `full_train`, `train`, ...) on the brain servers as one job
  - [splinter jobs cancel](#splinter-jobs-cancel) - Stop a job's workers and record it cancelled
- [splinter project](#splinter-project) - The project in the working directory (a task repository, with what its `splinter.yaml` pins)
  - [splinter project status](#splinter-project-status) - Every run under the project's run roots, read without writing to it
  - [splinter project recover](#splinter-project-recover) - Reconcile the jobs, then restart the controller of every `resumable` run once, and list every run that needs a person
  - [splinter project serve](#splinter-project-serve) - Serve the project read-only over HTTP until interrupted
- [splinter state](#splinter-state) - Show, maintain, verify, repair, archive and restore the state
  - [splinter state status](#splinter-state-status) - What the experience database holds, as files
  - [splinter state maintain](#splinter-state-maintain) - Merge small files, index what is not indexed and retire finished writers
  - [splinter state unpin](#splinter-state-unpin) - Let go of a snapshot a dataset (or another holder) keeps alive, named as `state status` lists it, so its files can be collected
  - [splinter state verify](#splinter-state-verify) - Check the database and every file it tracks, and report each one that is missing or damaged
  - [splinter state repair](#splinter-state-repair) - Recover what verify finds
  - [splinter state archive](#splinter-state-archive) - Pack the database and the files it tracks into one archive
  - [splinter state pack](#splinter-state-pack) - Rewrite the experience database into the packed layout
  - [splinter state restore](#splinter-state-restore) - Unpack an archive (and the archives an incremental one was made after) into an empty state root, verifying everything first
- [splinter lineage](#splinter-lineage) - Trace any artifact up to where it came from (down to source bytes) and down to everything that came from it
- [splinter publish](#splinter-publish) - Publish experience sets, datasets, candidates and signed aggregate verdicts as one tagged, immutable revision of a private Hugging Face dataset repository
  - [splinter publish model](#splinter-publish-model) - Publish a release to a Hugging Face model repository
- [splinter config](#splinter-config) - Read and change this machine's settings (connections and operator grants), one validated file
  - [splinter config show](#splinter-config-show) - Print the file's path and its effective content
  - [splinter config get](#splinter-config-get) - Print one value
  - [splinter config set](#splinter-config-set) - Set one value, given as YAML (`set connections.hosted.token file:/etc/splinter/hosted.key`, `set connections.brain '{protocol
  - [splinter config reset](#splinter-config-reset) - Remove one value, or with --all return the file to the empty default
  - [splinter config schema](#splinter-config-schema) - Print the JSON Schema of the file
  - [splinter config path](#splinter-config-path) - Print the file's path
  - [splinter config import](#splinter-config-import) - Move the settings of the older `connections.yaml` and `operators.yaml` beside the file into it, then remove them

## splinter

A learning agent with its own model. Tell it what to learn - a document, a repository, a command's output - and it generates tasks from it, solves and verifies them, trains a candidate on what passed, and releases it only if it measurably improves without forgetting. With no command, a REPL on the current policy: each line is handled exactly like `splinter "<line>"`.

```text
splinter [OPTIONS] [SENTENCE] [COMMAND]
```

Arguments:

- `<SENTENCE>`: A sentence, classified by the policy into one of the commands below; an unclear or unconfident reading is asked back, never run.

Subcommands:

- [`corrections`](#splinter-corrections) - Continue the attempts that failed or got stuck of an existing experience set with a teacher, from the state the student actually reached, and keep the continuations the task's own hidden checks verify as an experience set a dataset can be built from
- [`ask`](#splinter-ask) - Answer a question with a model, closed-book unless --open-book
- [`status`](#splinter-status) - Show the policy in use, recent runs and what the stores hold
- [`init`](#splinter-init) - Write an empty project into a directory, or with --template a template, a task repository that works as written
- [`templates`](#splinter-templates) - List the templates `init` writes
- [`capability`](#splinter-capability) - What a model should learn
- [`operator-sdk`](#splinter-operator-sdk) - Print the operator SDK Splinter puts on every operator's import path (`import splinter_operator`), or write it into a directory, to run or test an operator outside Splinter
- [`workflows`](#splinter-workflows) - List the standard workflows a recipe instantiates as `std:NAME@VERSION`
- [`validate`](#splinter-validate) - Check a factory recipe and everything it names, reporting every problem at once
- [`plan`](#splinter-plan) - Show the graph of stages a factory recipe runs and the work each does
- [`loop`](#splinter-loop) - A loop of generations (a `splinter.lineage/v1` file) written once, run generation after generation until its stop rule says
- [`study`](#splinter-study) - A study
- [`generate`](#splinter-generate) - Write a factory collection's task directories with the command its file names (the task repository's own compiler)
- [`run`](#splinter-run) - Run a factory recipe into a run directory, each stage reused when its product is already committed
- [`resume`](#splinter-resume) - Continue a factory run from what it recorded
- [`cancel`](#splinter-cancel) - Ask a running factory run to stop, killing the attempts it runs
- [`inspect`](#splinter-inspect) - Show a factory run's products and reports, or open its trials
- [`view`](#splinter-view) - Open a factory run in the browser
- [`tui`](#splinter-tui) - Open the terminal workbench on the project's runs (the run directories below the working directory), or on one run
- [`repl`](#splinter-repl) - Read sentences until the input ends, each handled as `splinter "<sentence>"`
- [`fork`](#splinter-fork) - Start a factory run on a changed recipe, reusing the products of one or more earlier runs that the change leaves unchanged
- [`observe`](#splinter-observe) - Read a factory run's generational state from its records alone
- [`probe`](#splinter-probe) - Turn one knob a factory run's recipe declares (`knobs:`) to another value, run the recipe so changed as a fork of the run, and report whether the state variable the knob says it moves did, and whether held-out capability followed, with intervals
- [`derive`](#splinter-derive) - Derive from a run's trials through the factory's own mechanisms, leaving the trials and their run as they are
- [`trajectories`](#splinter-trajectories) - Refine a run's recorded trajectories message by message in the working directory's project
- [`curation`](#splinter-curation) - Grade and curate the working directory's project's recorded trajectories
- [`query`](#splinter-query) - Read factory runs as typed, paginated data
- [`report`](#splinter-report) - Print a factory run's report
- [`export`](#splinter-export) - Write a factory run's products as a portable bundle
- [`index`](#splinter-index) - File a factory run's trials in the experience database (an optional index across runs
- [`play`](#splinter-play) - Play one session of a factory run's interactive pass on this terminal
- [`attempts`](#splinter-attempts) - The attempts running now
- [`doctor`](#splinter-doctor) - Check that a run can start here
- [`serve`](#splinter-serve) - Start the brain servers (one per usable node of a multi-node allocation, else one here), print where they are and keep them until interrupted
- [`baseline`](#splinter-baseline) - Print the `baseline-v1` record of what a registered run runs on
- [`source`](#splinter-source) - Capture and inspect sources
- [`env`](#splinter-env) - Compile a learning objective into validated, versioned training environments
- [`objects`](#splinter-objects) - Knowledge objects (rules, thresholds, deadlines, exceptions, facts, procedure steps) a model proposes from documents, admitted by code
- [`experiment`](#splinter-experiment) - Check an experiment plan
- [`absorb`](#splinter-absorb) - Learn from the sessions you held with an agent
- [`consolidate`](#splinter-consolidate) - Take the generation the policy is in into the weights
- [`improve`](#splinter-improve) - Choose how to improve an agent on a target capability from what each way was measured to do, net of what it costs
- [`session`](#splinter-session) - Take in recorded agent sessions
- [`withdraw`](#splinter-withdraw) - Take back what was taken in
- [`tenancy`](#splinter-tenancy) - Whose data this state root takes in
- [`claims`](#splinter-claims) - What a person taught in sessions
- [`tasks`](#splinter-tasks) - Generate and inspect task sets
- [`verify`](#splinter-verify) - Check a factory run
- [`critique`](#splinter-critique) - Critique the failed experiences of a set and retry them with it
- [`judge`](#splinter-judge) - Measure a judge against labelled experiences
- [`experiences`](#splinter-experiences) - Inspect experience sets and experiences
- [`dataset`](#splinter-dataset) - Build datasets from experience sets, and export them
- [`goal`](#splinter-goal) - Goal-directed learning
- [`release`](#splinter-release) - The releases and the aliases pointing at them (a factory run's `promotion` stage makes a release)
- [`rollback`](#splinter-rollback) - Point an alias back at an earlier release
- [`eval`](#splinter-eval) - Evaluate a factory run's candidates under another plan into a new run (`RUN --plan PLAN --out DIR`)
- [`exam`](#splinter-exam) - Put a candidate and the policy it continues to its held-out tasks and have a calibrated judge compare them
- [`select`](#splinter-select) - Choose the step of a run kept with its evaluations by what each writes on the dev suite
- [`exam-report`](#splinter-exam-report) - Analyses done after an exam from what its report kept
- [`exam-set`](#splinter-exam-set) - Make and show frozen exams
- [`runs`](#splinter-runs) - List, inspect and cancel runs
- [`jobs`](#splinter-jobs) - Submit work that runs outside this process, list it, reconcile it after a restart, retry a failed attempt, show one job or cancel one
- [`project`](#splinter-project) - The project in the working directory (a task repository, with what its `splinter.yaml` pins)
- [`state`](#splinter-state) - Show, maintain, verify, repair, archive and restore the state
- [`lineage`](#splinter-lineage) - Trace any artifact up to where it came from (down to source bytes) and down to everything that came from it
- [`publish`](#splinter-publish) - Publish experience sets, datasets, candidates and signed aggregate verdicts as one tagged, immutable revision of a private Hugging Face dataset repository
- [`config`](#splinter-config) - Read and change this machine's settings (connections and operator grants), one validated file

### splinter corrections

Continue the attempts that failed or got stuck of an existing experience set with a teacher, from the state the student actually reached, and keep the continuations the task's own hidden checks verify as an experience set a dataset can be built from

```text
splinter corrections [OPTIONS] --attempts <EXPERIENCE-SET> --tasks <TASK-SET> --teacher <REF>
```

Options:

- `--attempts <EXPERIENCE-SET>` (required): The experience set of the attempts to continue, by id or unique prefix.
- `--tasks <TASK-SET>` (required): The task set the attempts are of, by id or unique prefix.
- `--teacher <REF>` (required): The model that continues them (`remote:`/`local:`)
- `--max <N>`: The most attempts this run continues, one per task [default: 8]
- `--max-tool-calls <N>`: The calls one continuation may make: the student's own limit, which the remaining budget is counted against.
- `--budget <DUR>`: Wall-clock time the whole run may take, in h, m and s: 30m, 2h, 1h30m.

### splinter ask

Answer a question with a model, closed-book unless --open-book

```text
splinter ask [OPTIONS] <QUESTION>
```

Arguments:

- `<QUESTION>` (required): The question.

Options:

- `--open-book <SOURCE-ID>`: Show the model this stored source's text with the question.
- `--retrieve <SOURCE-ID>...`: Show the model the passages of these stored sources that bear on the question, found by meaning and by exact words, instead of all of one.
- `--passages <N>`: How many passages `--retrieve` shows. Default: `6`.
- `--reranker <REF>`: A model that reads the candidates search found beside the question and moves the ones that bear on it forward.
- `--policy <REF>`: The model asked. Default: `policy:default`.

### splinter status

Show the policy in use, recent runs and what the stores hold; with a factory run directory, the run's stages and slots

```text
splinter status [OPTIONS] [RUN]
```

Arguments:

- `<RUN>`: A factory run directory; none shows the policy.

### splinter init

Write an empty project into a directory, or with --template a template, a task repository that works as written; writes over no file

```text
splinter init [OPTIONS] [DIR]
```

Arguments:

- `<DIR>`: The directory to write it into; created when missing. Default: `.`.

Options:

- `--template <NAME>`: The template (`splinter templates` lists them); without one, an empty project: its `splinter.yaml`, the task collection and the environment a first task needs, and the `capabilities/` and `tasks/` directories.

### splinter templates

List the templates `init` writes

```text
splinter templates [OPTIONS]
```

### splinter capability

What a model should learn: the project's capabilities (capabilities/NAME.yaml), listed, shown and judged by its evaluations

```text
splinter capability [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-capability-list) - List the project's capabilities (capabilities/NAME.yaml), each read and checked
- [`show`](#splinter-capability-show) - Show a capability as it is read
- [`status`](#splinter-capability-status) - Where capabilities stand, judged by the project's evaluations and never by a training loss
- [`evaluate`](#splinter-capability-evaluate) - Evaluate a candidate on the capability's collections (held out, transfer, retention, negative control, efficiency, baseline

#### splinter capability list

List the project's capabilities (capabilities/NAME.yaml), each read and checked; one that is not valid is listed with why

```text
splinter capability list [OPTIONS]
```

#### splinter capability show

Show a capability as it is read: its description, the collections it is learned from and measured on, its objectives, acceptance criteria and retention requirements

```text
splinter capability show [OPTIONS] <NAME>
```

Arguments:

- `<NAME>` (required): Its name.

#### splinter capability status

Where capabilities stand, judged by the project's evaluations and never by a training loss: not measured, baseline measured, in development, improvement measured, acceptance criteria met or regression found, each with its evidence

```text
splinter capability status [OPTIONS] [NAME]...
```

Arguments:

- `<NAME>...`: The capabilities; every one when none is named.

Options:

- `--seed <N>`: The seed of the evaluations' bootstrap intervals (drawn and printed when not given)

#### splinter capability evaluate

Evaluate a candidate on the capability's collections (held out, transfer, retention, negative control, efficiency, baseline; the sealed final one with --final), each against the base it was trained from under the same agent, budget and environment, and with --promote decide its release by the capability's requirements: a fork of the candidate's run whose recipe is generated (kept as the new run's recipe.yaml) and whose plans are written under evaluations/CAPABILITY/, reusing everything the run computed, started as a detached job

```text
splinter capability evaluate [OPTIONS] --candidate <RUN#STAGE> <CAPABILITY>
```

Arguments:

- `<CAPABILITY>` (required): The capability.

Options:

- `--candidate <RUN#STAGE>` (required): The candidate: its run and the training stage that made it.
- `--promote`: Add a promotion that releases the candidate when every requirement of the capability is met.
- `--requires <PURPOSE>...`: The purposes the promotion requires (target, transfer, retention); every one evaluated when none is named. The capability's retention limit is judged whatever they are.
- `--final`: Examine the sealed final collection too, through the capability's protected plan.
- `--agent <NAME>`: The agent every arm runs. Default: `sven`.
- `--environment <FILE>`: The environment file every arm runs in, relative to the project. Default: `environments/default.yaml`.
- `--attempts <N>`: Attempts per task and arm. Default: `1`.
- `--seed <N>`: The seed every plan's attempts draw from (drawn and printed when not given)
- `--max-turns <N>`: The agent turns one attempt may take (with --max-completion-tokens)
- `--max-completion-tokens <N>`: The completion tokens one attempt may spend (with --max-turns)
- `--out <DIR>`: The new run's directory (default: RUN-evaluated beside the candidate's run)
- `--plan`: Print the generated recipe and plans, and run nothing (the plans are written, named by their content)

### splinter operator-sdk

Print the operator SDK Splinter puts on every operator's import path (`import splinter_operator`), or write it into a directory, to run or test an operator outside Splinter

```text
splinter operator-sdk [OPTIONS]
```

Options:

- `--out <DIR>`: The directory to write `splinter_operator.py` into; printed when not given.

### splinter workflows

List the standard workflows a recipe instantiates as `std:NAME@VERSION`; with a name, print that workflow's recipe

```text
splinter workflows [OPTIONS] [NAME]
```

Arguments:

- `<NAME>`: A standard workflow (`NAME@VERSION`) to print in full.

### splinter validate

Check a factory recipe and everything it names, reporting every problem at once; runs nothing

```text
splinter validate [OPTIONS] <RECIPE>
```

Arguments:

- `<RECIPE>` (required): The recipe, relative to the task repository (the working directory), or a standard workflow, `std:NAME@N` (`splinter workflows` lists them)

Options:

- `--input <NAME=PATH>...`: Bind an input the recipe declares without a path to a file or directory of this machine, NAME=PATH; repeat for more paths. It is copied into the run, never read in place.
- `--model <ROLE=REF>...`: Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL (`student=brain:Qwen/Qwen3-4B`)
- `--param <NAME=VALUE>...`: Set a recipe parameter, NAME=VALUE, the value read as YAML and checked against the parameter's declared type (`train=false`)
- `--bindings <FILE>`: A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models` and `params`, relative to the task repository; the flags win over it (default: the `bindings` file the project's `splinter.yaml` names)

### splinter plan

Show the graph of stages a factory recipe runs and the work each does

```text
splinter plan [OPTIONS] <RECIPE>
```

Arguments:

- `<RECIPE>` (required): The recipe, relative to the task repository (the working directory), or a standard workflow, `std:NAME@N` (`splinter workflows` lists them)

Options:

- `--input <NAME=PATH>...`: Bind an input the recipe declares without a path to a file or directory of this machine, NAME=PATH; repeat for more paths. It is copied into the run, never read in place.
- `--model <ROLE=REF>...`: Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL (`student=brain:Qwen/Qwen3-4B`)
- `--param <NAME=VALUE>...`: Set a recipe parameter, NAME=VALUE, the value read as YAML and checked against the parameter's declared type (`train=false`)
- `--bindings <FILE>`: A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models` and `params`, relative to the task repository; the flags win over it (default: the `bindings` file the project's `splinter.yaml` names)
- `--expanded`: Show every compiled stage in full: its resolved parameters, the sources bound to each input and its fan-out, after every subrecipe is expanded. What the run computes, stage by stage.

### splinter loop

A loop of generations (a `splinter.lineage/v1` file) written once, run generation after generation until its stop rule says

```text
splinter loop [OPTIONS] <COMMAND>
```

Subcommands:

- [`plan`](#splinter-loop-plan) - Print the recipe the lineage is after this many more generations, as each generation's run is given it
- [`run`](#splinter-loop-run) - Run generation after generation into DIR/gN, each a fork of the one before (the first of --from), until the lineage's stop rule says

#### splinter loop plan

Print the recipe the lineage is after this many more generations, as each generation's run is given it; runs nothing

```text
splinter loop plan [OPTIONS] <LINEAGE>
```

Arguments:

- `<LINEAGE>` (required): The lineage, relative to the task repository.

Options:

- `--generations <N>`: How many generations past the recipe's own. Default: `1`.

#### splinter loop run

Run generation after generation into DIR/gN, each a fork of the one before (the first of --from), until the lineage's stop rule says; run again, it resumes, every finished stage reused

```text
splinter loop run [OPTIONS] --from <RUN> --out <DIR> <LINEAGE>
```

Arguments:

- `<LINEAGE>` (required): The lineage, relative to the task repository.

Options:

- `--from <RUN>` (required): The finished run of the lineage's recipe the first generation forks.
- `--out <DIR>` (required): The lineage's directory: each generation's run is a directory in it.

### splinter study

A study: one recipe run once per cell of a matrix of its parameters, each cell reusing the products of the cells before it

```text
splinter study [OPTIONS] <COMMAND>
```

Subcommands:

- [`plan`](#splinter-study-plan) - List a study's cells with the parameters each sets, and check each cell's recipe and everything it names
- [`run`](#splinter-study-run) - Run every cell of a study (or those named) into DIR/CELL, in the study's order, each a fork of the cells already run so that what they share is computed once

#### splinter study plan

List a study's cells with the parameters each sets, and check each cell's recipe and everything it names; runs nothing

```text
splinter study plan [OPTIONS] <STUDY>
```

Arguments:

- `<STUDY>` (required): The study, relative to the task repository.

Options:

- `--cell <CELL>`: With --expanded: the cell whose compiled stages are shown.
- `--expanded`: Show the cell named by --cell stage by stage, as `plan --expanded` shows a recipe.
- `--input <NAME=PATH>...`: Bind an input the recipe declares without a path to a file or directory of this machine, NAME=PATH; repeat for more paths. It is copied into the run, never read in place.
- `--model <ROLE=REF>...`: Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL (`student=brain:Qwen/Qwen3-4B`)
- `--param <NAME=VALUE>...`: Set a recipe parameter, NAME=VALUE, the value read as YAML and checked against the parameter's declared type (`train=false`)
- `--bindings <FILE>`: A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models` and `params`, relative to the task repository; the flags win over it (default: the `bindings` file the project's `splinter.yaml` names)

#### splinter study run

Run every cell of a study (or those named) into DIR/CELL, in the study's order, each a fork of the cells already run so that what they share is computed once

```text
splinter study run [OPTIONS] --out <DIR> <STUDY>
```

Arguments:

- `<STUDY>` (required): The study, relative to the task repository.

Options:

- `--out <DIR>` (required): The study's directory: each cell's run is a directory in it.
- `--cell <CELL>...`: Only this cell (repeat for more); the others are not run.
- `--input <NAME=PATH>...`: Bind an input the recipe declares without a path to a file or directory of this machine, NAME=PATH; repeat for more paths. It is copied into the run, never read in place.
- `--model <ROLE=REF>...`: Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL (`student=brain:Qwen/Qwen3-4B`)
- `--param <NAME=VALUE>...`: Set a recipe parameter, NAME=VALUE, the value read as YAML and checked against the parameter's declared type (`train=false`)
- `--bindings <FILE>`: A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models` and `params`, relative to the task repository; the flags win over it (default: the `bindings` file the project's `splinter.yaml` names)

### splinter generate

Write a factory collection's task directories with the command its file names (the task repository's own compiler)

```text
splinter generate [OPTIONS] <COLLECTION>
```

Arguments:

- `<COLLECTION>` (required): The collection file, relative to the task repository.

### splinter run

Run a factory recipe into a run directory, each stage reused when its product is already committed

```text
splinter run [OPTIONS] --out <DIR> <RECIPE>
```

Arguments:

- `<RECIPE>` (required): The recipe, relative to the task repository (the working directory), or a standard workflow, `std:NAME@N`, which runs on its own with the working directory as its repository.

Options:

- `--input <NAME=PATH>...`: Bind an input the recipe declares without a path to a file or directory of this machine, NAME=PATH; repeat for more paths. It is copied into the run, never read in place.
- `--model <ROLE=REF>...`: Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL (`student=brain:Qwen/Qwen3-4B`)
- `--param <NAME=VALUE>...`: Set a recipe parameter, NAME=VALUE, the value read as YAML and checked against the parameter's declared type (`train=false`)
- `--bindings <FILE>`: A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models` and `params`, relative to the task repository; the flags win over it (default: the `bindings` file the project's `splinter.yaml` names)
- `--out <DIR>` (required): The run directory; an existing run of the same recipe is continued (`resume` needs no bindings: the run keeps the recipe as bound)
- `--detach`: Check the run here, then carry it out as a detached job (`splinter resume RUN` with this command's global flags) and return once it is launched; `splinter project status` follows it, and `splinter project recover` restarts it if it dies.
- `--serve-status <ADDR>`: Serve the run's state over HTTP, read-only and behind a bearer token written to `state/endpoint.token` in the run, at ADDR (default: a free port on loopback); recorded in the run, so every later controller of it serves it too. Beyond loopback it serves TLS under an authority made for it, published to `state/endpoint.ca.pem`.
- `--allow-plaintext-status`: Serve `--serve-status` beyond loopback in plaintext instead of TLS: its token and answers then cross the network in the clear.

### splinter resume

Continue a factory run from what it recorded

```text
splinter resume [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--detach`: Check the run here, then continue it as a detached job and return once it is launched; a controller job of the run that is running already is left to run.
- `--serve-status <ADDR>`: Serve the run's state over HTTP, read-only and behind a bearer token written to `state/endpoint.token` in the run, at ADDR (default: a free port on loopback); recorded in the run, so every later controller of it serves it too. Beyond loopback it serves TLS under an authority made for it, published to `state/endpoint.ca.pem`.
- `--allow-plaintext-status`: Serve `--serve-status` beyond loopback in plaintext instead of TLS: its token and answers then cross the network in the clear.
- `--no-serve-status`: Stop serving the run's status endpoint: forget that it was asked.

### splinter cancel

Ask a running factory run to stop, killing the attempts it runs

```text
splinter cancel [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

### splinter inspect

Show a factory run's products and reports, or open its trials

```text
splinter inspect [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>`: Only the stages whose key starts with this (`rollouts`, `datasets/sft`)
- `--viewer <VIEWER>`: Open the stage's trials in a viewer instead (`harbor`)

### splinter view

Open a factory run in the browser: every stage's product, item and file, and decisions written to a review file (--reviews)

```text
splinter view [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--reviews <FILE>`: The file decisions are appended to, one JSON line each (a repository's review file); without it the view only reads.
- `--port <PORT>`: The loopback port to serve on; any free one when 0. Default: `0`.

### splinter tui

Open the terminal workbench on the project's runs (the run directories below the working directory), or on one run: the runs, each run's stages, an attempt stage's trials, a trial's conversation and a run's events, by keyboard and mouse. Bare `splinter` opens it on a terminal inside a task repository

```text
splinter tui [OPTIONS]
```

Options:

- `--run <DIR>`: Open this run directory alone instead of the project's runs.
- `--no-mouse`: Leave the mouse to the terminal (its own selection and scrolling)
- `--read-only`: Refuse every action that changes the project.
- `--demo`: Open a demo project instead: real runs of a real recipe made on a scripted worker and trainer in a temporary directory, removed on exit.
- `--seed <N>`: The seed of the evaluations' bootstrap intervals; one is drawn and printed when none is given.

### splinter repl

Read sentences until the input ends, each handled as `splinter "<sentence>"`: what bare `splinter` does without a terminal or outside a task repository

```text
splinter repl [OPTIONS]
```

### splinter fork

Start a factory run on a changed recipe, reusing the products of one or more earlier runs that the change leaves unchanged

```text
splinter fork [OPTIONS] --out <DIR> <RUN>...
```

Arguments:

- `<RUN>...` (required): The runs whose products are reused: a stage is taken from the first run that committed its identity, in the order given.

Options:

- `--recipe <RECIPE>`: The changed recipe, relative to the task repository, or a standard workflow, `std:NAME@N`.
- `--input <NAME=PATH>...`: Bind an input the recipe declares without a path to a file or directory of this machine, NAME=PATH; repeat for more paths. It is copied into the run, never read in place.
- `--model <ROLE=REF>...`: Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL (`student=brain:Qwen/Qwen3-4B`)
- `--param <NAME=VALUE>...`: Set a recipe parameter, NAME=VALUE, the value read as YAML and checked against the parameter's declared type (`train=false`)
- `--bindings <FILE>`: A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models` and `params`, relative to the task repository; the flags win over it (default: the `bindings` file the project's `splinter.yaml` names)
- `--out <DIR>` (required): The new run directory.
- `--replicate`: Run the one source run's own recipe again with every seed it states drawn anew (its seed parameters and its stages' seeds): the stages a seed reaches are new work, the rest is reused.
- `--detach`: Check the new run here, then carry it out as a detached job and return once it is launched.

### splinter observe

Read a factory run's generational state from its records alone: per generation, what its dataset is made of (whose records, the frontier, task difficulty), the budget it trained, every evaluation with its interval and the release's reasons, how attempts failed and whether their claims of completion agreed with the grader, and each stage's pace

```text
splinter observe [OPTIONS] <RUN>...
```

Arguments:

- `<RUN>...` (required): The run directories, each observed on its own.

Options:

- `--seed <N>`: The seed of the evaluations' bootstrap intervals; a fresh one is drawn and printed when none is given.
- `--utilisation <FILE>`: A card utilisation log written by `nvidia-smi dmon -o DT`, joined to each stage by time (a run records no card use)
- `--utilisation-utc-offset <MINUTES>`: How many minutes east of UTC the utilisation log's local times are. Default: `0`.

### splinter probe

Turn one knob a factory run's recipe declares (`knobs:`) to another value, run the recipe so changed as a fork of the run, and report whether the state variable the knob says it moves did, and whether held-out capability followed, with intervals. Exits 1 when the knob did not move its variable

```text
splinter probe [OPTIONS] --knob <NAME=VALUE> --out <DIR> <RUN>
```

Arguments:

- `<RUN>` (required): The control run: its recipe declares the knob, and the probe forks it.

Options:

- `--knob <NAME=VALUE>` (required): The knob and the value to set it to, `NAME=VALUE` (the value read as YAML); every other parameter stays as the run has it.
- `--out <DIR>` (required): The probe's run directory.
- `--seed <N>`: The seed of the capability intervals; a fresh one is drawn and printed when none is given.

### splinter derive

Derive from a run's trials through the factory's own mechanisms, leaving the trials and their run as they are: exclude a trial from later datasets, or continue chosen failed trials in a fork of their run

```text
splinter derive [OPTIONS] <COMMAND>
```

Subcommands:

- [`exclude`](#splinter-derive-exclude) - Exclude a trial from every later dataset that reads the project's review file (`reviews
- [`approve`](#splinter-derive-approve) - Approve a trial in the project's review file
- [`corrections`](#splinter-derive-corrections) - Continue chosen failed trials from where they went wrong, in a fork of their run

#### splinter derive exclude

Exclude a trial from every later dataset that reads the project's review file (`reviews: reviews/decisions.jsonl` on a dataset): a rejection naming the trial and its trace, appended to that file. The run and its datasets are not changed; an approval of the same trial admits it again

```text
splinter derive exclude [OPTIONS] --stage <STAGE> --slot <SLOT> --reason <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The trial's slot (`pass/task/index`)
- `--reason <TEXT>` (required): Why, in the reviewer's words.
- `--reviewer <NAME>`: Who decided (default: this controller's owner name)

#### splinter derive approve

Approve a trial in the project's review file: an approval naming the trial and its trace, which admits a trial an earlier rejection excluded and is the person's label curation reads. The run and its datasets are not changed

```text
splinter derive approve [OPTIONS] --stage <STAGE> --slot <SLOT> --reason <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The trial's slot (`pass/task/index`)
- `--reason <TEXT>` (required): Why, in the reviewer's words.
- `--reviewer <NAME>`: Who decided (default: this controller's owner name)

#### splinter derive corrections

Continue chosen failed trials from where they went wrong, in a fork of their run: the recipe with the fork-correction stages added for those trials' tasks (attempts.failures, an agent stage that locates each fork point, an attempt stage given continue_from), carried out at once, or as a detached job with --detach. With --solved-alone, a dataset also writes each continuation as what should have happened (continued: counterfactual)

```text
splinter derive corrections [OPTIONS] --stage <STAGE> --slot <SLOT> --teacher <ROLE> --instruction <FILE> --output-schema <FILE> --out <DIR> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage of the trials.
- `--slot <SLOT>...` (required): A trial to continue, by slot (repeat for more): the last failed attempt of its task in the stage.
- `--teacher <ROLE>` (required): The model role that locates where each attempt went wrong.
- `--instruction <FILE>` (required): The locating instruction, a file of the task repository.
- `--output-schema <FILE>` (required): The JSON Schema of a fork point (`keep_through`, `guidance`), a file of the task repository.
- `--model <ROLE>`: The model role that continues (default: the stage's own)
- `--seed <N>`: The continuation's seed; a fresh one is drawn and printed when none is given.
- `--solved-alone <STAGE>...`: An attempt stage that ran the continued tasks' later steps alone (repeat for more): also write the continuations as what should have happened.
- `--target <ROLE>`: With --solved-alone: the model role the counterfactual records are for (default: the stage's model)
- `--out <DIR>` (required): The derived run's directory.
- `--detach`: Make the fork here, then carry it out as a detached job (`splinter resume DIR` with this command's global flags) and return once it is launched, as `run --detach` does; `splinter project status` follows it, and `splinter project recover` restarts it if it dies.

### splinter trajectories

Refine a run's recorded trajectories message by message in the working directory's project: dispositions (supervise, context-only, omit) and notes appended to its annotation file, derived trajectories committed by content, a preview through the dataset's own projection, a replay with the task's verifier, and counterfactuals (a branch, a correction, a removed action, an injected fault, ...) run and verified, proposed by a model or made in batches. The recorded trajectory is never changed

```text
splinter trajectories [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-trajectories-list) - Every recorded trajectory of the project's runs, one per trial of a committed attempt stage
- [`annotate`](#splinter-trajectories-annotate) - Set messages of a trial's trajectory to a disposition (supervise, context-only, omit, restore), appended to the project's annotation file (`annotations/messages.jsonl`)
- [`note`](#splinter-trajectories-note) - Write a note about messages of a trial's trajectory
- [`annotations`](#splinter-trajectories-annotations) - A trial's trajectory's annotations
- [`commit`](#splinter-trajectories-commit) - Commit a trial's trajectory's dispositions, with messages replaced or added, as a derived trajectory (`trajectories/HEX.json`)
- [`show`](#splinter-trajectories-show) - Show a derived trajectory
- [`preview`](#splinter-trajectories-preview) - Project a trial's trajectory (as recorded, its draft, or a derived one) as the dataset build projects it
- [`validate`](#splinter-trajectories-validate) - The validation of a preview alone
- [`replay`](#splinter-trajectories-replay) - Replay a derived trajectory in a fork of its trial's run
- [`branch`](#splinter-trajectories-branch) - Branch a trial's trajectory at a message
- [`transform`](#splinter-trajectories-transform) - Transform a trial's trajectory into a counterfactual, then run it
- [`correct`](#splinter-trajectories-correct) - Generate a correction at a failed step of a failed trial
- [`counterfactuals`](#splinter-trajectories-counterfactuals) - A trial's counterfactuals
- [`compare`](#splinter-trajectories-compare) - A counterfactual beside its source
- [`choose`](#splinter-trajectories-choose) - Choose which side of a counterfactual trains
- [`propose`](#splinter-trajectories-propose) - Ask a model which counterfactuals would make one trial's trajectory a better example
- [`proposals`](#splinter-trajectories-proposals) - The project's counterfactual proposals (of one trial when named), each transformation with the counterfactual made when it was accepted
- [`accept`](#splinter-trajectories-accept) - Accept a proposal, or one transformation of it
- [`batch`](#splinter-trajectories-batch) - Counterfactuals over every trajectory of the project's runs that a filter keeps

#### splinter trajectories list

Every recorded trajectory of the project's runs, one per trial of a committed attempt stage: task, family, capabilities, agent, model, status, verification, review, the datasets that admitted it, interventions and where its refinement stands

```text
splinter trajectories list [OPTIONS]
```

Options:

- `--filter <TERMS>`: Keep those whose fields match: `KEY=VALUE` terms (task, family, capability, agent, model, status, verification, review, dataset, intervention, refinement), all of which must hold; a task ending in `/` is a prefix.
- `--offset <N>`: How many matching trajectories to skip. Default: `0`.
- `--limit <N>`: How many to show. Default: `50`.

#### splinter trajectories annotate

Set messages of a trial's trajectory to a disposition (supervise, context-only, omit, restore), appended to the project's annotation file (`annotations/messages.jsonl`); a later disposition supersedes an earlier one, which stays. Prints the trajectory's annotations after

```text
splinter trajectories annotate [OPTIONS] --stage <STAGE> --slot <SLOT> --disposition <DISPOSITION> --reason <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--message <ID>...`: A message by its identifier (`DIGEST#STEP`, as `query trial` shows it); repeat for more.
- `--step <N>...`: A message by its step id in the trial's trajectory; repeat for more.
- `--disposition <DISPOSITION>` (required): What they are set to. Values: `supervise`, `context-only`, `omit`, `restore`.
- `--reason <TEXT>` (required): Why.
- `--author <NAME>`: Who decides (default: this controller's owner name)

#### splinter trajectories note

Write a note about messages of a trial's trajectory

```text
splinter trajectories note [OPTIONS] --stage <STAGE> --slot <SLOT> --text <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--message <ID>...`: A message by its identifier (`DIGEST#STEP`, as `query trial` shows it); repeat for more.
- `--step <N>...`: A message by its step id in the trial's trajectory; repeat for more.
- `--text <TEXT>` (required): The note.
- `--author <NAME>`: Who writes it (default: this controller's owner name)

#### splinter trajectories annotations

A trial's trajectory's annotations: each message's effective disposition, every event in order, its revision and last commit

```text
splinter trajectories annotations [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)

#### splinter trajectories commit

Commit a trial's trajectory's dispositions, with messages replaced or added, as a derived trajectory (`trajectories/HEX.json`); the recorded trajectory is not changed

```text
splinter trajectories commit [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--edits <FILE>`: A YAML or JSON list of edits: `{replace: {step, message}}` or `{insert: {after, message}}`, a message being `{role, content, tool_calls: [{name, arguments, result}]}`.
- `--author <NAME>`: Who commits (default: this controller's owner name)

#### splinter trajectories show

Show a derived trajectory

```text
splinter trajectories show [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): Its content identifier.

#### splinter trajectories preview

Project a trial's trajectory (as recorded, its draft, or a derived one) as the dataset build projects it: the training record, each message's supervision, the message and token counts, the validation, the evidence class and what the dataset would exclude it for

```text
splinter trajectories preview [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--draft`: The trajectory under its dispositions, before they are committed.
- `--derived <ID>`: A derived trajectory of the trial, by its content identifier.
- `--dataset <STAGE>`: A `dataset.project` stage of the trial's run whose settings are used.
- `--target <ROLE>`: The model the record is for: a role of the run's recipe or a model reference (`brain:Qwen/Qwen3-4B`), with the other settings below.
- `--projection <NAME>`: The projection (default `native-sft`)
- `--productive`: Supervise as `supervise: productive` does: an action made only of failed calls is context.
- `--thinking`: Keep the target's reasoning (default: no-think mode)
- `--max-block <N>`: The longest record the dataset keeps, in the target's tokens.

#### splinter trajectories validate

The validation of a preview alone: structural problems, causal findings and the evidence class. Exits 1 when the record is invalid

```text
splinter trajectories validate [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--draft`: The trajectory under its dispositions, before they are committed.
- `--derived <ID>`: A derived trajectory of the trial, by its content identifier.
- `--dataset <STAGE>`: A `dataset.project` stage of the trial's run whose settings are used.
- `--target <ROLE>`: The model the record is for: a role of the run's recipe or a model reference (`brain:Qwen/Qwen3-4B`), with the other settings below.
- `--projection <NAME>`: The projection (default `native-sft`)
- `--productive`: Supervise as `supervise: productive` does: an action made only of failed calls is context.
- `--thinking`: Keep the target's reasoning (default: no-think mode)
- `--max-block <N>`: The longest record the dataset keeps, in the target's tokens.

#### splinter trajectories replay

Replay a derived trajectory in a fork of its trial's run: its tool calls run again through sven in a fresh sandbox, the agent goes on (from a counterfactual's branch point, after the turn it adds), the task's verifier grades the end; the verdict is recorded. A generated correction runs as a fork correction of its trial, its teacher writing the guidance at its branch point. Carried out in this process

```text
splinter trajectories replay [OPTIONS] --out <DIR> <ID>
```

Arguments:

- `<ID>` (required): The derived trajectory's content identifier.

Options:

- `--out <DIR>` (required): The replay's run directory.
- `--model <ROLE>`: The model role that continues (default: the trial's stage's)
- `--teacher <ROLE>`: The model role that writes a generated correction's guidance.
- `--seed <N>`: The replay attempt's seed; a fresh one is drawn and printed when none is given.
- `--author <NAME>`: Who asks for it (default: this controller's owner name)
- `--project <DIR>`: The project the derived trajectory is kept in (default: the working directory); a replay started as a detached job names it, as a job runs in its own directory.

#### splinter trajectories branch

Branch a trial's trajectory at a message: a counterfactual that keeps the history up to it, then run (the kept tool calls again in the task's environment, the agent on from there, the task's verifier on the end); the trial is not changed

```text
splinter trajectories branch [OPTIONS] --stage <STAGE> --slot <SLOT> --step <N> --reason <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--step <N>` (required): The step the branch keeps through.
- `--reason <TEXT>` (required): Why.
- `--out <DIR>`: The run's directory (default: beside the source run, named for the counterfactual)
- `--model <ROLE>`: The model role that continues (default: the trial's stage's)
- `--seed <N>`: The run's seed; a fresh one is drawn and printed when none is given.
- `--detach`: Make it, then start its run as a detached job and return once it is launched; its verdict is recorded when it ends.
- `--no-run`: Make it and do not run it (`trajectories replay ID` runs it later)
- `--author <NAME>`: Who decides (default: this controller's owner name)

#### splinter trajectories transform

Transform a trial's trajectory into a counterfactual, then run it: branch, correct-action, replace-tool-call, remove-redundant, remove-instructions, alternative-solution, inject-fault, shorten or generate-correction, each at the steps its kind takes

```text
splinter trajectories transform [OPTIONS] --stage <STAGE> --slot <SLOT> --kind <KIND> --reason <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--kind <KIND>` (required): The transformation.
- `--step <N>...`: A step it names (repeat for more): its branch point, the first and last of a span, or the steps it removes.
- `--message <FILE>`: correct-action: the action in the failed one's place, a YAML or JSON message `{role: assistant, content, tool_calls: [{name, arguments}]}`; replace-tool-call: the calls, a list of `{name, arguments}`.
- `--failure <TEXT>`: inject-fault: what the failure says (default: the tool returned an error and changed nothing)
- `--teacher <ROLE>`: generate-correction: the model role that writes the guidance.
- `--reason <TEXT>` (required): Why.
- `--out <DIR>`: The run's directory (default: beside the source run, named for the counterfactual)
- `--model <ROLE>`: The model role that continues (default: the trial's stage's)
- `--seed <N>`: The run's seed; a fresh one is drawn and printed when none is given.
- `--detach`: Make it, then start its run as a detached job and return once it is launched; its verdict is recorded when it ends.
- `--no-run`: Make it and do not run it (`trajectories replay ID` runs it later)
- `--author <NAME>`: Who decides (default: this controller's owner name)

#### splinter trajectories correct

Generate a correction at a failed step of a failed trial: a teacher writes the guidance there, held to that step, and the attempt is continued and verified as a fork correction of this trial alone

```text
splinter trajectories correct [OPTIONS] --stage <STAGE> --slot <SLOT> --step <N> --teacher <ROLE> --reason <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--step <N>` (required): The failed step.
- `--teacher <ROLE>` (required): The model role that writes the guidance.
- `--reason <TEXT>` (required): Why.
- `--out <DIR>`: The run's directory (default: beside the source run, named for the counterfactual)
- `--model <ROLE>`: The model role that continues (default: the trial's stage's)
- `--seed <N>`: The run's seed; a fresh one is drawn and printed when none is given.
- `--detach`: Make it, then start its run as a detached job and return once it is launched; its verdict is recorded when it ends.
- `--no-run`: Make it and do not run it (`trajectories replay ID` runs it later)
- `--author <NAME>`: Who decides (default: this controller's owner name)

#### splinter trajectories counterfactuals

A trial's counterfactuals: each transformation and branch point, its runs, evidence class and which side trains

```text
splinter trajectories counterfactuals [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)

#### splinter trajectories compare

A counterfactual beside its source: actions, messages, tokens and verification of the recorded trial and of its derived execution

```text
splinter trajectories compare [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): The counterfactual's content identifier.

#### splinter trajectories choose

Choose which side of a counterfactual trains: approvals and rejections of both trials in the project's review file (`reviews/decisions.jsonl`), which a dataset honours through its `reviews`. The derived side trains only once a run of it passed

```text
splinter trajectories choose [OPTIONS] --train <SIDE> --reason <TEXT> <ID>
```

Arguments:

- `<ID>` (required): The counterfactual's content identifier.

Options:

- `--train <SIDE>` (required): What trains. Values: `original`, `derived`, `both`.
- `--reason <TEXT>` (required): Why.
- `--author <NAME>`: Who decides (default: this controller's owner name)

#### splinter trajectories propose

Ask a model which counterfactuals would make one trial's trajectory a better example: kept as a proposal (`trajectories/proposals.jsonl`) until a person accepts it. Carried out in this process

```text
splinter trajectories propose [OPTIONS] --stage <STAGE> --slot <SLOT> --model <REF> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--model <REF>` (required): The model the proposing role is bound to (`brain:Qwen/Qwen3-4B`)
- `--author <NAME>`: Who asks (default: this controller's owner name)

#### splinter trajectories proposals

The project's counterfactual proposals (of one trial when named), each transformation with the counterfactual made when it was accepted

```text
splinter trajectories proposals [OPTIONS] [RUN]
```

Arguments:

- `<RUN>`: A run directory: list only the proposals of its trial named by --stage and --slot.

Options:

- `--stage <STAGE>`: The attempt stage.
- `--slot <SLOT>`: The slot.

#### splinter trajectories accept

Accept a proposal, or one transformation of it: each becomes a counterfactual of its trial that names the proposal (run it with `trajectories replay ID`)

```text
splinter trajectories accept [OPTIONS] <PROPOSAL>
```

Arguments:

- `<PROPOSAL>` (required): The proposal's identity.

Options:

- `--index <N>`: The transformation accepted, by its place (default: every one)
- `--author <NAME>`: Who accepts (default: this controller's owner name)

#### splinter trajectories batch

Counterfactuals over every trajectory of the project's runs that a filter keeps: a model's proposals (--propose), or a transformation that names no message applied to each (--apply). One factory item per trajectory; stopped, the same command continues without doing one twice

```text
splinter trajectories batch [OPTIONS]
```

Options:

- `--propose <REF>`: The model the proposing role is bound to.
- `--apply <KIND>`: The transformation applied to each (alternative-solution)
- `--reason <TEXT>`: Why (with --apply)
- `--filter <TERMS>`: Keep the trajectories whose fields match, as `trajectories list --filter` does.
- `--concurrency <N>`: How many trajectories are done at once. Default: `4`.
- `--detach`: Start the batch's run as a detached job and return once it is launched.
- `--author <NAME>`: Who asks (default: this controller's owner name)

### splinter curation

Grade and curate the working directory's project's recorded trajectories: grades apart from verification, curation examples from reviews, a decision model's proposals checked and kept until a person accepts them, its calibration on a labelled collection, and the review queue

```text
splinter curation [OPTIONS] <COMMAND>
```

Subcommands:

- [`grade`](#splinter-curation-grade) - Grade trajectories under a grading policy (`policies/NAME.yaml`)
- [`person-grade`](#splinter-curation-person-grade) - Record a person's grade of a trajectory, kept apart from the model's
- [`grades`](#splinter-curation-grades) - Every grade of the project, of one trace when given
- [`disagreements`](#splinter-curation-disagreements) - Where a person's and the model's latest grades under a grading policy disagree beyond its tolerance
- [`example`](#splinter-curation-example) - Keep a person's review of a trajectory (its latest approval or rejection and its messages' dispositions) as a curation example
- [`examples`](#splinter-curation-examples) - Every curation example of the project
- [`check`](#splinter-curation-check) - Check a grading or curation policy file, every problem named
- [`propose`](#splinter-curation-propose) - Propose a decision for each selected trajectory by the curation policy's decision model
- [`calibrate`](#splinter-curation-calibrate) - Calibrate a curation policy's decision model on a labelled collection none of its examples come from
- [`queue`](#splinter-curation-queue) - The review queue of a curation policy, by group
- [`accept`](#splinter-curation-accept) - Accept a proposal, written through the review and annotation files
- [`reject`](#splinter-curation-reject) - Reject a proposal
- [`change`](#splinter-curation-change) - Change a proposal
- [`dataset`](#splinter-curation-dataset) - Project a policy's reviewed examples into chat records that train a separate decision model through brain (`dataset.import`, then `model.train`)
- [`compare`](#splinter-curation-compare) - Hold a candidate decision model's calibration to a policy's criteria beside the current model's
- [`train-decision-model`](#splinter-curation-train-decision-model) - Train a decision model for a curation policy from its examples, without a recipe written by hand
- [`release-decision-model`](#splinter-curation-release-decision-model) - Release a trained decision model as its policy's decision model
- [`decision-models`](#splinter-curation-decision-models) - The decision models a curation policy was released with, in order

#### splinter curation grade

Grade trajectories under a grading policy (`policies/NAME.yaml`): the verifier and code criteria directly, or, when the policy grades a criterion by its model, a batch asking the model about each trajectory. Grades are appended to `curation/grades.jsonl`, never over an earlier one

```text
splinter curation grade [OPTIONS] --policy <POLICY> --run <RUN> --stage <STAGE>
```

Options:

- `--policy <POLICY>` (required): The grading policy, by name or path.
- `--run <RUN>` (required): The run directory.
- `--stage <STAGE>` (required): The attempt stage.
- `--filter <EXPR>`: Only the trials this filter matches, in `query trials`' grammar (`passed=true task~vim`)
- `--slot <SLOT>...`: Only this slot (`pass/task/index`); repeat for more.
- `--model <REF>`: The model reference the policy's role is bound to (a policy with model criteria needs one)
- `--concurrency <N>`: How many trajectories are asked about at once. Default: `4`.
- `--out <DIR>`: The batch's run directory, relative to the project.

#### splinter curation person-grade

Record a person's grade of a trajectory, kept apart from the model's

```text
splinter curation person-grade [OPTIONS] --policy <POLICY> --stage <STAGE> --slot <SLOT> --score <CRITERION=VALUE> --evidence <TEXT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--policy <POLICY>` (required): The grading policy, by name or path.
- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--score <CRITERION=VALUE>...` (required): A criterion's score, `CRITERION=VALUE`; repeat for more.
- `--evidence <TEXT>` (required): What the scores rest on.
- `--author <NAME>`: Who grades (default: this controller's owner name)

#### splinter curation grades

Every grade of the project, of one trace when given

```text
splinter curation grades [OPTIONS]
```

Options:

- `--trace <DIGEST>`: The trace's digest.

#### splinter curation disagreements

Where a person's and the model's latest grades under a grading policy disagree beyond its tolerance

```text
splinter curation disagreements [OPTIONS] --policy <POLICY>
```

Options:

- `--policy <POLICY>` (required): The grading policy, by name or path.

#### splinter curation example

Keep a person's review of a trajectory (its latest approval or rejection and its messages' dispositions) as a curation example

```text
splinter curation example [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--objective <OBJECTIVE>...`: An objective an approved trajectory suits (`sft`); repeat for more.
- `--grading <POLICY>`: The grading policy it was graded under.
- `--author <NAME>`: Who decided (default: this controller's owner name)

#### splinter curation examples

Every curation example of the project

```text
splinter curation examples [OPTIONS]
```

#### splinter curation check

Check a grading or curation policy file, every problem named

```text
splinter curation check [OPTIONS] <FILE>
```

Arguments:

- `<FILE>` (required): The policy file.

#### splinter curation propose

Propose a decision for each selected trajectory by the curation policy's decision model: a batch, stored as each completes, that a run again continues without asking about a trajectory twice

```text
splinter curation propose [OPTIONS] --policy <POLICY> --run <RUN> --stage <STAGE>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--run <RUN>` (required): The run directory.
- `--stage <STAGE>` (required): The attempt stage.
- `--filter <EXPR>`: Only the trials this filter matches, in `query trials`' grammar (`passed=true task~vim`)
- `--slot <SLOT>...`: Only this slot (`pass/task/index`); repeat for more.
- `--model <REF>`: The model reference the policy's role is bound to (`brain:Qwen/Qwen3-4B`, `hosted:org/name`; default: the decision model the policy was last released with)
- `--concurrency <N>`: How many trajectories are asked about at once. Default: `4`.
- `--out <DIR>`: The batch's run directory, relative to the project (default: `runs/curation/ID`)

#### splinter curation calibrate

Calibrate a curation policy's decision model on a labelled collection none of its examples come from: false acceptance and false rejection apart, agreement on admission and dispositions, each with its interval, held to the policy's criteria

```text
splinter curation calibrate [OPTIONS] --policy <POLICY> --run <RUN> --stage <STAGE>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--run <RUN>` (required): The run directory.
- `--stage <STAGE>` (required): The attempt stage.
- `--filter <EXPR>`: Only the trials this filter matches, in `query trials`' grammar (`passed=true task~vim`)
- `--slot <SLOT>...`: Only this slot (`pass/task/index`); repeat for more.
- `--model <REF>`: The model reference the policy's role is bound to (`brain:Qwen/Qwen3-4B`, `hosted:org/name`; default: the decision model the policy was last released with)
- `--concurrency <N>`: How many trajectories are asked about at once. Default: `4`.
- `--out <DIR>`: The batch's run directory, relative to the project (default: `runs/curation/ID`)

#### splinter curation queue

The review queue of a curation policy, by group

```text
splinter curation queue [OPTIONS] --policy <POLICY>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--group <GROUP>`: Only this group. Values: `unreviewed`, `approved`, `rejected`, `needs-replay`, `needs-person`, `conflicting`.

#### splinter curation accept

Accept a proposal, written through the review and annotation files; or, with --routine, every proposal of a policy no person must review

```text
splinter curation accept [OPTIONS] [PROPOSAL]
```

Arguments:

- `<PROPOSAL>`: The proposal's identity.

Options:

- `--routine`: Accept every proposal no person must review.
- `--policy <POLICY>`: The curation policy, for --routine.
- `--author <NAME>`: Who accepts (default: this controller's owner name)

#### splinter curation reject

Reject a proposal: the other admission is written as the person's decision and kept as a curation example

```text
splinter curation reject [OPTIONS] --reason <TEXT> <PROPOSAL>
```

Arguments:

- `<PROPOSAL>` (required): The proposal's identity.

Options:

- `--reason <TEXT>` (required): Why.
- `--author <NAME>`: Who rejects (default: this controller's owner name)

#### splinter curation change

Change a proposal: the person's own decision (a YAML or JSON file of `{admission: {decision, objectives}, messages: [{message, disposition, reason}], reason, needs_person}`) is written and kept as a curation example

```text
splinter curation change [OPTIONS] --decision <FILE> <PROPOSAL>
```

Arguments:

- `<PROPOSAL>` (required): The proposal's identity.

Options:

- `--decision <FILE>` (required): The decision file.
- `--author <NAME>`: Who changes it (default: this controller's owner name)

#### splinter curation dataset

Project a policy's reviewed examples into chat records that train a separate decision model through brain (`dataset.import`, then `model.train`); trajectories a calibration measured are left out

```text
splinter curation dataset [OPTIONS] --policy <POLICY> --out <DIR>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--out <DIR>` (required): The directory the records are written to, relative to the project; it must not exist.
- `--validation-share <SHARE>`: The share of examples held for validation. Default: `0.1`.
- `--seed <N>`: The seed of the split (drawn and printed when not given)

#### splinter curation compare

Hold a candidate decision model's calibration to a policy's criteria beside the current model's: released only when it meets them all on trajectories outside its training set

```text
splinter curation compare [OPTIONS] --policy <POLICY> --current <REF> --candidate <REF> --dataset <DIR>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--current <REF>` (required): The current model's reference.
- `--candidate <REF>` (required): The candidate's reference.
- `--dataset <DIR>` (required): The candidate's training set (a directory `curation dataset` wrote)

#### splinter curation train-decision-model

Train a decision model for a curation policy from its examples, without a recipe written by hand: the examples projected as `curation dataset` projects them (into `curation/decision-models/ID/`), and a generated recipe (`dataset.import`, then `model.train` from --base) started as a detached job; `curation release-decision-model --model DIR` takes the candidate once it ends

```text
splinter curation train-decision-model [OPTIONS] --policy <POLICY> --base <REF>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--base <REF>` (required): The base model (`brain:Qwen/Qwen3-4B`)
- `--method <METHOD>`: The method: `lora` (an adapter over the base) or `full` (every weight, as brain's `full_train`; no rank, and the precision is brain's `train_precision`) Default: `lora`.
- `--rank <N>`: The adapter's rank (`lora` only)
- `--learning-rate <LR>`: The peak learning rate.
- `--steps <N>`: The budget in optimiser steps.
- `--epochs <N>`: The budget in passes over the records, in place of --steps.
- `--precision <FORMAT>`: What the base is held in while an adapter trains (`bf16`, `int8`, ...); for `full`, what each trained parameter is stored as (`state=int8,sr=on`)
- `--max-block <TOKENS>`: The longest training row, in tokens.
- `--grad-accum <N>`: Records averaged into one optimiser step.
- `--eval-every <N>`: Optimiser steps between evaluations of the monitoring records.
- `--checkpoint-every <N>`: Optimiser steps between the saved states an interrupted run continues from (brain's interval when not given)
- `--seed <N>`: The training seed (drawn and printed when not given)
- `--validation-share <SHARE>`: The share of examples held for validation. Default: `0.1`.
- `--split-seed <N>`: The seed of the split into training and validation records (drawn and printed when not given)
- `--plan`: Print the generated recipe and what brain checked, and run nothing.

#### splinter curation release-decision-model

Release a trained decision model as its policy's decision model: its adapter served as the policy's role (`champion:DIR#model`), calibrated on the labelled collection selected, compared with the current decision model, and released only when it meets every criterion on trajectories it was not trained on (exit 1 otherwise)

```text
splinter curation release-decision-model [OPTIONS] --policy <POLICY> --model <DIR> --run <RUN> --stage <STAGE>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.
- `--model <DIR>` (required): The decision model's directory (`curation/decision-models/ID`)
- `--run <RUN>` (required): The run directory.
- `--stage <STAGE>` (required): The attempt stage.
- `--filter <EXPR>`: Only the trials this filter matches, in `query trials`' grammar (`passed=true task~vim`)
- `--slot <SLOT>...`: Only this slot (`pass/task/index`); repeat for more.
- `--current <REF>`: The current decision model's reference (default: the one the policy was last released with)
- `--concurrency <N>`: How many trajectories are asked about at once. Default: `4`.
- `--author <NAME>`: Who releases it (default: this controller's owner name)

#### splinter curation decision-models

The decision models a curation policy was released with, in order; the last is the one its batches ask when no model is named

```text
splinter curation decision-models [OPTIONS] --policy <POLICY>
```

Options:

- `--policy <POLICY>` (required): The curation policy, by name or path.

### splinter query

Read factory runs as typed, paginated data: runs, stages, trials, one trial with its trace, dataset records, training progress, evaluations and events. With --json or --yaml, what a script or an agent reads a run's state with

```text
splinter query [OPTIONS] <COMMAND>
```

Subcommands:

- [`project`](#splinter-query-project) - The project in a directory (default
- [`runs`](#splinter-query-runs) - The run directories under the given roots (default
- [`stages`](#splinter-query-stages) - A run's stages
- [`trials`](#splinter-query-trials) - An attempt stage's trials, by page, filtered
- [`trial`](#splinter-query-trial) - One trial with its trace read into steps
- [`records`](#splinter-query-records) - A dataset stage's records, by page, each with the trial, slot and trace it was made from and which messages it supervises
- [`progress`](#splinter-query-progress) - A training stage's progress
- [`evaluations`](#splinter-query-evaluations) - A run's evaluations
- [`compare`](#splinter-query-compare) - Two or more runs compared evaluation by evaluation
- [`compute`](#splinter-query-compute) - Where a run ran, as its records say
- [`costs`](#splinter-query-costs) - What each candidate of a run cost
- [`loop`](#splinter-query-loop) - A loop's generations (`splinter loop run --out DIR`)
- [`study`](#splinter-query-study) - A study's arms (`splinter study run STUDY --out DIR`) in its order
- [`probe`](#splinter-query-probe) - A probe's result (`splinter probe RUN --out DIR`), read again from its run and the run it forked
- [`view`](#splinter-query-view) - The project's saved views (views/NAME.yaml, `splinter.view/v1`)
- [`events`](#splinter-query-events) - A run's event log from a line on

#### splinter query project

The project in a directory (default: the working directory): what its splinter.yaml pins (run roots, state root, job attempt root, bindings), and every run under its run roots with the verdict `project status` gives it, why, and the job that runs its controller

```text
splinter query project [OPTIONS] [DIR]
```

Arguments:

- `<DIR>`: The project directory.

#### splinter query runs

The run directories under the given roots (default: the working directory), each with its recipe, its stages by state, when it last changed and its controller lease

```text
splinter query runs [OPTIONS] [DIR]...
```

Arguments:

- `<DIR>...`: The roots searched, each to a few levels deep.

#### splinter query stages

A run's stages: each with its operation, state, where its product came from (ran, reused, imported by fork, halted, waiting, running, failed), timings and product digest

```text
splinter query stages [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

#### splinter query trials

An attempt stage's trials, by page, filtered: terms separated by spaces, all of which hold, each FIELD OP VALUE with fields grade (passed, failed, uncounted), status, task, model (= != ~), guided (true, false), duration (seconds, or with s, m or h), tokens and interventions (corrections a person sent while it ran) (= != \< \<= \> \>=), for example 'grade=failed duration\>5m' or 'interventions\>0'

```text
splinter query trials [OPTIONS] --stage <STAGE> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage, or with --arm the evaluation stage.
- `--arm <ARM>`: The evaluation arm whose trials to read, from the product the evaluation's result names. Values: `baseline`, `candidate`.
- `--filter <EXPR>`: Which trials.
- `--page <N>`: The page, from 1. Default: `1`.
- `--page-size <K>`: Items per page. Default: `50`.

#### splinter query trial

One trial with its trace read into steps: role, content, tool calls with arguments and results, timestamps and usage

```text
splinter query trial [OPTIONS] --stage <STAGE> --slot <SLOT> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The attempt stage, or with --arm the evaluation stage.
- `--arm <ARM>`: The evaluation arm the trial is of. Values: `baseline`, `candidate`.
- `--slot <SLOT>` (required): The slot, as a trial names it (`pass/task/index`)
- `--attempt <N>`: An earlier attempt at the slot (default: the one that finished it)
- `--page <N>`: The page, from 1. Default: `1`.
- `--page-size <K>`: Items per page. Default: `50`.

#### splinter query records

A dataset stage's records, by page, each with the trial, slot and trace it was made from and which messages it supervises

```text
splinter query records [OPTIONS] --dataset <NAME> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--dataset <NAME>` (required): The dataset stage.
- `--validation`: The validation records instead of the training records.
- `--page <N>`: The page, from 1. Default: `1`.
- `--page-size <K>`: Items per page. Default: `50`.

#### splinter query progress

A training stage's progress: each step brain reported, committed or still training

```text
splinter query progress [OPTIONS] --stage <STAGE> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The training stage.
- `--page <N>`: The page, from 1. Default: `1`.
- `--page-size <K>`: Items per page. Default: `50`.

#### splinter query evaluations

A run's evaluations: decision, arms, paired outcomes and the interval of the per-task difference (a protected one's signed aggregate)

```text
splinter query evaluations [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--seed <N>`: The seed of the bootstrap intervals; a fresh one is drawn and printed when none is given.

#### splinter query compare

Two or more runs compared evaluation by evaluation: each run's measures with their intervals, and for every pair of runs either the candidates paired per task or every difference (task set, plan, seed, baseline, the candidate's base, protocol) that makes them incomparable

```text
splinter query compare [OPTIONS] <RUN> <RUN>...
```

Arguments:

- `<RUN>...` (required): The run directories.

Options:

- `--seed <N>`: The seed of the bootstrap intervals; a fresh one is drawn and printed when none is given.

#### splinter query compute

Where a run ran, as its records say: the jobs that ran its controller (launcher, nodes, ranks, every attempt's state), each training stage's devices, the brain servers its stages reached and its baseline record; a kind it recorded nothing of says so. Nothing is sampled live

```text
splinter query compute [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

#### splinter query costs

What each candidate of a run cost: its training stage's devices and its arm of every evaluation of it (attempts, tokens, provider cost, seconds); a total any trial did not record is absent, never 0

```text
splinter query costs [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

#### splinter query loop

A loop's generations (`splinter loop run --out DIR`): each generation's run, release, what it decided on its own held-out tasks and on retention, and its evaluations

```text
splinter query loop [OPTIONS] <DIR>
```

Arguments:

- `<DIR>` (required): The loop's directory.

Options:

- `--seed <N>`: The seed of the bootstrap intervals; a fresh one is drawn and printed when none is given.

#### splinter query study

A study's arms (`splinter study run STUDY --out DIR`) in its order: each cell with the axis values that make it, its run once run, and its evaluations

```text
splinter query study [OPTIONS] --out <DIR> <STUDY>
```

Arguments:

- `<STUDY>` (required): The study, relative to the task repository.

Options:

- `--out <DIR>` (required): The study's directory.
- `--seed <N>`: The seed of the bootstrap intervals; a fresh one is drawn and printed when none is given.

#### splinter query probe

A probe's result (`splinter probe RUN --out DIR`), read again from its run and the run it forked: whether the knob moved its variable, and each evaluation, probe against control

```text
splinter query probe [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The probe's run directory.

Options:

- `--seed <N>`: The seed of the bootstrap intervals; a fresh one is drawn and printed when none is given.

#### splinter query view

The project's saved views (views/NAME.yaml, `splinter.view/v1`): named queries of trials, records or stages over its runs

```text
splinter query view [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-query-view-list) - Every saved view of the project, each with why it does not load when it does not
- [`show`](#splinter-query-view-show) - One saved view, as saved
- [`run`](#splinter-query-view-run) - The rows a saved view lists, by page
- [`save`](#splinter-query-view-save) - Check a view and save it as views/NAME.yaml, whole or not at all, replacing one of that name

##### splinter query view list

Every saved view of the project, each with why it does not load when it does not

```text
splinter query view list [OPTIONS]
```

##### splinter query view show

One saved view, as saved

```text
splinter query view show [OPTIONS] <NAME>
```

Arguments:

- `<NAME>` (required): The view's name.

##### splinter query view run

The rows a saved view lists, by page

```text
splinter query view run [OPTIONS] <NAME>
```

Arguments:

- `<NAME>` (required): The view's name.

Options:

- `--page <N>`: The page, from 1. Default: `1`.
- `--page-size <K>`: Items per page. Default: `50`.

##### splinter query view save

Check a view and save it as views/NAME.yaml, whole or not at all, replacing one of that name

```text
splinter query view save [OPTIONS] --kind <KIND> <NAME>
```

Arguments:

- `<NAME>` (required): The view's name: letters, digits, `.`, `_` and `-`.

Options:

- `--kind <KIND>` (required): What it lists. Values: `trials`, `records`, `stages`.
- `--run <DIR>...`: A run directory it reads, relative to the project (repeat for more); every run under the project's run roots when none is given.
- `--recipe <NAME>`: Only runs of this recipe.
- `--stage <STAGE>`: A trials view's attempt stage (or evaluation arm)
- `--dataset <NAME>`: A records view's dataset stage.
- `--validation`: A records view of the validation records.
- `--filter <EXPR>`: A trials view's filter, as `query trials --filter` takes it.
- `--sort <COLUMN>...`: A column to sort by, `-` prefixed for descending (repeat for more, in order)
- `--column <COLUMN>...`: A column to show (repeat for more, in order); the kind's defaults when none is given.

#### splinter query events

A run's event log from a line on; pass back the `next` line printed to follow it

```text
splinter query events [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--since <N>`: The first line to read, from 0. Default: `0`.
- `--limit <K>`: The most events to read. Default: `50`.

### splinter report

Print a factory run's report

```text
splinter report [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

### splinter export

Write a factory run's products as a portable bundle

```text
splinter export [OPTIONS] --out <FILE> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--out <FILE>` (required): The bundle to write (`.tar.zst`)

### splinter index

File a factory run's trials in the experience database (an optional index across runs; the run's products stay its record)

```text
splinter index [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

### splinter play

Play one session of a factory run's interactive pass on this terminal; the run is then continued, so the session reaches the dataset and what is trained on it

```text
splinter play [OPTIONS] --stage <STAGE> --task <TASK> <RUN>
```

Arguments:

- `<RUN>` (required): The run directory.

Options:

- `--stage <STAGE>` (required): The interactive attempt stage (`interactive: true` in the recipe), by its id.
- `--task <TASK>` (required): The task to play, by its id in the collection.
- `--continue <SESSION>`: Continue the conversation of this earlier session of the stage (its number); the earlier session is left as it is.
- `--no-run`: Only play: do not run the recipe again afterwards (the next `resume` takes the session in)

### splinter attempts

The attempts running now: listed with their live sessions, followed, corrected and attached to through sven

```text
splinter attempts [OPTIONS] <COMMAND>
```

Subcommands:

- [`live`](#splinter-attempts-live) - The attempts running now in the given runs (else every run of the project), as their worker recorded them
- [`follow`](#splinter-attempts-follow) - Follow one running attempt's session until its run ends
- [`correct`](#splinter-attempts-correct) - Send a correction to one running attempt
- [`attach`](#splinter-attempts-attach) - Hand this terminal to one running attempt's session in sven's full-screen interface (`sven attach --tui`)

#### splinter attempts live

The attempts running now in the given runs (else every run of the project), as their worker recorded them: each with its session's id and socket and whether it is live, gone (with why) or never served a live session (with why). An attempt without a result is never shown as a success

```text
splinter attempts live [OPTIONS] [RUN]...
```

Arguments:

- `<RUN>...`: The run directories; none: every run of the project.

#### splinter attempts follow

Follow one running attempt's session until its run ends: its messages, tool calls and results, tokens and state, one line each. Read-only; Ctrl-C stops following and the attempt goes on

```text
splinter attempts follow [OPTIONS] <RUN> <ATTEMPT>
```

Arguments:

- `<RUN>` (required): The run directory.
- `<ATTEMPT>` (required): The attempt, as `attempts live` names it (`stage/task#slot.attempt`, or `stage/task#slot` for the slot's latest attempt)

#### splinter attempts correct

Send a correction to one running attempt: one line that steers the turn it is running (or is its next message when none runs). Sven records it in the attempt's trajectory as a person's intervention

```text
splinter attempts correct [OPTIONS] <RUN> <ATTEMPT> <TEXT>
```

Arguments:

- `<RUN>` (required): The run directory.
- `<ATTEMPT>` (required): The attempt, as `attempts live` names it (`stage/task#slot.attempt`, or `stage/task#slot` for the slot's latest attempt)
- `<TEXT>` (required): The correction: one line.

#### splinter attempts attach

Hand this terminal to one running attempt's session in sven's full-screen interface (`sven attach --tui`); detaching gives it back and the attempt goes on. The same session: never a second agent

```text
splinter attempts attach [OPTIONS] <RUN> <ATTEMPT>
```

Arguments:

- `<RUN>` (required): The run directory.
- `<ATTEMPT>` (required): The attempt, as `attempts live` names it (`stage/task#slot.attempt`, or `stage/task#slot` for the slot's latest attempt)

### splinter doctor

Check that a run can start here: the state root is writable with room to spare, the policy's weights fit on a GPU, and every role's model resolves to weights on disk. Loads no model and uses no network. Exits 1 when a check fails

```text
splinter doctor [OPTIONS]
```

### splinter serve

Start the brain servers (one per usable node of a multi-node allocation, else one here), print where they are and keep them until interrupted

```text
splinter serve [OPTIONS]
```

### splinter baseline

Print the `baseline-v1` record of what a registered run runs on: the three commits, toolchain, binaries, model and tokenizer digests, seeds and hardware

```text
splinter baseline [OPTIONS]
```

Options:

- `--brain-bin <FILE>`: The brain binary the models are served with; its digest and version are recorded.
- `--model <DIR>...`: A model directory (or a GGUF file's directory) to record by file digest, with its tokenizer; repeatable. Hashing a large model takes minutes.
- `--exam-seed <N>`: The registered exam seed, recorded as given.
- `--training-seed <N>`: The registered training seed, recorded as given.
- `--require-clean`: Exit 1 and say why when the tree is dirty, a commit is unknown or the binary could not be digested.

### splinter source

Capture and inspect sources

```text
splinter source [OPTIONS] <COMMAND>
```

Subcommands:

- [`add`](#splinter-source-add) - Capture a file (a document), a directory (a repository) or cmd:COMMAND
- [`list`](#splinter-source-list) - List the stored sources
- [`show`](#splinter-source-show) - Show one stored source

#### splinter source add

Capture a file (a document), a directory (a repository) or cmd:COMMAND... (a command run), and store it. URLs are refused

```text
splinter source add [OPTIONS] <PATH|cmd:COMMAND...>...
```

Arguments:

- `<PATH|cmd:COMMAND...>...` (required): PATH, or cmd: followed by the command and its arguments.

Options:

- `--usage-policy <POLICY>`: The usage policy the content is under: redistributable, research_only, noncommercial, restricted_DUA or unknown. Without it the terms are unstated, which no release can be distributed under. The policy is part of the source's identity.

#### splinter source list

List the stored sources

```text
splinter source list [OPTIONS]
```

#### splinter source show

Show one stored source

```text
splinter source show [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): The source's id, or a unique prefix of it.

### splinter env

Compile a learning objective into validated, versioned training environments: classify how each skill can be verified, generate and admit environments, red-team their verifiers

```text
splinter env [OPTIONS] <COMMAND>
```

Subcommands:

- [`classify`](#splinter-env-classify) - Say how each skill of an objective could be verified (an objective check, a proxy, a calibrated judge or human evidence), with the reasons and the plugin that would build it
- [`plugins`](#splinter-env-plugins) - List the environment plugins, their difficulty knobs and what each verifies by
- [`compile`](#splinter-env-compile) - Compile an objective into environments
- [`list`](#splinter-env-list) - List the environments in a store with their status
- [`show`](#splinter-env-show) - Show one environment's admission report
- [`export`](#splinter-env-export) - Write an environment's stored instances of one split as Harbor task folders, one directory each under --out, for a run that needs them on disk (`make env/measure`)
- [`band`](#splinter-env-band) - Record a base policy's measured pass rate on an environment's dev instances and judge it

#### splinter env classify

Say how each skill of an objective could be verified (an objective check, a proxy, a calibrated judge or human evidence), with the reasons and the plugin that would build it. Builds nothing

```text
splinter env classify [OPTIONS] <--text <TEXT>|--file <FILE>>
```

Options:

- `--text <TEXT>`: The objective in plain language; each line is one skill.
- `--file <FILE>`: A file holding the objective; each line is one skill.
- `--source <PATH>...`: A source the objective rests on (a document, a repository); repeat for more. A skill about a document is only built when a source is given.
- `--constraint <TEXT>...`: What must hold of any environment built (a language, that real ratings or a calibration set exist); repeat for more.

#### splinter env plugins

List the environment plugins, their difficulty knobs and what each verifies by

```text
splinter env plugins [OPTIONS]
```

#### splinter env compile

Compile an objective into environments: a difficulty ladder per skill that has a plugin, each sampled, held to the admission gates and the verifier red team, and stored with its report. A beaten verifier is quarantined; an environment whose gates pass waits for its base pass rate (`env band`) before it may enter a campaign

```text
splinter env compile [OPTIONS] <--text <TEXT>|--file <FILE>>
```

Options:

- `--text <TEXT>`: The objective in plain language; each line is one skill.
- `--file <FILE>`: A file holding the objective; each line is one skill.
- `--source <PATH>...`: A source the objective rests on (a document, a repository); repeat for more. A skill about a document is only built when a source is given.
- `--constraint <TEXT>...`: What must hold of any environment built (a language, that real ratings or a calibration set exist); repeat for more.
- `--store <DIR>`: The store to write; default `environments` under the state root.
- `--environments <N>`: How many environments to build at most, across all skills. Default: `4`.
- `--instances <N>`: How many train and how many dev instances each environment is drawn for and tested on. Default: `4`.
- `--seed <N>`: The seed the samples are drawn from; drawn and printed when absent.
- `--repositories <DIR>`: The directory of repositories with their test suites (the `tasks/` directory: a `catalog.toml` and one directory each); enables the repository plugin on real projects.
- `--emulator <FILE>`: The emulator binary (`vemu`), run as a command and never modified; enables the firmware plugin.
- `--documents <DIR>`: A directory of Markdown or text documents to compile questions from (at least three: train and dev never share one); enables the document plugin. Name the same directory with --source so a document skill is built.

#### splinter env list

List the environments in a store with their status

```text
splinter env list [OPTIONS]
```

Options:

- `--store <DIR>`: The store; default `environments` under the state root.

#### splinter env show

Show one environment's admission report: every gate, the attacks that beat the verifier, the base pass rate

```text
splinter env show [OPTIONS] <ENV-ID>
```

Arguments:

- `<ENV-ID>` (required): The environment's id.

Options:

- `--store <DIR>`: The store; default `environments` under the state root.

#### splinter env export

Write an environment's stored instances of one split as Harbor task folders, one directory each under --out, for a run that needs them on disk (`make env/measure`). The folders are a working copy: remove them when the run is done, the store keeps the instances

```text
splinter env export [OPTIONS] --out <DIR> <ENV-ID>
```

Arguments:

- `<ENV-ID>` (required): The environment's id.

Options:

- `--split <train|dev>`: The split to write. Default: `dev`.
- `--out <DIR>` (required): The directory to write into (it must not hold files yet)
- `--store <DIR>`: The store; default `environments` under the state root.

#### splinter env band

Record a base policy's measured pass rate on an environment's dev instances and judge it: inside the band the environment is admitted to campaigns, outside it is rejected with the direction to turn the difficulty knobs

```text
splinter env band [OPTIONS] --model <NAME> --attempts <N> --passes <N> <ENV-ID>
```

Arguments:

- `<ENV-ID>` (required): The environment's id.

Options:

- `--model <NAME>` (required): Who was measured (a model and its serving settings)
- `--attempts <N>` (required): How many attempts were made.
- `--passes <N>` (required): How many of them were graded solved.
- `--store <DIR>`: The store; default `environments` under the state root.

### splinter objects

Knowledge objects (rules, thresholds, deadlines, exceptions, facts, procedure steps) a model proposes from documents, admitted by code

```text
splinter objects [OPTIONS] <COMMAND>
```

Subcommands:

- [`propose`](#splinter-objects-propose) - Ask a model for the typed objects each document of a directory states, one document at a time in date order

#### splinter objects propose

Ask a model for the typed objects each document of a directory states, one document at a time in date order. Admission is code: a quote must be verbatim in its document, every number in an object must be in its quote, names must be identifiers (and outcomes in --outcomes when given), and objects the documents' headers (authority, date, version) cannot separate stay flagged as conflicts. A reply with refused proposals is sent back with the reasons, up to --repairs times. Writes the pack as JSON

```text
splinter objects propose [OPTIONS] --out <FILE> <DIR>
```

Arguments:

- `<DIR>` (required): A directory of Markdown documents; a `---` header may give `authority`, `version` and `date`.

Options:

- `--out <FILE>` (required): Where the pack is written.
- `--pack-id <ID>`: The pack's name. Default: `pack`.
- `--outcomes <NAME,...>...`: The outcomes a rule may conclude, comma separated; open when absent.
- `--repairs <N>`: How many times a reply with refused proposals is sent back, per document. Default: `2`.
- `--single-pass`: Ask for every kind in one pass instead of one pass per family of kinds (limits and exceptions, formulas, periods and steps, facts and tables, behaviour). One pass per family finds far more; one pass is quicker.
- `--no-examples`: Leave out the worked example, from an unrelated domain, that each pass shows the model.
- `--chunk-words <WORDS>`: Put each document in runs of paragraphs of at most this many words, one run at a time.
- `--policy <REF>`: The model asked. Default: `policy:default`.

### splinter experiment

Check an experiment plan: which families each generation trains on, which earlier ones it is held to, which are the sealed final exam

```text
splinter experiment [OPTIONS] <COMMAND>
```

Subcommands:

- [`check`](#splinter-experiment-check) - Validate a plan against the catalog of families and show its schedule

#### splinter experiment check

Validate a plan against the catalog of families and show its schedule: families disjoint by domain, no sealed family scheduled for training or retention, retention only on families an earlier generation trained. A plan that is not valid is refused with every violation. A valid plan records its sealed final exam in the state root, so a later run that is not given the plan cannot read those families either

```text
splinter experiment check [OPTIONS] <PLAN>
```

Arguments:

- `<PLAN>` (required): The plan file.

Options:

- `--catalog <FILE>`: The catalog of families (default: catalog.toml beside the plan)

### splinter absorb

Learn from the sessions you held with an agent: take them in, extract what you taught, teach it from many records, train again from the base and release only if every claim the champion answered still is and a new one is

```text
splinter absorb [OPTIONS] <SESSIONS>...
```

Arguments:

- `<SESSIONS>...` (required): ATIF files, or directories searched for *.atif.json.

Options:

- `--redact`: Remove the secrets recognised in the sessions before they are stored; off unless given.
- `--usage-policy <POLICY>`: The usage policy of sessions that carry no usage record, such as your own (redistributable, research_only, noncommercial, restricted_DUA or unknown); a record's terms can only be narrowed by it. Without it such sessions are under unknown terms and nothing is trained on them.
- `--policy <REF>`: The policy to update: a release is made under its alias. Default: `policy:default`.
- `--generator <REF>`: The model that proposes claims and writes their paraphrases and forms (default: the policy)
- `--teacher <REF>`: The model that answers with the claim in front of it, as the policy would (default: the policy)
- `--judge <REF>`: A model that decides the answers the claim's terms cannot, whether a later claim supersedes, reinforces or is apart from an earlier one, and whether the person's words assert a claim's statement; another model than the teacher, the generator and the policy.
- `--entail`: Whether the judge also refuses a claim whose cited words do not assert its statement (`--entail=false` turns it off); it applies when a judge is configured. Values: `true`, `false`.
- `--passes <N>`: How many times each session is read for claims, in different orders; only a claim every pass proposed is ruled on. Default: `2`.
- `--paraphrases <N>`: Differently worded questions written per claim; a third of them are kept out of training as the claim's own stopping and gate set. Default: `12`.
- `--rehearsal-share <SHARE>`: The share of the training draws that are the base's own answers to general tasks, in [0, 1); 0 turns it off. Default: `0.25`.
- `--rehearsal-seed <N>`: The seed the rehearsal's form tasks are built with [default: drawn and printed]
- `--epochs <N>`: The most passes over the night's records. Default: `6`.
- `--steps <N>`: The step budget, in place of --epochs.
- `--rank <N>`: LoRA rank of the adapter. Default: `8`.
- `--lr <LR>`: The peak learning rate [default: 0.0002]
- `--alpha <A>`: The LoRA alpha, the update scaled by alpha / rank [default: 2 x the rank]
- `--weight-decay <WD>`: The AdamW weight decay on the adapter's matrices [default: 0]
- `--continue-from-release`: Continue the current release on the claims not yet absorbed, with a replay of earlier releases' records, instead of training again from the base on every live claim. An ablation: the default makes supersession and forgetting exact.
- `--replay-fraction <F>`: With --continue-from-release, the fraction of each earlier release's records replayed. Default: `0.25`.
- `--subjects <FILE>...`: Files (JSON Lines of {"id", "terms"}) saying what the facts the sessions are known to be about (`extra.absorb_subject` of their trajectory) look like in a statement; the report then says whether the claims cover them.
- `--sealed-probes <FILE>...`: Files of sealed probes (JSON Lines of {"question", "reference"?, "name"?}): a training record containing a probe's question, or an 8-word run of a probe beyond its claim's statement, is refused. The gate never reads them.
- `--stance-pairs <N>`: The preference pairs the stance pass trains on after the supervised candidate: facts held against a confident falsehood, a statement accepted without support invented for it, questions nobody could answer declined. Derived afresh each night from the live claims, split evenly over the three kinds and bounded to half the night's records. Default: `96`.
- `--stance-beta <BETA>`: The DPO temperature of the stance pass [default: brain's]
- `--stance-tries <N>`: The replies drawn before a stance pair is given up for want of a reply to reject. Default: `8`.
- `--no-stance`: Train no stance pass: the supervised candidate is the night's.
- `--consolidate-after-records <N>`: Consolidate the generation into the weights once its claims hold more trained records than this: retraining the adapter from the base each night has become impractical, so a full checkpoint becomes the next generation's base and its claim set starts empty. Default: `2000`.
- `--no-consolidate`: Never consolidate: the generation's claims accumulate.
- `--consolidate-mode <MODE>`: How a due consolidation takes the generation in: `full` trains every weight, `merge` folds the adapter in. Default: `full`.
- `--retention-replay-share <SHARE>`: The share of the training draws that are records of the claims the generation's base already holds, in [0, 1) Default: `0.25`.
- `--dry-run`: Stop after the claims are extracted and ruled on; train nothing.
- `--no-release`: Stop at the trained candidate: do not run the gate.

### splinter consolidate

Take the generation the policy is in into the weights: a full checkpoint, trained from the generation's base on its claims (or the adapter folded in), gated against the release in use, becomes the base of the next generation, whose claim set starts empty. The claims it holds must keep being answered at every release after

```text
splinter consolidate [OPTIONS]
```

Options:

- `--policy <REF>`: The policy to consolidate: the checkpoint is released under its alias. Default: `policy:default`.
- `--mode <MODE>`: `full` trains every weight of the generation's base on the claims' records, beside a sample of the records of the claims the base already holds and the base's own answers; `merge` folds the adapter into the base's weights and trains nothing (the only mode that fits a model whose weights and gradients do not fit the cards) Default: `full`.
- `--from <RELEASE>`: The release to consolidate, by id or unique prefix (default: the one the policy points at)
- `--rehearsal-share <SHARE>`: The share of the training draws that are the base's own answers to general tasks, in [0, 1); 0 turns it off. Full mode only. Default: `0.25`.
- `--rehearsal-seed <N>`: The seed the rehearsal's form tasks are built with [default: drawn and printed]
- `--retention-replay-share <SHARE>`: The share of the training draws that are records of the claims the base already holds, in [0, 1). Full mode only. Default: `0.25`.
- `--epochs <N>`: The most passes over the records. Full mode only. Default: `6`.
- `--steps <N>`: The step budget, in place of --epochs. Full mode only.
- `--lr <LR>`: The peak learning rate [default: 0.00001]
- `--sealed-probes <FILE>...`: Files of sealed probes (JSON Lines of {"question", "reference"?, "name"?}): a training record containing one is refused.
- `--no-release`: Gate the checkpoint but do not release it: it is not kept.

### splinter improve

Choose how to improve an agent on a target capability from what each way was measured to do, net of what it costs: more samples, another episode protocol, a trained candidate, or no change

```text
splinter improve [OPTIONS] <EXPERIMENT>...
```

Arguments:

- `<EXPERIMENT>...` (required): Improvement experiments, each a TOML file: the capability (a task set), the incumbent, the interventions to consider (more samples, another episode protocol, retrieval from stored sources, a trained candidate, no change) and what a success is worth. Each intervention is measured against the incumbent on the same tasks, those that train nothing first, and the one with the greatest net value is chosen, or none; nothing is applied. The report says whether training is permitted: only when a harness or retrieval arm was measured and none of the arms that train nothing is worth applying.

Options:

- `--compare-fixed`: Beside the choices, what applying one intervention to every experiment would have come to.
- `--decision <FILE>`: Write the decision of the one experiment given here as an improvement decision file (`splinter.improvement-decision/1`): what it means for training the capability. A learning-factory recipe's `model.train` stage names it as `improvement: FILE` and trains only when it permits training.

### splinter session

Take in recorded agent sessions; with --redact, recognised secrets removed

```text
splinter session [OPTIONS] <COMMAND>
```

Subcommands:

- [`add`](#splinter-session-add) - Take recorded agent sessions in as sources
- [`list`](#splinter-session-list) - List the stored sessions

#### splinter session add

Take recorded agent sessions in as sources: ATIF files, or directories searched for *.atif.json. Each is validated, refused with the reason when it cannot be rendered as training conversations, stripped of secrets (keys, tokens, passwords, private keys) and stored once by content; the same file again changes nothing. Exits 1 when any file was refused

```text
splinter session add [OPTIONS] <PATH>...
```

Arguments:

- `<PATH>...` (required): ATIF files, or directories of them.

Options:

- `--max-bytes <BYTES>`: The largest session file taken, in bytes. Default: `67108864`.
- `--redact`: Remove the secrets recognised in a session before it is stored (private keys, values assigned to secret names, tokens known by their shape). Off unless given: the filter recognises shapes, and ordinary words about a password have one too.
- `--usage-policy <POLICY>`: The usage policy of a session that carries no usage record, such as your own: redistributable, research_only, noncommercial, restricted_DUA or unknown. A session with a record keeps the record's terms, which this can only narrow. Without it a session is taken under unknown terms: it is stored, and nothing is trained on it. Part of the source's identity.

#### splinter session list

List the stored sessions

```text
splinter session list [OPTIONS]
```

### splinter withdraw

Take back what was taken in: a grant, a session file or a source. No dataset built afterwards contains it

```text
splinter withdraw [OPTIONS] <COMMAND>
```

Subcommands:

- [`grant`](#splinter-withdraw-grant) - Withdraw every session taken in under a grant
- [`session`](#splinter-withdraw-session) - Withdraw one session file, named by its path or, when the file is gone, by the sha256:
- [`source`](#splinter-withdraw-source) - Withdraw one stored source (a document, a repository, a command's capture or a session)
- [`list`](#splinter-withdraw-list) - List every withdrawal on record
- [`erase`](#splinter-withdraw-erase) - Erase what every withdrawal covers
- [`affected`](#splinter-withdraw-affected) - List every dataset, candidate and release made from the data a grant, a session file or a source covers, whether it is withdrawn or not

#### splinter withdraw grant

Withdraw every session taken in under a grant. Datasets built from now on contain none of it and count what they left out; datasets and models made before keep what they hold, which nothing here removes

```text
splinter withdraw grant [OPTIONS] <GRANT-REF>
```

Arguments:

- `<GRANT-REF>` (required): The grant reference the sessions' usage records name.

Options:

- `--reason <TEXT>`: Why, for the record.

#### splinter withdraw session

Withdraw one session file, named by its path or, when the file is gone, by the sha256:... digest of its bytes

```text
splinter withdraw session [OPTIONS] <FILE|DIGEST>
```

Arguments:

- `<FILE|DIGEST>` (required): The file, or the digest of its bytes.

Options:

- `--reason <TEXT>`: Why, for the record.

#### splinter withdraw source

Withdraw one stored source (a document, a repository, a command's capture or a session)

```text
splinter withdraw source [OPTIONS] <SOURCE-ID>
```

Arguments:

- `<SOURCE-ID>` (required): The source's id, or a unique prefix of it.

Options:

- `--reason <TEXT>`: Why, for the record.

#### splinter withdraw list

List every withdrawal on record

```text
splinter withdraw list [OPTIONS]
```

#### splinter withdraw erase

Erase what every withdrawal covers: the stored session sources, the experiences taken in from them (their graph and annotations) and the records files of the datasets that held them, physically, keeping the withdrawals and lineage metadata. Releases trained on the data are listed, flagged and left in place: nothing is unlearned. Without --apply it only lists what would be erased. Run it with nothing else using the state: a packed database is repacked

```text
splinter withdraw erase [OPTIONS]
```

Options:

- `--apply`: Erase, rather than list.

#### splinter withdraw affected

List every dataset, candidate and release made from the data a grant, a session file or a source covers, whether it is withdrawn or not: what a withdrawal leaves holding it

```text
splinter withdraw affected [OPTIONS] <COMMAND>
```

Subcommands:

- [`grant`](#splinter-withdraw-affected-grant) - Everything taken in under a grant
- [`session`](#splinter-withdraw-affected-session) - One session file, by its path or the sha256:
- [`source`](#splinter-withdraw-affected-source) - One stored source

##### splinter withdraw affected grant

Everything taken in under a grant

```text
splinter withdraw affected grant [OPTIONS] <GRANT-REF>
```

Arguments:

- `<GRANT-REF>` (required): The grant reference the sessions' usage records name.

##### splinter withdraw affected session

One session file, by its path or the sha256:... digest of its bytes

```text
splinter withdraw affected session [OPTIONS] <FILE|DIGEST>
```

Arguments:

- `<FILE|DIGEST>` (required): The file, or the digest of its bytes.

##### splinter withdraw affected source

One stored source

```text
splinter withdraw affected source [OPTIONS] <SOURCE-ID>
```

Arguments:

- `<SOURCE-ID>` (required): The source's id, or a unique prefix of it.

### splinter tenancy

Whose data this state root takes in: one tenant's, or only what may be shared. Every intake of sessions checks it

```text
splinter tenancy [OPTIONS] <COMMAND>
```

Subcommands:

- [`show`](#splinter-tenancy-show) - Show the rule this state root takes data in under
- [`tenant`](#splinter-tenancy-tenant) - Make this state root one tenant's
- [`shared`](#splinter-tenancy-shared) - Make this state root the shared one

#### splinter tenancy show

Show the rule this state root takes data in under

```text
splinter tenancy show [OPTIONS]
```

#### splinter tenancy tenant

Make this state root one tenant's: it takes in only data whose consent names that tenant as its owner. Set once; it cannot be changed

```text
splinter tenancy tenant [OPTIONS] <OWNER-REF>
```

Arguments:

- `<OWNER-REF>` (required): The tenant's opaque reference, as the usage records name it.

#### splinter tenancy shared

Make this state root the shared one: it takes in only data whose consent allows the result to be shared. Set once; it cannot be changed

```text
splinter tenancy shared [OPTIONS]
```

### splinter claims

What a person taught in sessions: claims proposed by a model, ruled on by code, and the ledger of the rulings

```text
splinter claims [OPTIONS] <COMMAND>
```

Subcommands:

- [`extract`](#splinter-claims-extract) - Have a model propose the claims each stored session teaches
- [`gate`](#splinter-claims-gate) - Rule on a claim set
- [`forget`](#splinter-claims-forget) - Forget a live claim
- [`list`](#splinter-claims-list) - List the stored claim sets
- [`show`](#splinter-claims-show) - Show a claim set
- [`ledger`](#splinter-claims-ledger) - Show the ledger

#### splinter claims extract

Have a model propose the claims each stored session teaches - a correction, a fact, a procedure - with the person's exact words that support each, into a claim set. Exits 1 when a session's reply stayed unusable

```text
splinter claims extract [OPTIONS] <SESSION-ID>...
```

Arguments:

- `<SESSION-ID>...` (required): The sessions, by id or unique prefix, in the order they happened.

Options:

- `--generator <REF>`: The model that reads the sessions. Default: `policy:default`.
- `--passes <N>`: How many times each session is read, in different orders; only a claim every pass proposed is kept, the rest are listed as unconfirmed. Default: `2`.

#### splinter claims gate

Rule on a claim set: quotes verbatim in the person's words, the statement's numbers, names and quoted terms in them, the agent's sentences never evidence. Claims that name the same thing are paired: a later claim that contradicts the earlier supersedes it, one that says the same again reinforces it (recorded, never refused). Every ruling is kept, each refusal with its reason

```text
splinter claims gate [OPTIONS] <CLAIMSET-ID>
```

Arguments:

- `<CLAIMSET-ID>` (required): The claim set, by id or unique prefix.

Options:

- `--judge <REF>`: The model that decides whether a later claim supersedes, reinforces or is apart from an earlier one about the same thing; without one the statements decide.
- `--entail`: Whether the judge also refuses a claim whose cited words do not assert its statement (`--entail=false` turns it off) Values: `true`, `false`.
- `--subjects <FILE>...`: Files (JSON Lines of {"id", "terms"}) saying what the facts the sessions are known to be about (`extra.absorb_subject` of their trajectory) look like in a statement; the report then says whether the claims cover them.

#### splinter claims forget

Forget a live claim: it leaves the live set, so the next `absorb` trains again from the base without it, even when nothing else is new. The ruling and the claim's evidence stay in the ledger

```text
splinter claims forget [OPTIONS] <CLAIM-ID>
```

Arguments:

- `<CLAIM-ID>` (required): The live claim, by id or unique prefix (`claims ledger` lists them)

#### splinter claims list

List the stored claim sets

```text
splinter claims list [OPTIONS]
```

#### splinter claims show

Show a claim set: its proposals per session

```text
splinter claims show [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): The claim set, by id or unique prefix.

#### splinter claims ledger

Show the ledger: live claims with how often each was said again, superseded ones with by which, and refused proposals with their reasons

```text
splinter claims ledger [OPTIONS]
```

### splinter tasks

Generate and inspect task sets

```text
splinter tasks [OPTIONS] <COMMAND>
```

Subcommands:

- [`new`](#splinter-tasks-new) - Write a new task of the project, without a recipe
- [`validate`](#splinter-tasks-validate) - Check a project's tasks before an agent attempts them
- [`run`](#splinter-tasks-run) - Run chosen tasks of the project without writing a recipe
- [`import`](#splinter-tasks-import) - Propose tasks to the project from Harbor task folders, task manifests or directories holding them, or from the committed product of a run's generator stage (a repository's history made into tasks, practice written from documents or sessions, variants of a task)
- [`proposals`](#splinter-tasks-proposals) - List the tasks proposed to the project and waiting for a decision (with --all, also those admitted or rejected), each with its copy to inspect
- [`admit`](#splinter-tasks-admit) - Admit a proposed task into a collection
- [`reject`](#splinter-tasks-reject) - Reject a proposed task, with the reason, recorded in the project's records/task-proposal-decisions.jsonl
- [`vary`](#splinter-tasks-vary) - Generate variants of a task
- [`history`](#splinter-tasks-history) - Read tasks from a repository's history
- [`variants`](#splinter-tasks-variants) - Write differently worded questions about each task of a task set, into a task set of their own
- [`combine`](#splinter-tasks-combine) - Make harder tasks of the admitted single-fault tasks of a task set
- [`drills`](#splinter-tasks-drills) - Make comprehension drills from a repository's clean snapshot
- [`pick`](#splinter-tasks-pick) - Divide the union of task sets into a picked set and the rest, by a stable hash of the seed and the task's family (the practice exam's ranking)
- [`check-requests`](#splinter-tasks-check-requests) - Drop the tasks whose request does not state the contract their hidden check enforces (a returned value or a raised error that no failing test's title speaks of, so the request cannot lead to the fix)
- [`harbor`](#splinter-tasks-harbor) - Harbor tasks
- [`list`](#splinter-tasks-list) - List the stored task sets
- [`show`](#splinter-tasks-show) - Show a task set's tasks, or one task

#### splinter tasks new

Write a new task of the project, without a recipe: one `splinter.task/v1` file in its collection (from the flags, or a whole file given with --spec), checked to compile into the Harbor task a worker runs. Writes over no task. Its revision (the digest a run pins) and the collection's new snapshot are recorded in the project's records/

```text
splinter tasks new [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): The task's id in its collection: its path below the collection's root, its split first (`train/001-first`)

Options:

- `--collection <FILE>`: The collection file the task joins, relative to the project. Default: `collections/tasks.yaml`.
- `--spec <FILE>`: The whole task as one `splinter.task/v1` file, in place of the flags below.
- `--instruction <TEXT>`: What the agent is asked.
- `--name <NAME>`: The task's name; its id when not given.
- `--family <FAMILY>`: The family it is grouped and split by.
- `--environment <FILE>`: The environment file it runs in, relative to the project (its image and tools)
- `--file <PATH=HOST_FILE>...`: A file of the workspace the agent starts in, and the host file that holds its text; repeat for more.
- `--expect <PATH=HOST_FILE>...`: A file the workspace must hold when the task is solved, compared byte for byte with every other file (the files verifier); repeat for more.
- `--verify <COMMAND>`: The verifier as a shell command, run after the agent from the verifier's directory, writing the reward to /logs/verifier/reward.txt; in place of --expect.
- `--verify-file <PATH=HOST_FILE>...`: A file of the verifier's directory beside the command; repeat for more.
- `--solution <HOST_FILE>`: The reference solution: a host file holding a shell script, run in the workspace.
- `--tool <NAME=COMMAND>...`: A tool offered at this task beside its environment's, an MCP server over stdio: `NAME=COMMAND ARG...` (the command and its arguments split at spaces); repeat for more.
- `--agent-timeout <SECONDS>`: The agent's time limit, in seconds.
- `--verifier-timeout <SECONDS>`: The verifier's time limit, in seconds.

#### splinter tasks validate

Check a project's tasks before an agent attempts them: each is read from its files (an image to start from, an instruction and a verifier, nothing hidden in what the agent starts with), then the execution worker runs doing nothing and the reference solution: the verifier must leave a reward, doing nothing must fail and the reference must pass. A check that could not be made is not run, with why. Each result is appended to the project's records/task-validations.jsonl; exits 1 when a task is not valid

```text
splinter tasks validate [OPTIONS] [TASK]...
```

Arguments:

- `<TASK>...`: The tasks, as `ID` (held by one collection of the project) or `COLLECTION:ID`; every task of the project when none is named.

Options:

- `--environment <FILE>`: The environment file the attempts run in, relative to the project.
- `--seed <N>`: The seed the attempts are drawn by (drawn and printed when not given)
- `--out <DIR>`: The directory the attempts' runs are made under, one per collection (default: runs/validate-HEX, named by what is run)

#### splinter tasks run

Run chosen tasks of the project without writing a recipe: an attempt.collect stage over a pin of exactly those tasks is generated, planned and shown (--plan stops there), kept by the run as its recipe.yaml, and carried out as a detached job (or in this process with --wait). A task added to the collection later changes nothing the run pinned

```text
splinter tasks run [OPTIONS] --agent <PROFILE> <TASK>...
```

Arguments:

- `<TASK>...` (required): The tasks, as `ID` (held by one collection of the project) or `COLLECTION:ID`, all of one collection.

Options:

- `--model <ROLE=REF>`: The model the agent is given, by the role the run names it with and its reference (`policy=brain:Qwen/Qwen3-4B`); left out for an agent that brings its own.
- `--agent <PROFILE>` (required): The agent: a profile of the project (`profiles/NAME.yaml`, as a recipe's `agents:` section states one) or an agent the execution worker runs by name (`sven`, `claude-code`)
- `--environment <FILE>`: The environment file the attempts run in, relative to the project.
- `--attempts <N>`: Attempts per task. Default: `1`.
- `--seed <N>`: The seed the attempts are drawn by (drawn and printed when not given)
- `--out <DIR>`: The run directory (default: runs/tasks-HEX, named by the generated recipe)
- `--plan`: Print the generated recipe and its plan, and run nothing.
- `--detach`: Carry the run out as a detached job and return once it is launched (what happens without --wait); `splinter project status` follows it.
- `--wait`: Carry the run out in this process, to its end.

#### splinter tasks import

Propose tasks to the project from Harbor task folders, task manifests or directories holding them, or from the committed product of a run's generator stage (a repository's history made into tasks, practice written from documents or sessions, variants of a task). Each is kept as a copy under records/proposals/, named by the digest a collection would pin, and joins no collection until it is admitted; one that does not compile, or is a task already, is refused with why

```text
splinter tasks import [OPTIONS] <DIR|--run <RUN>|--from-repository <PATH>|--from-documents <PATH>|--from-sessions <PATH>>
```

Arguments:

- `<DIR>...`: Harbor task folders, task manifests (`splinter.task/v1`), or directories holding them.

Options:

- `--run <RUN>`: A run whose generator stage made the tasks (a repository's history made into tasks, practice written from documents or sessions, variants of a task), with --stage.
- `--stage <STAGE>`: The stage of --run whose committed product holds the tasks.
- `--from-repository <PATH>`: Make tasks from a git repository whose own tests catch the faults seeded into it, by a run proposed when it commits.
- `--from-documents <PATH>`: Make tasks from documents (a file or a directory) written by --author, by a run proposed when it commits.
- `--from-sessions <PATH>`: Make tasks from recorded sven sessions (a session store or a copy of it) written by --author, by a run proposed when it commits.
- `--revision <REV>`: The commit of --from-repository (a branch, a tag, a hash; default: HEAD)
- `--max-tasks <N>`: The most tasks --from-repository keeps (default: the generator's bound)
- `--author <REF>`: The model that writes tasks from documents or sessions (`brain:Qwen/Qwen3-8B`)
- `--redact`: Remove the secrets the filter recognises from every session before the author is shown it.
- `--usage-policy <POLICY>`: The usage policy of a session without a usage record of its own (`redistributable` for your own sessions); such a session is left out without it.
- `--environment <FILE>`: The environment file the tasks of documents or sessions run in, relative to the project (default: environments/default.yaml)
- `--seed <N>`: The seed a repository's held-out families are drawn by (drawn and printed when not given)
- `--out <DIR>`: The run directory (default: runs/import-HEX, named by the generated recipe)
- `--plan`: Print the generated recipe and its plan, and run nothing.
- `--wait`: Carry the run out in this process, to its end; without it the run is a detached job. Either way its tasks are proposed when it commits.

#### splinter tasks proposals

List the tasks proposed to the project and waiting for a decision (with --all, also those admitted or rejected), each with its copy to inspect

```text
splinter tasks proposals [OPTIONS]
```

Options:

- `--all`: Also list the proposals admitted or rejected already.

#### splinter tasks admit

Admit a proposed task into a collection: copied there under its id, never over a task, its revision and the collection's new snapshot recorded as for a task written with `tasks new`

```text
splinter tasks admit [OPTIONS] <PROPOSAL>
```

Arguments:

- `<PROPOSAL>` (required): The proposal, by its digest or a unique prefix of it.

Options:

- `--as <TASK>`: The task it becomes: `ID` of collections/tasks.yaml or `COLLECTION:ID` (default: its proposed id in collections/tasks.yaml)

#### splinter tasks reject

Reject a proposed task, with the reason, recorded in the project's records/task-proposal-decisions.jsonl; it may still be admitted later

```text
splinter tasks reject [OPTIONS] --reason <TEXT> <PROPOSAL>
```

Arguments:

- `<PROPOSAL>` (required): The proposal, by its digest or a unique prefix of it.

Options:

- `--reason <TEXT>` (required): Why it is turned down.

#### splinter tasks vary

Generate variants of a task: the author model is shown the task and writes variants that practise the same procedure with other instructions and other values; each that passes its shape checks and does not quote its answer is a task graded by its expected files. The run is a generated recipe, planned and shown (--plan stops there); its variants are proposed, never added to a collection directly

```text
splinter tasks vary [OPTIONS] --author <REF> <TASK>
```

Arguments:

- `<TASK>` (required): The task, as `ID` (held by one collection of the project) or `COLLECTION:ID`.

Options:

- `--author <REF>` (required): The model that writes the variants (`brain:Qwen/Qwen3-8B`)
- `--environment <FILE>`: The environment file the variants run in, relative to the project (default: the task's own)
- `--prompt <FILE>`: The instruction file the author is given, relative to the project (default: std:prompts/vary-task@1.md)
- `--out <DIR>`: The run directory (default: runs/vary-HEX, named by the generated recipe)
- `--plan`: Print the generated recipe and its plan, and run nothing.
- `--wait`: Carry the run out in this process, to its end; without it the run is a detached job. Either way its variants are proposed when it commits.

#### splinter tasks history

Read tasks from a repository's history: a commit that changes source and tests together is a task when its parent tree fails the commit's own tests and the commit's tree passes them. Formatting-only, generated, vendored, merge and test-less commits are excluded and counted

```text
splinter tasks history [OPTIONS] <REPOSITORY>
```

Arguments:

- `<REPOSITORY>` (required): The git repository.

Options:

- `--range <RANGE>`: The revision range, as `git rev-list` reads it (`A..B`); a bare revision reads all of its history. Default: `HEAD`.
- `--test-command <PROGRAM ARG...>...`: The command that runs the project's whole test suite in the root of its tree (everything after this flag); detected by rule when not given.
- `--max-commits <N>`: The most commits considered, newest first.
- `--store`: Store the admitted tasks as a task set (no rollout is made)

#### splinter tasks variants

Write differently worded questions about each task of a task set, into a task set of their own: the same facts, to be measured and never trained on

```text
splinter tasks variants [OPTIONS] <TASKSET-ID>
```

Arguments:

- `<TASKSET-ID>` (required): The task set, by id or unique prefix.

Options:

- `--generator <REF>`: The model that writes the variants (the one that wrote the tasks) Default: `policy:default`.
- `--per-task <N>`: The most variants one task is given. Default: `3`.

#### splinter tasks combine

Make harder tasks of the admitted single-fault tasks of a task set: each holds several independent faults in different files of one snapshot, is graded by every member's hidden tests, and is admitted only when its reference change makes it pass (twice) and no single member's does. A task with a fault in a file the exam reserved is an exam task. The choice is a function of the seed and the tasks alone. They go into task sets of their own: all of them, the exam's, and the rest

```text
splinter tasks combine [OPTIONS] --per-family <N> <TASKSET-ID>
```

Arguments:

- `<TASKSET-ID>` (required): The task set of single-fault tasks, by id or unique prefix.

Options:

- `--faults <K>`: Faults in each task, in as many different files. Default: `2`.
- `--per-family <N>` (required): The most combined tasks any one file takes part in.
- `--max-tasks <N>`: The most combined tasks made in all. Default: `64`.
- `--seed <N>`: The seed that decides which tasks are combined (drawn and printed when not given)

#### splinter tasks drills

Make comprehension drills from a repository's clean snapshot: small closed-book tasks that show a program calling one function of the repository on inputs its own tests use, and ask what it prints. The reference is what the interpreter prints against the snapshot (never a task's broken tree, never a hidden test); a candidate is admitted only when it runs, prints something informative and prints the same twice. A drill is tagged with its file and function, and one of a file the practice exam reserved is an exam task. They go into task sets of their own: all of them, the exam's, and the rest

```text
splinter tasks drills [OPTIONS] <REPO>
```

Arguments:

- `<REPO>` (required): The git repository: a work tree or a bare repository.

Options:

- `--rev <REV>`: The revision whose snapshot is drilled: anything git resolves to a commit. The tracked files of that commit are the snapshot; uncommitted work is not in it. Default: `HEAD`.
- `--allow-dirty`: Snapshot the committed files of a revision that is checked out with uncommitted changes, instead of refusing it.
- `--per-function <N>`: The most drills of any one function. Default: `3`.
- `--seed <N>`: The seed that chooses among the inputs the tests give (drawn and printed when not given)
- `--file <PATH>...`: A source file (`.py` or `.lua`), relative to the repository, to drill; repeat for more. Every source file that is not a test without any.
- `--for-tasks <TASKSET-ID>`: Drill only the functions that contain a line the reference changes of this task set's workspace tasks change (the tasks a policy fails or solves only sometimes), so that it can be trained on the drills before it attempts them again. The revision must be the one the tasks were made from.

#### splinter tasks pick

Divide the union of task sets into a picked set and the rest, by a stable hash of the seed and the task's family (the practice exam's ranking): a development holdout, a sample of one task per family, or one set out of several. Naming the sets in another order, or a task in two of them, changes nothing. A task that declares no family is a family of its own

```text
splinter tasks pick [OPTIONS] --seed <N> <TASKSET-ID>...
```

Arguments:

- `<TASKSET-ID>...` (required): The task sets, by id or unique prefix.

Options:

- `--family-share <F>`: Pick this fraction (0 to 1) of the families, every task of each.
- `--per-family <N>`: Pick at most this many tasks of every family.
- `--seed <N>` (required): The seed that decides what is picked.

#### splinter tasks check-requests

Drop the tasks whose request does not state the contract their hidden check enforces (a returned value or a raised error that no failing test's title speaks of, so the request cannot lead to the fix). The kept tasks, unchanged, are written as a task set of their own; the dropped are counted by what they leave unstated. The same rule refuses such tasks when they are generated

```text
splinter tasks check-requests [OPTIONS] <TASKSET-ID>
```

Arguments:

- `<TASKSET-ID>` (required): The task set, by id or unique prefix.

#### splinter tasks harbor

Harbor tasks: discover, import and export

```text
splinter tasks harbor [OPTIONS] <COMMAND>
```

Subcommands:

- [`discover`](#splinter-tasks-harbor-discover) - List the Harbor tasks under a directory and whether each can be imported, at the revision of the checkout it is in
- [`import`](#splinter-tasks-harbor-import) - Import Harbor tasks (each a task directory) as workspace tasks in one task set
- [`export`](#splinter-tasks-harbor-export) - Write the workspace tasks of a task set as Harbor tasks, one directory each under --out, with everything needed to import them back exactly
- [`episodes`](#splinter-tasks-harbor-episodes) - Run a directory of practice task folders (or one folder) as episodes

##### splinter tasks harbor discover

List the Harbor tasks under a directory and whether each can be imported, at the revision of the checkout it is in. Writes nothing

```text
splinter tasks harbor discover [OPTIONS] <DIR>
```

Arguments:

- `<DIR>` (required): The directory (a checkout of a task repository)

##### splinter tasks harbor import

Import Harbor tasks (each a task directory) as workspace tasks in one task set. A task the host cannot honour (a Dockerfile with RUN, a prebuilt image, a Windows or multi-step task) is refused with the reason; the rest are held to the bar of every workspace task

```text
splinter tasks harbor import [OPTIONS] <DIR>...
```

Arguments:

- `<DIR>...` (required): The task directories.

Options:

- `--oracle <ORACLE>`: What to do about a task's solution/solve.sh: `skip` does not run it, `try` runs it and imports without a reference when it does not run on the host, `require` refuses the task unless it runs and its change passes the task's check. Default: `try`. Values: `skip`, `try`, `require`.

##### splinter tasks harbor export

Write the workspace tasks of a task set as Harbor tasks, one directory each under --out, with everything needed to import them back exactly

```text
splinter tasks harbor export [OPTIONS] --out <DIR> <TASKSET-ID>
```

Arguments:

- `<TASKSET-ID>` (required): The task set, by id or unique prefix.

Options:

- `--out <DIR>` (required): The directory to write into (it must not hold the tasks yet)
- `--image <IMAGE>`: The base image of each Dockerfile. Default: `ubuntu:24.04`.

##### splinter tasks harbor episodes

Run a directory of practice task folders (or one folder) as episodes: the policy attempts each task --attempts times, each in a fresh copy of its starting files through sven's agent, asked for the tokens and log-probabilities it samples; afterwards the task's own tests grade what it left, outside its reach. Every attempt is stored as an experience with a record of its outcome (passed, failed, exposed, verifier error or timeout, infrastructure), reward, usage and provenance. Exam material (`[metadata].bench_sealed`, a held-out tier, the eval set of the collection's split.toml) is refused before anything runs. A rerun skips attempts already recorded and redoes the ones the infrastructure stopped

```text
splinter tasks harbor episodes [OPTIONS] <DIR>
```

Arguments:

- `<DIR>` (required): The directory of task folders, or one task folder.

Options:

- `--policy <REF>`: The policy. Default: `policy:default`.
- `--attempts <N>`: Attempts per task. Default: `1`.
- `--seed <SEED>`: The seed every attempt's draws derive from (drawn and printed when not given; a rerun with the same seed finds its attempts)
- `--jobs <N>`: Attempts run at once. Default: `1`.
- `--deadline <DUR>`: How long one attempt's agent may run (`90s`, `10m`, ...); the solve stage's deadline when not given.
- `--max-tool-calls <N>`: Tool calls one attempt may request.
- `--max-output-tokens <N>`: Output tokens one attempt may generate.
- `--out <FILE>`: Also write every attempt's record to this file, one JSON object per line.

#### splinter tasks list

List the stored task sets

```text
splinter tasks list [OPTIONS]
```

#### splinter tasks show

Show a task set's tasks, or one task

```text
splinter tasks show [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): A task set's or a task's id, or a unique prefix of it.

### splinter verify

Check a factory run: every product against its blobs and its view

```text
splinter verify [OPTIONS] <RUN>
```

Arguments:

- `<RUN>` (required): The factory run directory.

### splinter critique

Critique the failed experiences of a set and retry them with it

```text
splinter critique [OPTIONS] <EXPERIENCE-SET>
```

Arguments:

- `<EXPERIENCE-SET>` (required): The experience set, by id or unique prefix.

Options:

- `--critic <REF>`: The model that critiques. Default: `policy:default`.
- `--retry <N>`: Retries per failed experience. Default: `1`.

### splinter judge

Measure a judge against labelled experiences

```text
splinter judge [OPTIONS] <COMMAND>
```

Subcommands:

- [`calibrate`](#splinter-judge-calibrate) - Measure a judge on labelled experiences and keep the calibration `verify --judge` gates its verdicts by
- [`measure`](#splinter-judge-measure) - Measure a judge on the controls a task set's own references give

#### splinter judge calibrate

Measure a judge on labelled experiences and keep the calibration `verify --judge` gates its verdicts by

```text
splinter judge calibrate [OPTIONS] --judge <REF> <LABELLED-FILE>
```

Arguments:

- `<LABELLED-FILE>` (required): JSON Lines: `{"experience": "<id>", "label": "pass"|"fail"}`.

Options:

- `--judge <REF>` (required): The judge.

#### splinter judge measure

Measure a judge on the controls a task set's own references give - each task's reference as the right answer, another family's as the wrong one - and show its precision, whether it would be trusted and the controls it got wrong. A calibration that rests on enough controls is kept, and a run reuses it

```text
splinter judge measure [OPTIONS] --judge <REF> <TASK-SET>
```

Arguments:

- `<TASK-SET>` (required): The task set, by id or unique prefix.

Options:

- `--judge <REF>` (required): The judge.
- `--fit`: Measure it as a judge of fit - is a passage a natural reply to its message - and not of whether an answer gives the reference.

### splinter experiences

Inspect experience sets and experiences

```text
splinter experiences [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-experiences-list) - List the stored experience sets
- [`show`](#splinter-experiences-show) - Show an experience set, or one experience with its annotations
- [`replay`](#splinter-experiences-replay) - Run an experience's code calls again in the environment it records (or every experience of a set) and compare each result with the one it observed
- [`ingest-harbor`](#splinter-experiences-ingest-harbor) - Read the trials Harbor left for imported tasks (each a trial directory with result.json and agent/trajectory.json in ATIF) as experiences carrying Harbor's own verdict
- [`ingest-sessions`](#splinter-experiences-ingest-sessions) - Take a developer's recorded sven sessions in as experiences to learn from
- [`ingest-bench`](#splinter-experiences-ingest-bench) - Admit the trials of exports written by `bench export` as experiences
- [`diagnose`](#splinter-experiences-diagnose) - Why each failed trial of bench exports failed
- [`capabilities`](#splinter-experiences-capabilities) - A policy's competence per capability of the examiner's taxonomy, from bench exports or practice runs
- [`import`](#splinter-experiences-import) - Import experience sets, with their experiences' annotations and trial register, from another state root
- [`ingest-hf`](#splinter-experiences-ingest-hf) - Ingest a bundle `publish` wrote, at a pinned revision of its Hugging Face dataset repository
- [`compare`](#splinter-experiences-compare) - Compare two experience sets of the same tasks
- [`compare-arms`](#splinter-experiences-compare-arms) - Compare graded trials of several arms (Harbor jobs or trials files) with a reference arm

#### splinter experiences list

List the stored experience sets

```text
splinter experiences list [OPTIONS]
```

#### splinter experiences show

Show an experience set, or one experience with its annotations

```text
splinter experiences show [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): An experience set's or an experience's id, or a unique prefix.

Options:

- `--graph`: Show the relations around it instead: retries, critiques, preferences.

#### splinter experiences replay

Run an experience's code calls again in the environment it records (or every experience of a set) and compare each result with the one it observed

```text
splinter experiences replay [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): An experience set's or an experience's id, or a unique prefix.

#### splinter experiences ingest-harbor

Read the trials Harbor left for imported tasks (each a trial directory with result.json and agent/trajectory.json in ATIF) as experiences carrying Harbor's own verdict: a reward of exactly 1 passes, any other fails, no reward or an exception is no verdict

```text
splinter experiences ingest-harbor [OPTIONS] <TASKSET-ID> <TRIAL>...
```

Arguments:

- `<TASKSET-ID>` (required): The task set the trials' tasks were imported into.
- `<TRIAL>...` (required): The trial directories.

#### splinter experiences ingest-sessions

Take a developer's recorded sven sessions in as experiences to learn from: each validated (with --redact, recognised secrets removed), cut at its compactions, its agent steps labelled (a failed tool call or a step the person's next words correct is bad, the rest good), and put on the training, development or exam side by a seeded hash of its project and by the exam date. One experience set per side; taking the same sessions in again changes nothing

```text
splinter experiences ingest-sessions [OPTIONS] <PATH>...
```

Arguments:

- `<PATH>...` (required): Session files, or directories searched for *.json (sven's session store holds one per session)

Options:

- `--seed <SEED>`: The seed of the project hash; drawn and printed when not given.
- `--development-percent <DEVELOPMENT_PERCENT>`: Share of projects, in percent, on the development side. Default: `10`.
- `--exam-percent <EXAM_PERCENT>`: Share of projects, in percent, on the exam side. Default: `10`.
- `--development-from <TIME>`: Sessions started at or after this UTC time (RFC 3339), and before --exam-from, are development material, whatever their project.
- `--exam-from <TIME>`: Sessions started at or after this UTC time (RFC 3339) are exam material, whatever their project.
- `--max-bytes <BYTES>`: The largest session file read, in bytes. Default: `268435456`.
- `--redact`: Remove the secrets recognised in a session before it is read; off unless given.
- `--usage-policy <POLICY>`: The usage policy of a session that carries no usage record, such as your own: redistributable, research_only, noncommercial, restricted_DUA or unknown; a record's terms can only be narrowed by it. Without it the experiences are under unknown terms and nothing is trained on them.

#### splinter experiences ingest-bench

Admit the trials of exports written by `bench export` as experiences: every file is checked against the digest in the trial's manifest and the manifest against the export's index, a tampered or partial trial is refused with the reason, the benchmark's grade is the verdict and the ATIF trajectory the record. Ingesting an export again changes nothing; a trial name with other content is refused. The examiner's score record must agree with the grade; a trial it does not count has no verdict, never a fail. A confidential trial, and an export of sealed material (`sealed-export.json` beside it), are refused. Trials come out in one experience set per split: `train` trials can be built into datasets, `eval` trials are examination material no dataset accepts

```text
splinter experiences ingest-bench [OPTIONS] <EXPORT>...
```

Arguments:

- `<EXPORT>...` (required): The export directories (each holds index.jsonl)

Options:

- `--assume-set <SPLIT>`: The split of trials whose export names none (exports made before the benchmark recorded splits). Without it such a trial is refused: a split is never guessed. The register records that the operator stated it, and a trial that names its split must agree. Values: `train`, `eval`.

#### splinter experiences diagnose

Why each failed trial of bench exports failed: one failure class per trial, from its evidence, with the step and excerpt that decided it

```text
splinter experiences diagnose [OPTIONS] <DIR>...
```

Arguments:

- `<DIR>...` (required): The export directories (each holds index.jsonl; skipped.jsonl when the export skipped trials), or practice run directories (each holds report.json and export/)

#### splinter experiences capabilities

A policy's competence per capability of the examiner's taxonomy, from bench exports or practice runs: pass rates with 95% intervals, failure classes, frontier bands and the curriculum's weight, kept in the store with where every number came from

```text
splinter experiences capabilities [OPTIONS] <DIR>...
```

Arguments:

- `<DIR>...` (required): The export directories, or practice run directories (each holds report.json and export/; its material's practice.json labels its tasks)

Options:

- `--labels <PRACTICE_DIR>...`: A practice directory whose practice.json labels tasks the runs' material does not (staged before the examiner named capabilities); a task is labelled from it only when its source digest matches. Repeatable.
- `--policy <NAME>`: The policy the trials of an export without a practice run's report count under.

#### splinter experiences import

Import experience sets, with their experiences' annotations and trial register, from another state root

```text
splinter experiences import [OPTIONS] --from <DIR> <SET>...
```

Arguments:

- `<SET>...` (required): The sets, by id or unique prefix in that root.

Options:

- `--from <DIR>` (required): The state root to read the sets from (only read; import from a copy of a root another process writes)

#### splinter experiences ingest-hf

Ingest a bundle `publish` wrote, at a pinned revision of its Hugging Face dataset repository: every file checked against the manifest's digest, everything stored under its own content address

```text
splinter experiences ingest-hf [OPTIONS] <REPO@REVISION>
```

Arguments:

- `<REPO@REVISION>` (required): The bundle, `OWNER/NAME@REVISION`: a commit, or a branch or tag, which is resolved to the commit it names and recorded as that commit.

Options:

- `--hub-endpoint <URL>`: The Hub to talk to (a local emulator's `http://127.0.0.1:PORT` in a test) Default: `https://huggingface.co`.
- `--token-file <FILE>`: A file holding the access token (name the `hf` CLI's own, `~/.cache/huggingface/token`, to use it); without it, calls are anonymous.

#### splinter experiences compare

Compare two experience sets of the same tasks: the candidate's against the baseline's, paired by task, a family counted once. Exposed and harness-failed attempts are left out and counted

```text
splinter experiences compare [OPTIONS] <CANDIDATE-SET> <BASELINE-SET>
```

Arguments:

- `<CANDIDATE-SET>` (required): The candidate's experience set, by id or unique prefix.
- `<BASELINE-SET>` (required): The baseline's experience set, by id or unique prefix.

Options:

- `--interval-seed <N>`: The seed the intervals are resampled with (drawn and printed when not given; the same sets and seed give the same intervals)
- `--stratum-checkers <N>`: Tests a task's fail-to-pass commands run: more is above.
- `--stratum-footprint <N>`: Files a task's reference patch changes: more is above.
- `--stratum-instruction-chars <N>`: Characters of a task's instruction: more is above.

#### splinter experiences compare-arms

Compare graded trials of several arms (Harbor jobs or trials files) with a reference arm: pass@1 and unbiased pass@k, the paired difference with task and family bootstrap intervals, exact one- and two-sided sign tests, Holm-adjusted; timeouts and infrastructure errors counted apart

```text
splinter experiences compare-arms [OPTIONS] --reference <NAME>
```

Options:

- `--arm <NAME=DIR>...`: An arm and the Harbor job directory of its trials (one subdirectory with a result.json per trial), as NAME=DIR; repeat for each arm.
- `--trials <FILE>...`: A trials file: one JSON object per line, {"task", "arm", "family"?, "attempt"?, "pass" or "reward", "status"?} with status graded (default), timeout or infra_error; repeat for several.
- `--reference <NAME>` (required): The arm every other arm is compared with.
- `--families <FILE>`: A JSON object naming each task's family ({"task": "family"}): the difference is then also resampled by whole families.
- `--k <K>...`: A k to report pass@k at (unbiased, over the tasks with at least k graded attempts); repeat for several. pass@1 is always reported.
- `--resamples <N>`: Resamples per bootstrap interval. Default: `10000`.
- `--level <SHARE>`: The share of resampled means an interval holds. Default: `0.95`.
- `--interval-seed <N>`: The seed the intervals are resampled with (drawn and printed when not given; the same trials and seed give the same intervals)

### splinter dataset

Build datasets from experience sets, and export them

```text
splinter dataset [OPTIONS] <COMMAND>
```

Subcommands:

- [`conversations`](#splinter-dataset-conversations) - Build a policy-gradient dataset from graded conversations with a counterpart (a client, a student)
- [`decision-fixtures`](#splinter-dataset-decision-fixtures) - Write labelled decision fixtures (one example per labelled choice question) from the run records of an ablation benchmark output directory, split by task family and seed so that no task is in two splits
- [`check`](#splinter-dataset-check) - Have the trainer read a stored dataset before any device is claimed
- [`train`](#splinter-dataset-train) - Train a candidate on a dataset stage of a run, without writing a recipe
- [`verify-speech`](#splinter-dataset-verify-speech) - Hear every recording of an audio dataset (a Hugging Face audio folder's metadata.jsonl) through a recogniser and check it says its transcript
- [`spec`](#splinter-dataset-spec) - Dataset specifications
- [`snapshot`](#splinter-dataset-snapshot) - The project's dataset snapshots
- [`export`](#splinter-dataset-export) - Copy a dataset and its manifest into a directory

#### splinter dataset conversations

Build a policy-gradient dataset from graded conversations with a counterpart (a client, a student): each line of the input names the case, the model that played the learner, the reward the case's grade earned and the conversation record. Only conversations the admission rules accept are used; the learner's turns are the actions

```text
splinter dataset conversations [OPTIONS] --system-prompt <TEXT> <GRADED.JSONL>
```

Arguments:

- `<GRADED.JSONL>` (required): The input: one JSON object per line (`case`, `policy`, `trial`, `reward`, `record`)

Options:

- `--system-prompt <TEXT>` (required): The role prompt the learner played under, which opens every record.
- `--advantage <KIND>`: How brain is to read an attempt's advantage from the rewards of its case: `standardised` (GRPO's, the default), `mean-centred`, `leave-one-out` or `positive`.

#### splinter dataset decision-fixtures

Write labelled decision fixtures (one example per labelled choice question) from the run records of an ablation benchmark output directory, split by task family and seed so that no task is in two splits. The output is a JSON-lines file, not a stored dataset

```text
splinter dataset decision-fixtures [OPTIONS] --out <FILE> <RUNS-DIR>
```

Arguments:

- `<RUNS-DIR>` (required): The benchmark output directory (it holds `runs/<task>/<variant>/`)

Options:

- `--out <FILE>` (required): The JSON-lines file to write.
- `--split-seed <N>`: Seed of the split; the same seed gives the same split. Drawn and printed when not given.
- `--validation-fraction <F>`: The share of each family's seeds held for validation. Default: `0.2`.
- `--test-fraction <F>`: The share of each family's seeds held for test. Default: `0.2`.
- `--holdout-suite <FAMILY>...`: A whole task family that is test only (repeatable)

#### splinter dataset check

Have the trainer read a stored dataset before any device is claimed

```text
splinter dataset check [OPTIONS] <DATASET-ID>
```

Arguments:

- `<DATASET-ID>` (required): The dataset, by id or unique prefix.

Options:

- `--from <REF>`: The model the training starts from, as `train --from` names it: its base's tokenizer and chat template read the records. Without it, the policy.
- `--max-block <TOKENS>`: The training row to check against, in tokens: longer examples are counted. Without it, the widest row brain takes.

#### splinter dataset train

Train a candidate on a dataset stage of a run, without writing a recipe: a fork of the run whose recipe is its own with one more model.train stage, so nothing the run computed is computed again. The fork is resolved (every setting held to the trainer's rules) and its settings held to the contract brain publishes for its training action (GET /v1/capabilities, on --brain-endpoint or on a brain started for the check); a setting brain refuses is refused with its words. --plan stops there; otherwise the fork runs as a detached job

```text
splinter dataset train [OPTIONS] --base <REF> <RUN> <STAGE>
```

Arguments:

- `<RUN>` (required): The run whose dataset stage is trained on, relative to the project.
- `<STAGE>` (required): The dataset stage of the run.

Options:

- `--base <REF>` (required): The base model (`brain:Qwen/Qwen3-4B`)
- `--method <METHOD>`: The method: `lora` (an adapter over the base) or `full` (every weight, as brain's `full_train`; no rank, and the precision is brain's `train_precision`) Default: `lora`.
- `--rank <N>`: The adapter's rank (`lora` only)
- `--learning-rate <LR>`: The peak learning rate.
- `--steps <N>`: The budget in optimiser steps.
- `--epochs <N>`: The budget in passes over the records, in place of --steps.
- `--precision <FORMAT>`: What the base is held in while an adapter trains (`bf16`, `int8`, ...); for `full`, what each trained parameter is stored as (`state=int8,sr=on`)
- `--max-block <TOKENS>`: The longest training row, in tokens.
- `--grad-accum <N>`: Records averaged into one optimiser step.
- `--eval-every <N>`: Optimiser steps between evaluations of the monitoring records.
- `--checkpoint-every <N>`: Optimiser steps between the saved states an interrupted run continues from (brain's interval when not given)
- `--seed <N>`: The training seed (drawn and printed when not given)
- `--replay <STAGE>...`: A dataset stage of the run whose records are replayed beside it; repeat for more.
- `--replay-share <F>`: The share of the draws that come from the replayed datasets.
- `--out <DIR>`: The new run's directory (default: RUN-trained)
- `--plan`: Print the forked recipe, its plan and what brain checked, and run nothing.

#### splinter dataset verify-speech

Hear every recording of an audio dataset (a Hugging Face audio folder's metadata.jsonl) through a recogniser and check it says its transcript: a different text, a take read twice or cut short fails, a close but imperfect hearing is for review. The verdict and its evidence are written into each row; exits 1 unless every recording passes

```text
splinter dataset verify-speech [OPTIONS] <METADATA>
```

Arguments:

- `<METADATA>` (required): The audio folder's metadata.jsonl: one row per recording, its `file_name` relative to this file's directory. Any format the brain server reads (WAV at any rate and channel count, Ogg/Opus, WebM/Opus)

Options:

- `--text-column <COLUMN>`: The column holding each recording's transcript. Default: `text`.
- `--recognizer <MODEL>`: The recognition model, as the brain server lists it. Qwen3-ASR hears Swedish and English alike. Default: `brain/qwen3asr`.
- `--pass-at <F>`: At or above this similarity (letters and digits compared, spacing and punctuation ignored) a recording passes. Default: `0.9`.
- `--fail-below <F>`: Below this similarity a recording fails; between the two it is for review. Default: `0.6`.
- `--min-length-ratio <F>`: The shortest hearing, over the transcript's length, that passes: a take cut short is below it. Default: `0.8`.
- `--max-length-ratio <F>`: The longest hearing, over the transcript's length, that passes: a take read twice is above it. Default: `1.25`.
- `--rehear`: Hear every recording again, even one unchanged since this recogniser last heard it.

#### splinter dataset spec

Dataset specifications: check one, preview what it would build, or build it into an immutable, checked snapshot

```text
splinter dataset spec [OPTIONS] <COMMAND>
```

Subcommands:

- [`check`](#splinter-dataset-spec-check) - Check a specification on its own
- [`preview`](#splinter-dataset-spec-preview) - Show what a build would make, through the dataset projection
- [`build`](#splinter-dataset-spec-build) - Build an immutable snapshot under datasets/snapshots/

##### splinter dataset spec check

Check a specification on its own: its schema, name, target, sources, split and sampling, and whether its objective and projection go together. Exits 1 when it has a problem

```text
splinter dataset spec check [OPTIONS] <SPEC>
```

Arguments:

- `<SPEC>` (required): The specification file.

##### splinter dataset spec preview

Show what a build would make, through the dataset projection: every admitted and excluded trial with its reason, the records of each task and family, the tokens brain counted, sample records and the mandatory checks. Nothing is kept. Exits 1 when a check fails

```text
splinter dataset spec preview [OPTIONS] <SPEC>
```

Arguments:

- `<SPEC>` (required): The specification file.

Options:

- `--samples <N>`: How many records to show. Default: `3`.

##### splinter dataset spec build

Build an immutable snapshot under datasets/snapshots/: committed only when every mandatory check passes (otherwise every problem is named and nothing is kept); the same inputs give the snapshot already there

```text
splinter dataset spec build [OPTIONS] <SPEC>
```

Arguments:

- `<SPEC>` (required): The specification file.

#### splinter dataset snapshot

The project's dataset snapshots: list, show, export

```text
splinter dataset snapshot [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-dataset-snapshot-list) - Every snapshot, oldest first, each verified against its files
- [`show`](#splinter-dataset-snapshot-show) - One snapshot
- [`export`](#splinter-dataset-snapshot-export) - Write a snapshot into a new or empty directory
- [`train`](#splinter-dataset-snapshot-train) - Train a candidate on a snapshot without writing a recipe

##### splinter dataset snapshot list

Every snapshot, oldest first, each verified against its files

```text
splinter dataset snapshot list [OPTIONS]
```

##### splinter dataset snapshot show

One snapshot: what it was built from, its split and its checks

```text
splinter dataset snapshot show [OPTIONS] <SNAPSHOT>
```

Arguments:

- `<SNAPSHOT>` (required): The snapshot's id or identity, or a unique prefix of its digits.

##### splinter dataset snapshot export

Write a snapshot into a new or empty directory: the records as brain trains them, the manifest, supervision, admissions and exclusions, and the portable formats under portable/; brain's dataset check reads every record first, and a record it refuses fails the export

```text
splinter dataset snapshot export [OPTIONS] --out <DIR> <SNAPSHOT>
```

Arguments:

- `<SNAPSHOT>` (required): The snapshot's id or identity, or a unique prefix of its digits.

Options:

- `--out <DIR>` (required): The directory to write into.

##### splinter dataset snapshot train

Train a candidate on a snapshot without writing a recipe: a run whose generated recipe imports the snapshot's records (dataset.import) and trains on them (model.train), its settings held to the contract brain publishes for its training action and the run checked by brain over the records as it would be sent; --plan stops there, otherwise the run starts as a detached job

```text
splinter dataset snapshot train [OPTIONS] --base <REF> <SNAPSHOT>
```

Arguments:

- `<SNAPSHOT>` (required): The snapshot's id or identity, or a unique prefix of its digits.

Options:

- `--base <REF>` (required): The base model (`brain:Qwen/Qwen3-4B`)
- `--method <METHOD>`: The method: `lora` (an adapter over the base) or `full` (every weight, as brain's `full_train`; no rank, and the precision is brain's `train_precision`) Default: `lora`.
- `--rank <N>`: The adapter's rank (`lora` only)
- `--learning-rate <LR>`: The peak learning rate.
- `--steps <N>`: The budget in optimiser steps.
- `--epochs <N>`: The budget in passes over the records, in place of --steps.
- `--precision <FORMAT>`: What the base is held in while an adapter trains (`bf16`, `int8`, ...); for `full`, what each trained parameter is stored as (`state=int8,sr=on`)
- `--max-block <TOKENS>`: The longest training row, in tokens.
- `--grad-accum <N>`: Records averaged into one optimiser step.
- `--eval-every <N>`: Optimiser steps between evaluations of the monitoring records.
- `--checkpoint-every <N>`: Optimiser steps between the saved states an interrupted run continues from (brain's interval when not given)
- `--seed <N>`: The training seed (drawn and printed when not given)
- `--out <DIR>`: The run's directory, relative to the project (default: runs/NAME-trained-HEX, named by the snapshot and the settings)
- `--plan`: Print the generated recipe and what brain checked, and run nothing.

#### splinter dataset export

Copy a dataset and its manifest into a directory

```text
splinter dataset export [OPTIONS] --out <DIR> <DATASET-ID>
```

Arguments:

- `<DATASET-ID>` (required): The dataset, by id or unique prefix.

Options:

- `--out <DIR>` (required): The directory to copy into.

### splinter goal

Goal-directed learning: what may enter a selection of material

```text
splinter goal [OPTIONS] <COMMAND>
```

Subcommands:

- [`admit`](#splinter-goal-admit) - Admit documents into a selection of learning material

#### splinter goal admit

Admit documents into a selection of learning material. Public or simulated documents (`--open`) enter as they are. Recordings of real people (`--live`) enter only with the person's consent (`--consent`) and after the scrub of the current detectors (`--scrub` runs it): an unscrubbed, unconsented or still-identifying document is refused and reported, and the command then exits with an error. Admitted documents are written to `--out` as Markdown with their header

```text
splinter goal admit [OPTIONS] --out <DIR>
```

Options:

- `--open <FILE>...`: Documents with no person in them (a file each)
- `--live <FILE>...`: Recordings of real people (a file each)
- `--consent`: The people agreed to the use of their recordings as training material.
- `--scrub`: Scrub the live documents (secrets, addresses, accounts, contact data) first.
- `--out <DIR>` (required): The directory the admitted documents are written to.

### splinter release

The releases and the aliases pointing at them (a factory run's `promotion` stage makes a release)

```text
splinter release [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-release-list) - List the releases and the aliases pointing at them
- [`export`](#splinter-release-export) - Write a release as a directory plain brain serves without Splinter
- [`admit`](#splinter-release-admit) - Take a learning-factory run's release into the release store
- [`delete-artifact`](#splinter-release-delete-artifact) - Delete the artifact (adapter or checkpoint) of a release trained on withdrawn data, as `release list` flags it
- [`merge`](#splinter-release-merge) - Fold an adapter release into its base through brain's merge job

#### splinter release list

List the releases and the aliases pointing at them

```text
splinter release list [OPTIONS]
```

Options:

- `--lineage`: Each release with its lineage walked up, as `splinter lineage ID --up` walks it: the candidate, dataset, training and sources it came from.
- `--depth <N>`: With --lineage: the most edges walked from each release (to the end by default)

#### splinter release export

Write a release as a directory plain brain serves without Splinter: an adapter (`brain serve --checkpoint BASE --serve-adapters DIR`) checked against the release with its manifest for `--adapter-manifest`, or a full candidate's checkpoint (`brain serve --checkpoint DIR`) with every file checked and listed by digest in `checkpoint-manifest.json`; beside it the release's manifest and evaluation report, and a card. With `--gguf TIER`, the release as one quantized GGUF instead, written by brain's export job (an adapter merged into its base by brain first, a checkpoint exported from its digest), the file checked against brain's digest, and `exported.json` relating it to the release, candidate and merge or checkpoint

```text
splinter release export [OPTIONS] --out <DIR> <RELEASE>
```

Arguments:

- `<RELEASE>` (required): The release: an alias, its id, or a unique prefix of its digits; or a run directory (its champion's release), or `RUN#STAGE`.

Options:

- `--out <DIR>` (required): A new or empty directory to write into; one already holding this release's whole export is left as it is, and one holding an interrupted GGUF export of it carries it on.
- `--gguf <TIER>`: Export a quantized GGUF at this tier (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, as brain's export takes them)

#### splinter release admit

Take a learning-factory run's release into the release store: the promoted adapter kept under its digest, the run's promotion recorded as the release's gate (no number the run did not measure), and ALIAS moved to it, so `rollback` moves back along it and a server following the alias swaps onto it. Admitting the same release again stores nothing new. Refused for a run trained on withdrawn data, and for a full candidate (a directory of files; export or publish it instead)

```text
splinter release admit [OPTIONS] --alias <ALIAS> <RUN>
```

Arguments:

- `<RUN>` (required): The run's release: a run directory (its champion's release), or `RUN#STAGE`.

Options:

- `--alias <ALIAS>` (required): The alias moved to it.
- `--unrestricted`: Release it unrestricted; refused unless the terms of its dataset allow every use. Restricted (kept where it was made) by default.

#### splinter release delete-artifact

Delete the artifact (adapter or checkpoint) of a release trained on withdrawn data, as `release list` flags it. The file is written off as erased, so every later use of it is refused with its digest; the release's manifest and lineage stay, and `withdraw affected` still finds it. Nothing is unlearned: copies exported, published or loaded by a server keep the model. Without --apply it only says what would be deleted. Refused for a release that holds no withdrawn data

```text
splinter release delete-artifact [OPTIONS] <RELEASE>
```

Arguments:

- `<RELEASE>` (required): The release: an alias, its id, or a unique prefix of its digits.

Options:

- `--apply`: Delete, rather than say what would be deleted.

#### splinter release merge

Fold an adapter release into its base through brain's merge job; the merged checkpoint's weights are checked against the digest brain reports, and `merged.json` relates it to the release and candidate. A full candidate's release holds every weight already and is refused

```text
splinter release merge [OPTIONS] --out <DIR> <RELEASE>
```

Arguments:

- `<RELEASE>` (required): The release: an alias, its id, or a unique prefix of its digits; or a run directory (its champion's release), or `RUN#STAGE`.

Options:

- `--out <DIR>` (required): A new directory for the checkpoint and its record; the directory of an interrupted merge of the release carries it on, and one holding its record is answered from it.

### splinter rollback

Point an alias back at an earlier release: the one its current release was trained from, or `--to` one it pointed at before or descends from. The release's artifact is checked present and unchanged and the plan shown; the alias moves only on approval (`--yes`, or confirmed at a terminal), and its history is kept

```text
splinter rollback [OPTIONS] <ALIAS>
```

Arguments:

- `<ALIAS>` (required): The alias, e.g. default.

Options:

- `--to <RELEASE>`: The earlier release, by id or a unique prefix of its digits.
- `--yes`: Approve the move without being asked.

### splinter eval

Evaluate a factory run's candidates under another plan into a new run (`RUN --plan PLAN --out DIR`); grade a model closed-book on a file of tasks (`--suite FILE`); or show and freeze the anchor suite

```text
splinter eval [OPTIONS] [RUN]
       splinter eval <COMMAND>
```

Arguments:

- `<RUN>`: A factory run directory, whose candidates `--plan` evaluates; none shows the anchor suite, or grades a model with --suite.

Options:

- `--freeze <FILE>...`: Make these files' tasks (repeat the flag for several) the anchor suite's next version. JSON Lines: {"instruction", "reference", "kind"?}.
- `--suite <FILE>`: Grade --policy closed-book on this file's tasks (the anchor format), keeping every item with its verdict; decides nothing.
- `--policy <REF>`: With --suite: the model graded. Default: `policy:default`.
- `--plan <PLAN>`: The evaluation plan to evaluate the run's candidates under, reusing them (a fork of the run into --out with the recipe's plan replaced)
- `--out <DIR>`: With --plan: the new run directory.

Subcommands:

- [`matrix`](#splinter-eval-matrix) - The continual-learning results matrix of a lineage

#### splinter eval matrix

The continual-learning results matrix of a lineage: what each gate measured of each release on each earlier release's suite, with the metrics read from it. A cell no gate measured is shown absent

```text
splinter eval matrix [OPTIONS]
```

Options:

- `--alias <NAME>`: The alias whose releases are the generations. Default: `default`.

### splinter exam

Put a candidate and the policy it continues to its held-out tasks and have a calibrated judge compare them; or, with --exam-set, to a frozen exam of reserved families, with every verdict kept

```text
splinter exam [OPTIONS] <CANDIDATE>
```

Arguments:

- `<CANDIDATE>` (required): The candidate to examine: its id, or a unique prefix of it.

Options:

- `--judge <REF>`: The model that judges (default: the judge role's model)
- `--prompt <GOAL>`: Also ask the base under this goal, as a prompt-only baseline the candidate is compared with (`learn` uses its goal)
- `--retrieve <SOURCE-ID>...`: Show the model the passages of these stored sources that bear on the question, found by meaning and by exact words, instead of all of one.
- `--passages <N>`: How many passages `--retrieve` shows. Default: `6`.
- `--reranker <REF>`: A model that reads the candidates search found beside the question and moves the ones that bear on it forward.
- `--exam-set <EXAM>`: Put the candidate to this frozen exam (its id, or its manifest file) instead: four arms - the base, the base told who the candidate is to be, the candidate, and the candidate under that prompt - compared per task with the family as the unit of evidence, every verdict kept.
- `--resamples <N>`: With --exam-set: answers per task per arm, the first greedy and the rest sampled [default: 3]
- `--pilot-families <N>`: With --exam-set: put only this many of the exam's families to the candidate, as a pilot that estimates the discordance and clustering.
- `--deployed-only`: With --exam-set: ask only the candidate under the prompt it is deployed with. Nothing is compared in the report; the arms of another report of the same exam (the base, the prompted base, the same tasks and families, greedy answers) are what its verdicts are paired with.
- `--no-voice`: With --exam-set: leave out the voice score, which loads each arm on the device to give the writer's own text a likelihood.
- `--interval-seed <N>`: The seed the bootstrap intervals are resampled with (drawn and printed when not given; the same records and seed give the same intervals)

### splinter select

Choose the step of a run kept with its evaluations by what each writes on the dev suite: right answers, no invented specifics, then voice

```text
splinter select [OPTIONS] --exam-set <EXAM> <CANDIDATE>
```

Arguments:

- `<CANDIDATE>` (required): The candidate, trained with --keep-evaluations: its id, or a unique prefix of it.

Options:

- `--exam-set <EXAM>` (required): The dev suite (its id, or its manifest file) every kept evaluation is put to.
- `--judge <REF>`: The model that judges (default: the judge role's model)
- `--adopt`: Make the chosen evaluation a candidate of its own, to be released.

### splinter exam-report

Analyses done after an exam from what its report kept: labels to calibrate the judge by, and memorisation

```text
splinter exam-report [OPTIONS] <COMMAND>
```

Subcommands:

- [`labels-export`](#splinter-exam-report-labels-export) - Write a blind, stratified, shuffled sample of the exam's answers for a person to label right or wrong, and the key that says which arm gave each and what the judge said
- [`labels-import`](#splinter-exam-report-labels-import) - What a person's labels say of the judge
- [`memorisation`](#splinter-exam-report-memorisation) - How much of each arm's answers is the text the candidate was trained to produce again

#### splinter exam-report labels-export

Write a blind, stratified, shuffled sample of the exam's answers for a person to label right or wrong, and the key that says which arm gave each and what the judge said

```text
splinter exam-report labels-export [OPTIONS] --out <FILE> --key <FILE> <REPORT>
```

Arguments:

- `<REPORT>` (required): The exam report (`exam --exam-set ... --json` output)

Options:

- `--out <FILE>` (required): Where the items to label are written (JSON Lines)
- `--key <FILE>` (required): Where the key is written (JSON)
- `--n <N>`: Items to sample. Default: `400`.
- `--seed <N>`: Varies the sample (drawn and printed when not given; the same report and seed give the same sample)

#### splinter exam-report labels-import

What a person's labels say of the judge: agreement, kappa, false right and false wrong rates, length bias

```text
splinter exam-report labels-import [OPTIONS] --key <FILE> <LABELS>
```

Arguments:

- `<LABELS>` (required): The items, each with its `label` filled in `right` or `wrong`.

Options:

- `--key <FILE>` (required): The key `labels-export` wrote.

#### splinter exam-report memorisation

How much of each arm's answers is the text the candidate was trained to produce again: overlap of 8, 13 and 20 word runs and the longest run

```text
splinter exam-report memorisation [OPTIONS] --candidate <CANDIDATE> <REPORT>
```

Arguments:

- `<REPORT>` (required): The exam report.

Options:

- `--candidate <CANDIDATE>` (required): The candidate the report is of.

### splinter exam-set

Make and show frozen exams: families reserved from sources, tasks written from their text alone

```text
splinter exam-set [OPTIONS] <COMMAND>
```

Subcommands:

- [`create`](#splinter-exam-set-create) - Capture the sources, reserve families of them, write the exam from that text alone and freeze it
- [`power`](#splinter-exam-set-power) - Simulate the planned paired test to size an exam before it is paid for
- [`show`](#splinter-exam-set-show) - Show a frozen exam

#### splinter exam-set create

Capture the sources, reserve families of them, write the exam from that text alone and freeze it

```text
splinter exam-set create [OPTIONS] <SOURCE>...
```

Arguments:

- `<SOURCE>...` (required): Files, directories, `cmd:<command>` (quoted as one argument), or stored source ids.

Options:

- `--families <N>`: How many families to reserve. Default: `50`.
- `--tasks-per-family <N>`: Tasks of each family of the final test. Default: `8`.
- `--dev-families <N>`: How many more families to reserve for the dev suite. Default: `50`.
- `--dev-tasks-per-family <N>`: Tasks of each dev family. Default: `4`.
- `--kinds <K,..>...`: Task kinds, comma-separated. Default: `converse,advise,explain`.
- `--generator <REF>`: The model that writes the tasks (default: the policy)
- `--goal <TEXT>`: What the learner is after; steers the tasks.
- `--persona <NAME>`: Who wrote the sources, when they are one person's.
- `--seed <N>`: Varies which families are reserved (drawn and printed when not given; the same seed over the same sources reserves the same families, and exams are comparable across runs only when they share one)
- `--not-trained-by <CANDIDATE>...`: A candidate (repeat the flag for several) whose training, and that of the releases it continues, no reserved family may overlap: the exam is for measuring it.

#### splinter exam-set power

Simulate the planned paired test to size an exam before it is paid for: its power at an assumed effect, and how often it calls a difference that is not there

```text
splinter exam-set power [OPTIONS]
```

Options:

- `--families <N>`: Families of the exam. Default: `50`.
- `--tasks-per-family <N>`: Tasks of each. Default: `8`.
- `--effect <SHARE>`: The lead of the first arm in the share of tasks right (0.10 is ten points) Default: `0.1`.
- `--discordance <SHARE>`: The share of tasks only one of the arms gets right. Default: `0.3`.
- `--icc <RHO>`: The intraclass correlation of the per-task difference in a family. Default: `0.1`.
- `--from-report <FILE>`: Take the discordance and the intraclass correlation of the primary comparison from the report of a pilot (`exam --json` output), not from an assumption.
- `--replicates <N>`: Simulated exams. Default: `400`.
- `--training-runs <N>`: The training runs the result will rest on: fewer than three, or fewer than a hundred families, and it is labelled a pilot. Default: `1`.
- `--seed <N>`: Seeds the simulation (drawn and printed when not given; the same plan and seed give the same answer)

#### splinter exam-set show

Show a frozen exam

```text
splinter exam-set show [OPTIONS] <EXAM>
```

Arguments:

- `<EXAM>` (required): Its id, or its manifest file.

### splinter runs

List, inspect and cancel runs

```text
splinter runs [OPTIONS] <COMMAND>
```

Subcommands:

- [`list`](#splinter-runs-list) - List the recorded runs
- [`show`](#splinter-runs-show) - Show one run's record
- [`cancel`](#splinter-runs-cancel) - Ask a run in progress to stop

#### splinter runs list

List the recorded runs

```text
splinter runs list [OPTIONS]
```

#### splinter runs show

Show one run's record: arguments, stages, status, outputs

```text
splinter runs show [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): The run's id.

#### splinter runs cancel

Ask a run in progress to stop

```text
splinter runs cancel [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): The run's id.

### splinter jobs

Submit work that runs outside this process, list it, reconcile it after a restart, retry a failed attempt, show one job or cancel one; plain `jobs` lists the subcommands

```text
splinter jobs [OPTIONS] [COMMAND]
```

Subcommands:

- [`submit`](#splinter-jobs-submit) - Submit a program as one job and return as soon as its workers are started and detached
- [`list`](#splinter-jobs-list) - List the submitted jobs and the state each was last seen in
- [`reconcile`](#splinter-jobs-reconcile) - Ask each unfinished job's launcher what became of it and record the answer
- [`retry`](#splinter-jobs-retry) - Start the next attempt of every job whose last attempt failed and whose retry policy allows another
- [`show`](#splinter-jobs-show) - Show one job, its state and the specification it runs
- [`run-served`](#splinter-jobs-run-served) - Run one `brain/train` action (`speech_sft`, `full_train`, `train`, ...) on the brain servers as one job
- [`cancel`](#splinter-jobs-cancel) - Stop a job's workers and record it cancelled

#### splinter jobs submit

Submit a program as one job and return as soon as its workers are started and detached

```text
splinter jobs submit [OPTIONS] <PROGRAM ARG...>...
```

Arguments:

- `<PROGRAM ARG...>...` (required): The program and its arguments, run directly and never through a shell. `{rank}` and `{world}` are filled in for each worker.

Options:

- `--distributed`: Prepare a distributed training job: write its plan and a fresh owner-only secret into every attempt directory before launching and append `--job-plan <file>`, `--job-rank <rank>` and `--job-secret <file>` to each worker. The plan registers the ranks on the address of the machine rank 0 runs on: this machine's loopback for a local job, the first node's address for a job on the allocation's nodes. `{local_rank}` in the command is a rank's place on its node.
- `--nodes <N>`: How many machines the job is placed on. Default: `1`.
- `--ranks-per-node <N>`: How many workers run on each machine. Default: `1`.
- `--gpus-per-rank <N>`: How many accelerators each worker may use (`0` for none) Default: `0`.
- `--wall-clock <SECONDS>`: The job's wall clock in seconds; a worker that outlives it is stopped and the job fails with exit code 124. `0` for no bound. Default: `0`.
- `--attempts <N>`: Attempts in all, including the first. Default: `1`.

#### splinter jobs list

List the submitted jobs and the state each was last seen in

```text
splinter jobs list [OPTIONS]
```

#### splinter jobs reconcile

Ask each unfinished job's launcher what became of it and record the answer: completed, failed, or lost when nothing can account for it

```text
splinter jobs reconcile [OPTIONS]
```

#### splinter jobs retry

Start the next attempt of every job whose last attempt failed and whose retry policy allows another

```text
splinter jobs retry [OPTIONS]
```

#### splinter jobs show

Show one job, its state and the specification it runs

```text
splinter jobs show [OPTIONS] <JOB>
```

Arguments:

- `<JOB>` (required): The job's digest, or a unique prefix of its hex.

#### splinter jobs run-served

Run one `brain/train` action (`speech_sft`, `full_train`, `train`, ...) on the brain servers as one job: over every card of every server when the action takes `cards` and `job`, else on one card. Inside an allocation the servers are started on its nodes (one step, one server per node) and stopped after; `--brain-endpoint` uses running ones. Rank 0's step frames are printed as JSON lines on stdout as they come; Ctrl-C cancels the job on every server

```text
splinter jobs run-served [OPTIONS] --action <ACTION> --params <FILE>
```

Options:

- `--model <MODEL>`: The served model whose action it is: `brain/train` (brain's language-model trainers) or a model with its own trainer (`brain/textrec`, `brain/yolov8`) Default: `brain/train`.
- `--action <ACTION>` (required): The action, as the servers' `GET /v1/capabilities` lists it.
- `--params <FILE>` (required): A file holding the action's params as one JSON object, as brain takes them; `cards` and `job` are set by the spread, and a `seed` left out is drawn and reported.
- `--artifact <PARAM=FILE>...`: `PARAM=FILE`: publish FILE to the servers' artifact store and set PARAM to its digest (`dataset_digest=train.bttshrd`); repeat for more.
- `--out <DIR>`: Fetch the files the job publishes (a checkpoint, an adapter, a training record) into DIR by digest, each verified, with the result as `result.json`.

#### splinter jobs cancel

Stop a job's workers and record it cancelled

```text
splinter jobs cancel [OPTIONS] <JOB>
```

Arguments:

- `<JOB>` (required): The job's digest, or a unique prefix of its hex.

### splinter project

The project in the working directory (a task repository, with what its `splinter.yaml` pins): its runs and what each needs, and every dead controller of an unfinished, unchanged run restarted

```text
splinter project [OPTIONS] <COMMAND>
```

Subcommands:

- [`status`](#splinter-project-status) - Every run under the project's run roots, read without writing to it
- [`recover`](#splinter-project-recover) - Reconcile the jobs, then restart the controller of every `resumable` run once, and list every run that needs a person
- [`serve`](#splinter-project-serve) - Serve the project read-only over HTTP until interrupted

#### splinter project status

Every run under the project's run roots, read without writing to it: its stages, its lease, the job that runs its controller, and what it needs (`complete`, `running`, `resumable`, `changed`, `cancelled` or `attention`, with why and what a person can do)

```text
splinter project status [OPTIONS]
```

#### splinter project recover

Reconcile the jobs, then restart the controller of every `resumable` run once, and list every run that needs a person; a dry run that changes nothing unless --apply is given. An external job whose fate is unknown is never submitted again

```text
splinter project recover [OPTIONS]
```

Options:

- `--apply`: Act: reconcile the jobs and restart the controllers.

#### splinter project serve

Serve the project read-only over HTTP until interrupted: its status and every run's stages, trials, traces, progress and events, as the query verbs print them, behind a bearer token written (`0600`) to `project-endpoint.token` in the state root; beyond loopback over TLS under an authority made for it, published to `project-endpoint.ca.pem` beside the token. No route changes anything

```text
splinter project serve [OPTIONS]
```

Options:

- `--listen <ADDR>`: The address to listen on (default: a free port on loopback) Default: `127.0.0.1:0`.
- `--allow-plaintext`: Serve beyond loopback in plaintext instead of TLS: its token and answers then cross the network in the clear.

### splinter state

Show, maintain, verify, repair, archive and restore the state: the experience database and the files it tracks

```text
splinter state [OPTIONS] <COMMAND>
```

Subcommands:

- [`status`](#splinter-state-status) - What the experience database holds, as files
- [`maintain`](#splinter-state-maintain) - Merge small files, index what is not indexed and retire finished writers
- [`unpin`](#splinter-state-unpin) - Let go of a snapshot a dataset (or another holder) keeps alive, named as `state status` lists it, so its files can be collected
- [`verify`](#splinter-state-verify) - Check the database and every file it tracks, and report each one that is missing or damaged
- [`repair`](#splinter-state-repair) - Recover what verify finds
- [`archive`](#splinter-state-archive) - Pack the database and the files it tracks into one archive
- [`pack`](#splinter-state-pack) - Rewrite the experience database into the packed layout
- [`restore`](#splinter-state-restore) - Unpack an archive (and the archives an incremental one was made after) into an empty state root, verifying everything first

#### splinter state status

What the experience database holds, as files

```text
splinter state status [OPTIONS]
```

#### splinter state maintain

Merge small files, index what is not indexed and retire finished writers; nothing stored changes

```text
splinter state maintain [OPTIONS]
```

Options:

- `--collect`: Also delete files nothing reaches that are past their grace period; a snapshot a dataset pinned is never touched.

#### splinter state unpin

Let go of a snapshot a dataset (or another holder) keeps alive, named as `state status` lists it, so its files can be collected

```text
splinter state unpin [OPTIONS] <HOLDER>
```

Arguments:

- `<HOLDER>` (required): The holder's name.

#### splinter state verify

Check the database and every file it tracks, and report each one that is missing or damaged; exits 1 when anything is

```text
splinter state verify [OPTIONS]
```

Options:

- `--deep`: Read every byte instead of only checking sizes.

#### splinter state repair

Recover what verify finds: fill holes from copies (archives or other state roots), rebuild indexes, and with --accept-loss write off what no copy has

```text
splinter state repair [OPTIONS]
```

Options:

- `--from <PATH>...`: A copy to take missing files from: an archive file, or another state root. May be given more than once.
- `--accept-loss`: Give up on what no copy has: withdraw damaged database files and record lost artifacts in the ledger, which `state status` lists.

#### splinter state archive

Pack the database and the files it tracks into one archive; the same state always gives the same bytes

```text
splinter state archive [OPTIONS] <FILE>
```

Arguments:

- `<FILE>` (required): Where to write the archive (a .tar.zst)

Options:

- `--no-artifacts`: Leave the artifacts (adapters, datasets) out.
- `--since <ARCHIVE>`: An earlier archive: carry only what it lacks. Restore the result together with that archive.

#### splinter state pack

Rewrite the experience database into the packed layout: a few large files instead of one or more per experience, every object verified on the way. A packed database is compacted. Stop every process using the state first

```text
splinter state pack [OPTIONS]
```

#### splinter state restore

Unpack an archive (and the archives an incremental one was made after) into an empty state root, verifying everything first

```text
splinter state restore [OPTIONS] <FILES>...
```

Arguments:

- `<FILES>...` (required): The archive to restore, then any it builds on.

### splinter lineage

Trace any artifact up to where it came from (down to source bytes) and down to everything that came from it

```text
splinter lineage [OPTIONS] <ID>
```

Arguments:

- `<ID>` (required): Any artifact's id - a source, task, experience, dataset, candidate, release, answer, ... - or a unique prefix of it.

Options:

- `--up`: Only where it came from.
- `--down`: Only what came from it.
- `--both`: Both ways (the default)
- `--depth <N>`: The most edges walked from it (default: all the way)

### splinter publish

Publish experience sets, datasets, candidates and signed aggregate verdicts as one tagged, immutable revision of a private Hugging Face dataset repository; sealed and item-level material is refused

```text
splinter publish [OPTIONS] --repo <OWNER/NAME>
       splinter publish <COMMAND>
```

Options:

- `--repo <OWNER/NAME>` (required): The dataset repository, `owner/name`; created private when missing, and refused unless the Hub states it private.
- `--set <SET>...`: An experience set, by id or unique prefix (repeatable)
- `--dataset <DATASET>...`: A dataset, by id or unique prefix (repeatable)
- `--candidate <CANDIDATE>...`: A trained candidate, by id or unique prefix (repeatable); its adapter, training record and the datasets it was trained on come along.
- `--verdict <FILE>...`: A signed aggregate verdict of the examiner (repeatable)
- `--examiner-key <FILE>`: The examiner's public key the verdicts verify under.
- `--hub-endpoint <URL>`: The Hub to talk to (a local emulator's `http://127.0.0.1:PORT` in a test) Default: `https://huggingface.co`.
- `--token-file <FILE>`: A file holding the access token (name the `hf` CLI's own, `~/.cache/huggingface/token`, to use it); without it, calls are anonymous.

Subcommands:

- [`model`](#splinter-publish-model) - Publish a release to a Hugging Face model repository

#### splinter publish model

Publish a release to a Hugging Face model repository: the adapter (checked against its released digest), the files plain brain serves it from, and a model card generated from its evidence (training, datasets and their terms, every gate check with what it measured, limits). Private unless --public is approved; the release's terms must allow passing on what was built, and a recognised secret or item-level evaluation material in what would be sent refuses it

```text
splinter publish model [OPTIONS] --repo <OWNER/NAME> <RELEASE>
```

Arguments:

- `<RELEASE>` (required): The release: an alias, its id, or a unique prefix of its digits; or a run directory (its champion's release), or `RUN#STAGE`.

Options:

- `--repo <OWNER/NAME>` (required): The model repository, `owner/name`; created private when missing.
- `--license <LICENSE>`: The model's licence for its card (an SPDX id, or `other`); the base's own licence from its model metadata when left out. --public needs one of the two.
- `--public`: Make the repository public once the release is committed; asks for confirmation at a terminal, and needs --yes otherwise. Only a release made for unrestricted distribution is published public.
- `--yes`: Approve --public without being asked.
- `--hub-endpoint <URL>`: The Hub to talk to (a local emulator's `http://127.0.0.1:PORT` in a test) Default: `https://huggingface.co`.
- `--token-file <FILE>`: A file holding the access token (name the `hf` CLI's own, `~/.cache/huggingface/token`, to use it); without it, calls are anonymous.

### splinter config

Read and change this machine's settings (connections and operator grants), one validated file

```text
splinter config [OPTIONS] <COMMAND>
```

Subcommands:

- [`show`](#splinter-config-show) - Print the file's path and its effective content
- [`get`](#splinter-config-get) - Print one value
- [`set`](#splinter-config-set) - Set one value, given as YAML (`set connections.hosted.token file:/etc/splinter/hosted.key`, `set connections.brain '{protocol
- [`reset`](#splinter-config-reset) - Remove one value, or with --all return the file to the empty default
- [`schema`](#splinter-config-schema) - Print the JSON Schema of the file
- [`path`](#splinter-config-path) - Print the file's path
- [`import`](#splinter-config-import) - Move the settings of the older `connections.yaml` and `operators.yaml` beside the file into it, then remove them

#### splinter config show

Print the file's path and its effective content; a missing file shows the empty default

```text
splinter config show [OPTIONS]
```

#### splinter config get

Print one value. KEY is a dotted path, with `[name]` for a name that holds dots: `connections.hosted.url`, `operators[exam.sealed].network`

```text
splinter config get [OPTIONS] <KEY>
```

Arguments:

- `<KEY>` (required): The key to read.

#### splinter config set

Set one value, given as YAML (`set connections.hosted.token file:/etc/splinter/hosted.key`, `set connections.brain '{protocol: openai, url: "http://127.0.0.1:8990/v1"}'`). The whole file is validated against the schema first: a refused write changes nothing

```text
splinter config set [OPTIONS] <KEY> <VALUE>
```

Arguments:

- `<KEY>` (required): The key to write.
- `<VALUE>` (required): The value, as YAML.

#### splinter config reset

Remove one value, or with --all return the file to the empty default

```text
splinter config reset [OPTIONS] [KEY]
```

Arguments:

- `<KEY>`: The key to remove.

Options:

- `--all`: Return the whole file to the empty default.

#### splinter config schema

Print the JSON Schema of the file

```text
splinter config schema [OPTIONS]
```

#### splinter config path

Print the file's path

```text
splinter config path [OPTIONS]
```

#### splinter config import

Move the settings of the older `connections.yaml` and `operators.yaml` beside the file into it, then remove them

```text
splinter config import [OPTIONS]
```
