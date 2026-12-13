// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The flags every command takes: where state lives, how output is printed,
//! and the knobs of the models it reaches.

use std::path::PathBuf;

use clap::{ArgAction, Args};
use splinter_sdk::config::{LauncherKind, DEFAULT_REMOTE_CONCURRENCY, DEFAULT_SOLVE_DEADLINE};
use splinter_sdk::factory::run::DEFAULT_CONCURRENT_STAGES;
use splinter_sdk::vocabulary::prompt::CodingPrompt;

/// Flags every command takes, meaning the same everywhere.
#[derive(Clone, Debug, Default, Args)]
pub struct Global {
    /// Which hardware models run on.
    #[command(flatten)]
    pub device: splinter_sdk::device::DeviceFlags,
    /// The machine configuration file: connections and operator grants
    /// (default: `$XDG_CONFIG_HOME/splinter/config.yaml`, else
    /// `~/.config/splinter/config.yaml`). See `splinter config`.
    #[arg(long, global = true, value_name = "FILE")]
    pub config: Option<PathBuf>,
    /// The execution worker that runs a learning factory's agent attempts
    /// (default: the first `splinter-harbor-worker` on `PATH`).
    #[arg(long, global = true, value_name = "FILE")]
    pub harbor_worker: Option<PathBuf>,
    /// The `sven` executable the execution worker runs agents of that name
    /// with (default: the first on `PATH`).
    #[arg(long, global = true, value_name = "FILE")]
    pub sven_bin: Option<PathBuf>,
    /// The `claude` executable the execution worker runs `claude-code` agents
    /// with (default: the first on `PATH`).
    #[arg(long, global = true, value_name = "FILE")]
    pub claude_bin: Option<PathBuf>,
    /// The `codex` executable the execution worker runs `codex` agents with
    /// (default: the first on `PATH`).
    #[arg(long, global = true, value_name = "FILE")]
    pub codex_bin: Option<PathBuf>,
    /// The `splinter-confine` launcher the execution worker's `confined`
    /// sandbox runs under (default: the first on `PATH`).
    #[arg(long, global = true, value_name = "FILE")]
    pub confine_bin: Option<PathBuf>,
    /// The address the execution worker's model gateway listens on and its
    /// sandboxes reach it at (default: 127.0.0.1); a gateway-only network on
    /// docker needs one named.
    #[arg(long, global = true, value_name = "HOST")]
    pub gateway_host: Option<String>,
    /// The state root (default: ~/.splinter).
    #[arg(long, global = true, value_name = "DIR")]
    pub state: Option<PathBuf>,
    /// The controller name recorded with each job this process submits and
    /// the claim it takes on one (default: this machine's host name).
    #[arg(long, global = true, value_name = "NAME")]
    pub job_owner: Option<String>,
    /// On Ctrl-C (or SIGTERM), exit at once and leave the brain training jobs
    /// of the command running, instead of cancelling them through brain's API
    /// (`DELETE /v1/jobs/{id}`) first; running the same command again
    /// continues each job from its last saved state. A second Ctrl-C always
    /// exits at once.
    #[arg(long, global = true)]
    pub detach_on_interrupt: bool,
    /// Where a submitted job's attempt directories are written (default:
    /// `jobs` under the state root).
    #[arg(long, global = true, value_name = "DIR")]
    pub job_attempt_root: Option<PathBuf>,
    /// How each submitted job's workers are started: `local` runs them on
    /// this machine, `slurm` submits the job to Slurm's batch system,
    /// `slurm-step` runs every rank as a task of one step on the usable nodes
    /// of the allocation this process runs inside (default: `auto`, which is
    /// `slurm-step` inside an allocation that spans nodes and `local`
    /// otherwise).
    #[arg(long, global = true, value_name = "KIND", value_parser = launcher_kind)]
    pub job_launcher: Option<LauncherKind>,
    /// The `sbatch` program a `slurm` job is submitted with; required when
    /// `--job-launcher slurm` is given.
    #[arg(long, global = true, value_name = "PATH")]
    pub slurm_sbatch: Option<PathBuf>,
    /// The `squeue` program that reports a `slurm` job's state; required when
    /// `--job-launcher slurm` is given.
    #[arg(long, global = true, value_name = "PATH")]
    pub slurm_squeue: Option<PathBuf>,
    /// The `scancel` program that stops a `slurm` job; required when
    /// `--job-launcher slurm` is given.
    #[arg(long, global = true, value_name = "PATH")]
    pub slurm_scancel: Option<PathBuf>,
    /// An argument every `slurm` submission passes to `sbatch` before the
    /// script (for example `--partition=debug`); repeat for more.
    #[arg(
        long = "slurm-arg",
        global = true,
        value_name = "ARG",
        allow_hyphen_values = true
    )]
    pub slurm_arg: Vec<String>,
    /// brain's model store, where `local:<org>/<model>` names a checkpoint
    /// (default: the store `brain pull` fills).
    #[arg(long, global = true, value_name = "DIR")]
    pub models_dir: Option<PathBuf>,
    /// The checkpoint the policy trains and `policy:default` serves: a path,
    /// or a name in the model store (default: Qwen/Qwen3-0.6B).
    #[arg(long, global = true, value_name = "CHECKPOINT")]
    pub policy_base: Option<String>,
    /// The model that plans a learning run, writes its tasks, teaches what the
    /// policy cannot answer and judges, when the command names none for a
    /// role (default: the strongest chat model in the model store that fits a
    /// card, else the policy).
    #[arg(long, global = true, value_name = "REF")]
    pub assistant_model: Option<String>,
    /// The model that judges answers in place of the assistant, so the judge
    /// is another model than the one that wrote what it grades.
    #[arg(long, global = true, value_name = "REF")]
    pub judge_model: Option<String>,
    /// The model that reads a sentence (`splinter "learn ..."`) in place of
    /// the assistant.
    #[arg(long, global = true, value_name = "REF")]
    pub front_door_model: Option<String>,
    /// The fewest controls a judge is measured on before its verdicts count.
    #[arg(long, global = true, value_name = "N", value_parser = clap::value_parser!(u64).range(1..),
        help = format!("The fewest controls a judge is measured on before its verdicts count \
                        [default: {}]", splinter_sdk::config::DEFAULT_MIN_CALIBRATION_CONTROLS))]
    pub min_calibration_controls: Option<u64>,
    /// A docker client: with --workspace-image, a project's commands run in a
    /// container with no network.
    #[arg(long, global = true, value_name = "PATH", requires = "workspace_image")]
    pub docker: Option<PathBuf>,
    /// The image, pinned by digest (`name@sha256:...`), a project's commands
    /// run in under --docker.
    #[arg(long, global = true, value_name = "IMAGE", requires = "docker")]
    pub workspace_image: Option<String>,
    /// Where trees are laid out for repository tasks (default: under the
    /// state root).
    #[arg(long, global = true, value_name = "DIR")]
    pub workspace_scratch: Option<PathBuf>,
    /// A cargo home the commands of a Cargo project build offline from.
    #[arg(long, global = true, value_name = "DIR")]
    pub cargo_home: Option<PathBuf>,
    /// Hold the frozen base the policy trains at bf16, half the bytes of
    /// fp32: what a 7B base needs to train on one 24 GiB card. A fact about
    /// this machine, so it applies to every command that trains, a sentence's
    /// run included.
    #[arg(long, global = true)]
    pub bf16_base: bool,
    /// The foreign GPU contexts that existed when this command started, as
    /// the GPU lease counted them; recorded with the run.
    #[arg(long, global = true, value_name = "N")]
    pub gpu_contexts: Option<u32>,
    /// Print machine-readable JSON on stdout instead of text.
    #[arg(long, global = true, conflicts_with = "yaml")]
    pub json: bool,
    /// Print machine-readable YAML on stdout instead of text: the same value,
    /// with the same field names, that --json prints.
    #[arg(long, global = true)]
    pub yaml: bool,
    /// Report more as work goes (each stage's full summary).
    #[arg(short, long, global = true, action = ArgAction::Count)]
    pub verbose: u8,
    /// Permit models reached over the network (remote:...); without it every
    /// model runs locally.
    #[arg(long, global = true)]
    pub allow_remote: bool,
    /// Limit the policy model's context to this many tokens (default: the
    /// largest its checkpoint supports); for a policy too large for the
    /// card at that size. Another model is limited by its reference,
    /// `local:<checkpoint>@<tokens>`.
    #[arg(long, global = true, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
    pub policy_context_tokens: Option<u32>,
    /// How many requests to a model reached over an API may be in flight at
    /// once (a model run on this machine's device is asked one at a time).
    #[arg(long, global = true, value_name = "N", value_parser = clap::value_parser!(u32).range(1..),
        help = format!("How many requests to a model reached over an API may be in flight at \
                        once [default: {DEFAULT_REMOTE_CONCURRENCY}]"))]
    pub remote_concurrency: Option<u32>,
    /// How many stages of a factory run (`run`, `resume`, `fork`, `play`,
    /// `eval`) may run at once: every stage whose inputs are committed
    /// starts, up to this many; 1 runs them one at a time, in plan order.
    #[arg(long, global = true, value_name = "N", value_parser = clap::value_parser!(u32).range(1..),
        help = format!("How many stages of a factory run may run at once; 1 runs them one at a \
                        time, in plan order [default: {DEFAULT_CONCURRENT_STAGES}]"))]
    pub concurrent_stages: Option<u32>,
    /// The release manifest the brain endpoints follow
    /// (`brain serve --adapter-manifest FILE`): an adapter they do not list,
    /// such as a release candidate, is offered by publishing it there and
    /// waited for. A manifest offers one adapter at a time.
    #[arg(long, global = true, value_name = "FILE")]
    pub brain_adapter_manifest: Option<PathBuf>,
    /// The adapter directory the brain endpoints serve
    /// (`brain serve --serve-adapters DIR`): an adapter they do not list is
    /// offered by writing it there and waited for. Every adapter written there
    /// is a model of its own, so a champion and its candidate are served at
    /// once, as an examination of the pair needs.
    #[arg(
        long,
        global = true,
        value_name = "DIR",
        conflicts_with = "brain_adapter_manifest"
    )]
    pub brain_adapter_dir: Option<PathBuf>,
    /// A brain server, apart from --brain-endpoint, that an online run's watchdog evaluates its versions on (its base
    /// URL, ending in `/v1`); repeat for more. Each serves the base with `--training` and reaches the same
    /// artifact store, and is reached with --brain-key-file's key: a version under comparison is served there from
    /// the store, and the comparison's tasks are spread over them. Without one, evaluations run on the learner's
    /// server.
    #[arg(long, global = true, value_name = "URL")]
    pub brain_eval_endpoint: Vec<String>,
    /// The artifact store the brain endpoints train through
    /// (`brain serve --training --artifact-store DIR`): a directory both
    /// they and this machine reach, in which datasets are published, named
    /// by their BLAKE3 digest, and trained adapters are found. With
    /// endpoints, a supervised or policy-gradient training run is a job of
    /// the service and needs it.
    #[arg(long, global = true, value_name = "DIR")]
    pub brain_artifact_store: Option<PathBuf>,
    /// How many attempts are asked of the brain server at once, in all (set
    /// to its `--max-batch`); the width of the server this process starts
    /// when no endpoint is named.
    #[arg(long, global = true, value_name = "N", value_parser = clap::value_parser!(u32).range(1..),
        help = format!("How many attempts are asked of the brain server at once, in all \
                        (set to its --max-batch) [default: {} per endpoint]",
                        splinter_sdk::model::endpoint::DEFAULT_ATTEMPTS_PER_ENDPOINT))]
    pub attempt_concurrency: Option<u32>,
    /// The wall-clock bound of one task's solve, a guard for a stuck episode.
    #[arg(long, global = true, value_name = "SECONDS", value_parser = clap::value_parser!(u64).range(1..),
        help = format!("How many seconds one task's solve may take on the wall clock \
                        [default: {}]", DEFAULT_SOLVE_DEADLINE.as_secs()))]
    pub solve_deadline: Option<u64>,
    /// The most bytes kept of each output stream of a project's test run
    /// (practice, solve, eval): past it the middle is elided and the head
    /// and tail kept, so a verbose report is still read from its summary.
    #[arg(long, global = true, value_name = "BYTES",
        value_parser = clap::value_parser!(u64).range(1024..),
        help = format!("Bytes kept of each output stream of a test run [default: {}]",
            splinter_sdk::config::WORKSPACE_OUTPUT_CAP_BYTES))]
    pub test_output_cap: Option<u64>,
    /// Let a project's commands (the solver's shell, the test runs) see the
    /// whole filesystem where the kernel cannot confine them to their tree.
    /// Without it such a run is refused; the environment record says when it
    /// was allowed.
    #[arg(long, global = true)]
    pub allow_unconfined_workspace: bool,
    /// Let a project's commands (the solver's shell, the test runs) use the
    /// network. Without it they cannot connect anywhere, a model server on
    /// the loopback included; the environment record says when it was
    /// allowed.
    #[arg(long, global = true)]
    pub allow_workspace_network: bool,
    /// Bound the processes and threads one project command may start. Part
    /// of the environment record, so tasks generated without it name a
    /// different environment.
    #[arg(long, global = true, value_name = "N",
        value_parser = clap::value_parser!(u64).range(1..))]
    pub workspace_max_processes: Option<u64>,
    /// A variable every project command runs with (for example
    /// `PYTHONDONTWRITEBYTECODE=1`, so a Python project leaves no bytecode
    /// caches in the tree the solver reads); repeat for more. Part of the
    /// environment record, so tasks generated with it name a different
    /// environment than tasks generated without it.
    #[arg(long, global = true, value_name = "NAME=VALUE", value_parser = workspace_variable)]
    pub workspace_env: Vec<(String, String)>,
    /// Bound the address space of each process of a project command, in GiB
    /// (32 when not given). A command that maps more fails to allocate. Part
    /// of the environment record, so tasks generated with a bound name a
    /// different environment from those without.
    #[arg(long, global = true, value_name = "GIB",
        value_parser = clap::value_parser!(u64).range(1..=1024))]
    pub workspace_memory_gib: Option<u64>,
    /// Bound the memory the processes of one project command hold together,
    /// in GiB (24 when not given); 0 names no bound, which offers the
    /// environment of the tasks stored before the bound existed (they are
    /// refused otherwise). Part of the environment record.
    #[arg(long, global = true, value_name = "GIB",
        value_parser = clap::value_parser!(u64).range(0..=1024))]
    pub workspace_tree_memory_gib: Option<u64>,
    /// A directory searched before the system's for the interpreters code
    /// runs in (`lua` is Lua 5.1 and no other: `make deps/lua` builds the
    /// pinned one); repeat for more.
    #[arg(long, global = true, value_name = "DIR")]
    pub runtime_dir: Vec<PathBuf>,
    /// The sampling temperature, 0 to 2, asked of a model reached through
    /// sven's providers (the provider's own default when not given). The
    /// same flag sets the pass@k sampling of a verb that measures it; when
    /// given twice, the last wins.
    #[arg(long, global = true, value_name = "T", value_parser = served_temperature)]
    pub temperature: Option<f32>,
    /// Nucleus sampling (`top_p`, above 0 up to 1) asked of a model reached
    /// through sven's providers; the server's own default when not given.
    #[arg(long, global = true, value_name = "P", value_parser = served_top_p)]
    pub top_p: Option<f32>,
    /// Sampling among the K most likely tokens (`top_k`) asked of a model
    /// reached through sven's providers; the server's own default when not
    /// given.
    #[arg(long, global = true, value_name = "K",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub top_k: Option<u32>,
    /// The seed every request of a model reached through sven's providers
    /// carries, so that a sampled attempt is reproducible; recorded with the
    /// attempt. The server draws its own when not given.
    #[arg(long, global = true, value_name = "SEED")]
    pub sampling_seed: Option<u64>,
    /// Let a model reason before it answers (the request says so); without
    /// it a brain server, or an OpenAI-compatible server on this machine or a
    /// private network, is asked for no reasoning block. Covers every model the
    /// run calls, whatever its role, except where a connection's own `thinking`
    /// says otherwise. Another OpenAI-compatible server, a host of the local
    /// network addressed by name included, is sent the control only when the
    /// connection states `thinking` or this flag is given; OpenAI's own API
    /// and Anthropic connections are not controlled. Recorded with the
    /// attempt and in the run's pinned connections.
    #[arg(long, global = true)]
    pub thinking: bool,
    /// With --thinking: the most tokens the model may think in one response;
    /// the server closes the thought there and the model goes on to its
    /// answer. Recorded with the attempt. Unbounded when not given.
    #[arg(long, global = true, value_name = "N", requires = "thinking",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub thinking_budget: Option<u32>,
    /// The coding-agent system prompt a solver of a repository works under:
    /// `coding-agent-1` or `coding-agent-2`. The registered protocol's prompt
    /// when not given; the prompt's id and digest are recorded with each
    /// attempt.
    #[arg(long, global = true, value_name = "ID", value_parser = coding_prompt)]
    pub coding_prompt: Option<CodingPrompt>,
}

impl Global {
    /// How the command prints what it reports.
    pub fn format(&self) -> crate::output::Format {
        crate::output::Format::from_flags(self.json, self.yaml)
    }
}

fn launcher_kind(name: &str) -> Result<LauncherKind, String> {
    LauncherKind::parse(name).map_err(|error| error.to_string())
}

fn coding_prompt(id: &str) -> Result<CodingPrompt, String> {
    CodingPrompt::from_id(id).ok_or_else(|| {
        let known: Vec<&str> = CodingPrompt::ALL.iter().map(|p| p.id()).collect();
        format!("{id:?} is not a coding-agent prompt ({})", known.join(", "))
    })
}

fn served_top_p(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(p) if p > 0.0 && p <= 1.0 => Ok(p),
        _ => Err(format!("{text:?} is not a top-p above 0 and up to 1")),
    }
}

fn served_temperature(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(t) if (0.0..=2.0).contains(&t) => Ok(t),
        _ => Err(format!("{text:?} is not a temperature from 0 to 2")),
    }
}

/// `NAME=VALUE`, a variable for a project's commands: a name of letters,
/// digits and underscores that does not start with a digit, and not one the
/// sandbox sets for each command itself (`HOME`, `TMPDIR`), whose value would
/// be replaced.
fn workspace_variable(text: &str) -> Result<(String, String), String> {
    let (name, value) = text
        .split_once('=')
        .ok_or_else(|| format!("{text:?} is not NAME=VALUE"))?;
    let valid = !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !valid {
        return Err(format!("{name:?} is not a variable name"));
    }
    if matches!(name, "HOME" | "TMPDIR") {
        return Err(format!("{name} is set by the sandbox for each command"));
    }
    Ok((name.to_string(), value.to_string()))
}
