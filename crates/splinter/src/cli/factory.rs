// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories that take a model from
// agent rollouts to an evaluated, released candidate, for its clients. If
// your team needs expertise in model fine-tuning pipelines, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The learning factory's commands: a recipe of the task repository (the
//! working directory) is validated, planned and run into a run directory,
//! which every other command takes.

use std::path::PathBuf;

use clap::Args;

/// The values a recipe leaves to its runner, given at invocation: what
/// `validate`, `plan`, `run` and `fork` bind it with. A bound recipe is the
/// recipe stating the same values; precedence is the recipe, then
/// `--bindings`, then the flags.
#[derive(Debug, Args)]
pub struct BindingArgs {
    /// Bind an input the recipe declares without a path to a file or
    /// directory of this machine, NAME=PATH; repeat for more paths. It is
    /// copied into the run, never read in place.
    #[arg(long, value_name = "NAME=PATH")]
    pub input: Vec<String>,
    /// Bind a model role the recipe leaves open, ROLE=CONNECTION:MODEL
    /// (`student=brain:Qwen/Qwen3-4B`).
    #[arg(long, value_name = "ROLE=REF")]
    pub model: Vec<String>,
    /// Set a recipe parameter, NAME=VALUE, the value read as YAML and
    /// checked against the parameter's declared type (`train=false`).
    #[arg(long, value_name = "NAME=VALUE")]
    pub param: Vec<String>,
    /// A `splinter.bindings/v1` file (YAML or JSON) with `inputs`, `models`
    /// and `params`, relative to the task repository; the flags win over it
    /// (default: the `bindings` file the project's `splinter.yaml` names).
    #[arg(long, value_name = "FILE")]
    pub bindings: Option<PathBuf>,
}

impl super::Command {
    /// The bindings a command gives its recipe, for the commands that bind
    /// one: where a project's default bindings file fills in `--bindings`.
    pub fn binding_args_mut(&mut self) -> Option<&mut BindingArgs> {
        match self {
            super::Command::Run(args) => Some(&mut args.bindings),
            super::Command::Fork(args) => Some(&mut args.bindings),
            super::Command::Validate(args) => Some(&mut args.bindings),
            super::Command::Plan(args) => Some(&mut args.recipe.bindings),
            super::Command::Study(
                StudyCommand::Plan { bindings, .. } | StudyCommand::Run { bindings, .. },
            ) => Some(bindings),
            _ => None,
        }
    }
}

/// `validate` and `plan`.
#[derive(Debug, Args)]
pub struct RecipeArgs {
    /// The recipe, relative to the task repository (the working
    /// directory), or a standard workflow, `std:NAME@N`
    /// (`splinter workflows` lists them).
    #[arg(value_name = "RECIPE")]
    pub recipe: PathBuf,
    /// What the recipe leaves to its runner.
    #[command(flatten)]
    pub bindings: BindingArgs,
}

/// `loop ...`.
#[derive(Debug, clap::Subcommand)]
pub enum LoopCommand {
    /// Print the recipe the lineage is after this many more generations,
    /// as each generation's run is given it; runs nothing.
    Plan {
        /// The lineage, relative to the task repository.
        #[arg(value_name = "LINEAGE")]
        lineage: PathBuf,
        /// How many generations past the recipe's own.
        #[arg(long, value_name = "N", default_value_t = 1)]
        generations: u32,
    },
    /// Run generation after generation into DIR/gN, each a fork of the one
    /// before (the first of --from), until the lineage's stop rule says;
    /// run again, it resumes, every finished stage reused.
    Run {
        /// The lineage, relative to the task repository.
        #[arg(value_name = "LINEAGE")]
        lineage: PathBuf,
        /// The finished run of the lineage's recipe the first generation
        /// forks.
        #[arg(long, value_name = "RUN")]
        from: PathBuf,
        /// The lineage's directory: each generation's run is a directory in it.
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
    },
}

/// `study ...`.
#[derive(Debug, clap::Subcommand)]
pub enum StudyCommand {
    /// List a study's cells with the parameters each sets, and check each
    /// cell's recipe and everything it names; runs nothing.
    Plan {
        /// The study, relative to the task repository.
        #[arg(value_name = "STUDY")]
        study: PathBuf,
        /// With --expanded: the cell whose compiled stages are shown.
        #[arg(long, value_name = "CELL", requires = "expanded")]
        cell: Option<String>,
        /// Show the cell named by --cell stage by stage, as
        /// `plan --expanded` shows a recipe.
        #[arg(long, requires = "cell")]
        expanded: bool,
        /// What every cell's recipe leaves to its runner; a parameter a
        /// cell sets is the study's and is refused here.
        #[command(flatten)]
        bindings: BindingArgs,
    },
    /// Run every cell of a study (or those named) into DIR/CELL, in the
    /// study's order, each a fork of the cells already run so that what
    /// they share is computed once.
    Run {
        /// The study, relative to the task repository.
        #[arg(value_name = "STUDY")]
        study: PathBuf,
        /// The study's directory: each cell's run is a directory in it.
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// Only this cell (repeat for more); the others are not run.
        #[arg(long, value_name = "CELL")]
        cell: Vec<String>,
        /// What every cell's recipe leaves to its runner; a parameter a
        /// cell sets is the study's and is refused here.
        #[command(flatten)]
        bindings: BindingArgs,
    },
}

/// `operator-sdk`.
#[derive(Debug, Args)]
pub struct OperatorSdkArgs {
    /// The directory to write `splinter_operator.py` into; printed when not given.
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
}

/// `workflows`.
#[derive(Debug, Args)]
pub struct WorkflowsArgs {
    /// A standard workflow (`NAME@VERSION`) to print in full.
    #[arg(value_name = "NAME")]
    pub name: Option<String>,
}

/// `plan`.
#[derive(Debug, Args)]
pub struct PlanArgs {
    /// The recipe.
    #[command(flatten)]
    pub recipe: RecipeArgs,
    /// Show every compiled stage in full: its resolved parameters, the
    /// sources bound to each input and its fan-out, after every subrecipe is
    /// expanded. What the run computes, stage by stage.
    #[arg(long)]
    pub expanded: bool,
}

/// `init`.
#[derive(Debug, Args)]
pub struct InitArgs {
    /// The template (`splinter templates` lists them); without one, an
    /// empty project: its `splinter.yaml`, the task collection and the
    /// environment a first task needs, and the `capabilities/` and `tasks/`
    /// directories.
    #[arg(long, value_name = "NAME")]
    pub template: Option<String>,
    /// The directory to write it into; created when missing.
    #[arg(value_name = "DIR", default_value = ".")]
    pub dir: PathBuf,
}

/// `run`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// The recipe, relative to the task repository (the working
    /// directory), or a standard workflow, `std:NAME@N`, which runs on its
    /// own with the working directory as its repository.
    #[arg(value_name = "RECIPE")]
    pub recipe: PathBuf,
    /// What the recipe leaves to its runner.
    #[command(flatten)]
    pub bindings: BindingArgs,
    /// The run directory; an existing run of the same recipe is continued
    /// (`resume` needs no bindings: the run keeps the recipe as bound).
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Check the run here, then carry it out as a detached job
    /// (`splinter resume RUN` with this command's global flags) and return
    /// once it is launched; `splinter project status` follows it, and
    /// `splinter project recover` restarts it if it dies.
    #[arg(long)]
    pub detach: bool,
    /// Its status endpoint.
    #[command(flatten)]
    pub status: StatusEndpointArgs,
}

/// A run's read-only status endpoint, served by its controller.
#[derive(Debug, Args)]
pub struct StatusEndpointArgs {
    /// Serve the run's state over HTTP, read-only and behind a bearer token
    /// written to `state/endpoint.token` in the run, at ADDR (default: a
    /// free port on loopback); recorded in the run, so every later
    /// controller of it serves it too. Beyond loopback it serves TLS under
    /// an authority made for it, published to `state/endpoint.ca.pem`.
    #[arg(long, value_name = "ADDR", num_args = 0..=1,
        default_missing_value = "127.0.0.1:0")]
    pub serve_status: Option<std::net::SocketAddr>,
    /// Serve `--serve-status` beyond loopback in plaintext instead of TLS:
    /// its token and answers then cross the network in the clear.
    #[arg(long, requires = "serve_status")]
    pub allow_plaintext_status: bool,
}

impl StatusEndpointArgs {
    /// The address asked for, when one was.
    #[must_use]
    pub fn bind(&self) -> Option<splinter_sdk::endpoint::Bind> {
        self.serve_status
            .map(|address| splinter_sdk::endpoint::Bind {
                address,
                allow_plaintext: self.allow_plaintext_status,
            })
    }
}

/// `resume`.
#[derive(Debug, Args)]
pub struct ResumeArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// Check the run here, then continue it as a detached job and return
    /// once it is launched; a controller job of the run that is running
    /// already is left to run.
    #[arg(long)]
    pub detach: bool,
    /// Its status endpoint.
    #[command(flatten)]
    pub status: StatusEndpointArgs,
    /// Stop serving the run's status endpoint: forget that it was asked.
    #[arg(long, conflicts_with = "serve_status")]
    pub no_serve_status: bool,
}

/// `cancel`, `report`, `index`.
#[derive(Debug, Args)]
pub struct RunDirArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
}

/// `inspect`.
#[derive(Debug, Args)]
pub struct InspectArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// Only the stages whose key starts with this (`rollouts`, `datasets/sft`).
    #[arg(long, value_name = "STAGE")]
    pub stage: Option<String>,
    /// Open the stage's trials in a viewer instead (`harbor`).
    #[arg(long, value_name = "VIEWER", requires = "stage")]
    pub viewer: Option<String>,
}

/// `view`.
#[derive(Debug, Args)]
pub struct ViewArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The file decisions are appended to, one JSON line each (a repository's review file); without it
    /// the view only reads.
    #[arg(long, value_name = "FILE")]
    pub reviews: Option<PathBuf>,
    /// The loopback port to serve on; any free one when 0.
    #[arg(long, value_name = "PORT", default_value_t = 0)]
    pub port: u16,
}

/// `tui`.
#[derive(Debug, Default, Args)]
pub struct TuiArgs {
    /// Open this run directory alone instead of the project's runs.
    #[arg(long, value_name = "DIR", conflicts_with = "demo")]
    pub run: Option<PathBuf>,
    /// Leave the mouse to the terminal (its own selection and scrolling).
    #[arg(long)]
    pub no_mouse: bool,
    /// Refuse every action that changes the project.
    #[arg(long)]
    pub read_only: bool,
    /// Open a demo project instead: real runs of a real recipe made on a
    /// scripted worker and trainer in a temporary directory, removed on exit.
    #[arg(long)]
    pub demo: bool,
    /// The seed of the evaluations' bootstrap intervals; one is drawn and
    /// printed when none is given.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
}

/// `fork`.
#[derive(Debug, Args)]
pub struct ForkArgs {
    /// The runs whose products are reused: a stage is taken from the first
    /// run that committed its identity, in the order given.
    #[arg(value_name = "RUN", required = true, num_args = 1..)]
    pub runs: Vec<PathBuf>,
    /// The changed recipe, relative to the task repository, or a standard
    /// workflow, `std:NAME@N`.
    #[arg(long, value_name = "RECIPE", required_unless_present = "replicate")]
    pub recipe: Option<PathBuf>,
    /// What the recipe leaves to its runner.
    #[command(flatten)]
    pub bindings: BindingArgs,
    /// The new run directory.
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// Run the one source run's own recipe again with every seed it states
    /// drawn anew (its seed parameters and its stages' seeds): the stages a
    /// seed reaches are new work, the rest is reused.
    #[arg(long, conflicts_with = "recipe")]
    pub replicate: bool,
    /// Check the new run here, then carry it out as a detached job and
    /// return once it is launched.
    #[arg(long)]
    pub detach: bool,
}

/// `observe`.
#[derive(Debug, Args)]
pub struct ObserveArgs {
    /// The run directories, each observed on its own.
    #[arg(value_name = "RUN", required = true, num_args = 1..)]
    pub runs: Vec<PathBuf>,
    /// The seed of the evaluations' bootstrap intervals; a fresh one is drawn
    /// and printed when none is given.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// A card utilisation log written by `nvidia-smi dmon -o DT`, joined to
    /// each stage by time (a run records no card use).
    #[arg(long, value_name = "FILE")]
    pub utilisation: Option<PathBuf>,
    /// How many minutes east of UTC the utilisation log's local times are.
    #[arg(
        long,
        value_name = "MINUTES",
        default_value_t = 0,
        allow_hyphen_values = true
    )]
    pub utilisation_utc_offset: i64,
}

/// `probe`.
#[derive(Debug, Args)]
pub struct ProbeArgs {
    /// The control run: its recipe declares the knob, and the probe forks it.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The knob and the value to set it to, `NAME=VALUE` (the value read as
    /// YAML); every other parameter stays as the run has it.
    #[arg(long, value_name = "NAME=VALUE")]
    pub knob: String,
    /// The probe's run directory.
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
    /// The seed of the capability intervals; a fresh one is drawn and printed
    /// when none is given.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
}

/// `export`.
#[derive(Debug, Args)]
pub struct ExportArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The bundle to write (`.tar.zst`).
    #[arg(long, value_name = "FILE")]
    pub out: PathBuf,
}

/// `play`.
#[derive(Debug, Args)]
pub struct PlayArgs {
    /// The run directory.
    #[arg(value_name = "RUN")]
    pub run: PathBuf,
    /// The interactive attempt stage (`interactive: true` in the recipe), by
    /// its id.
    #[arg(long, value_name = "STAGE")]
    pub stage: String,
    /// The task to play, by its id in the collection.
    #[arg(long, value_name = "TASK")]
    pub task: String,
    /// Continue the conversation of this earlier session of the stage (its
    /// number); the earlier session is left as it is.
    #[arg(long = "continue", value_name = "SESSION")]
    pub continue_from: Option<u64>,
    /// Only play: do not run the recipe again afterwards (the next `resume`
    /// takes the session in).
    #[arg(long)]
    pub no_run: bool,
}

/// `generate`.
#[derive(Debug, Args)]
pub struct GenerateArgs {
    /// The collection file, relative to the task repository.
    #[arg(value_name = "COLLECTION")]
    pub collection: PathBuf,
}
