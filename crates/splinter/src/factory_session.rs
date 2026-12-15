// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories that take a model from
// agent rollouts to an evaluated, released candidate, for its clients. If
// your team needs expertise in model fine-tuning pipelines, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The learning factory's commands: argument handling and output only; the
//! work is `splinter_sdk::factory`'s.

mod lineage;
mod plan;
mod study;

use std::path::{Path, PathBuf};
use std::process::Command as Process;

use serde::Serialize;
use splinter_sdk::factory::bindings::Bindings;
use splinter_sdk::factory::resolution::Resolved;
use splinter_sdk::factory::run::{self, Factory, RunError, RunManifest, Services, REPORT_FILE};
use splinter_sdk::factory::templates;
use splinter_sdk::factory::{
    carry_out, carry_out_served, host_variable, resolve_recipe, resolve_run, trainer, worker,
    HostModels,
};
use splinter_sdk::{Config, Error, Splinter};

use crate::cli::{
    BindingArgs, Command, EvalArgs, ExportArgs, ForkArgs, InitArgs, InspectArgs, ObserveArgs,
    PlanArgs, PlayArgs, ProbeArgs, ResumeArgs, RunArgs, RunStatusArgs, VerifyArgs,
};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// Run `command` when it is the factory's (a factory verb, or `status`,
/// `verify` or `eval` given a run directory); hand it back otherwise.
pub fn route(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    controller: Option<&splinter_sdk::project::ControllerCommand>,
    command: Command,
) -> Result<Result<Exit, Error>, Box<Command>> {
    Ok(match command {
        Command::Status(RunStatusArgs { run: Some(run) }) => status(config, format, &run),
        Command::Init(args) => init(format, &args),
        Command::Templates => {
            emit(format, &Templates(templates::TEMPLATES));
            Ok(Exit::Ok)
        }
        Command::Loop(command) => lineage::run(config, format, command),
        Command::Study(command) => study::study(config, format, command),
        Command::OperatorSdk(args) => plan::operator_sdk(args.out.as_deref()),
        Command::Workflows(args) => plan::workflows(format, args.name.as_deref()),
        Command::Validate(args) => plan::plan(config, format, &args, false),
        Command::Plan(PlanArgs { recipe, expanded }) if expanded => {
            plan::plan_expanded(config, format, &recipe)
        }
        Command::Plan(args) => plan::plan(config, format, &args.recipe, true),
        Command::Generate(args) => generate(config, &args.collection),
        Command::Run(args) => run_recipe(config, format, &args),
        Command::Resume(args) => resume(config, format, &args),
        Command::Cancel(args) => cancel(&args.run),
        Command::Inspect(args) => inspect(config, &args),
        Command::View(args) => crate::view_session::view(config, &args),
        Command::Fork(args) => fork(config, format, &args),
        Command::Observe(args) => observe(format, &args),
        Command::Probe(args) => probe(config, format, &args),
        Command::Derive(command) => crate::derive_session::derive(config, format, command),
        Command::Trajectories(command) => crate::trajectories_session::trajectories(
            crate::counterfactual_session::Session {
                splinter,
                config,
                format,
                controller,
            },
            command,
        ),
        Command::Curation(command) => {
            crate::curation_session::curation(splinter, config, format, controller, command)
        }
        Command::Query(command) => crate::query_session::query(splinter, config, format, command),
        Command::Report(args) => report(&args.run),
        Command::Export(args) => export(&args),
        Command::Play(args) => play(config, format, &args),
        Command::Verify(VerifyArgs { run }) => verify(format, &run),
        Command::Eval(EvalArgs {
            run: Some(run),
            plan: Some(plan),
            out: Some(out),
            ..
        }) => eval(config, format, &run, &plan, &out),
        Command::Eval(EvalArgs { run: Some(_), .. }) => Err(refused(
            "a factory run is evaluated under another plan: give --plan PLAN --out DIR",
        )),
        other => return Err(Box::new(other)),
    })
}

/// What `templates` shows.
struct Templates(&'static [templates::Template]);

impl Serialize for Templates {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for t in self.0 {
            seq.serialize_element(&serde_json::json!({ "name": t.name, "summary": t.summary }))?;
        }
        seq.end()
    }
}

impl Report for Templates {
    fn human(&self) -> String {
        self.0
            .iter()
            .map(|t| format!("{:<20} {}\n", t.name, t.summary))
            .collect()
    }
}

/// What `init` wrote.
#[derive(Serialize)]
struct Initialised {
    /// The template written; `None` for an empty project.
    template: Option<String>,
    dir: PathBuf,
    files: Vec<PathBuf>,
}

impl Report for Initialised {
    fn human(&self) -> String {
        let Some(template) = &self.template else {
            return format!(
                "{}: an empty project ({} files). From there:\n  \
                 splinter tasks new train/001-first --instruction TEXT ...   add a task\n  \
                 splinter tasks validate                                    check it\n  \
                 splinter tasks run TASK --agent sven --model ROLE=REF      run it\n  \
                 splinter                                                   open the workbench\n",
                self.dir.display(),
                self.files.len()
            );
        };
        let recipes: Vec<String> = self
            .files
            .iter()
            .filter_map(|f| f.strip_prefix(&self.dir).ok())
            .filter(|f| f.starts_with("recipes"))
            .map(|f| format!("  splinter validate {}\n", f.display()))
            .collect();
        format!(
            "{}: wrote {} files of the {template} template; its models are reached through the \
             connections of connections.yaml there or the machine's `splinter config`. \
             From there:\n{}",
            self.dir.display(),
            self.files.len(),
            recipes.concat()
        )
    }
}

fn init(format: Format, args: &InitArgs) -> Result<Exit, Error> {
    let files = match &args.template {
        Some(name) => templates::init(name, &args.dir),
        None => splinter_sdk::project::init(&args.dir),
    }
    .map_err(refused)?;
    emit(
        format,
        &Initialised {
            template: args.template.clone(),
            dir: args.dir.clone(),
            files,
        },
    );
    Ok(Exit::Ok)
}

/// The controller's name on its lease: this host and process
/// ([`run::controller_owner`]).
fn owner(config: &Config) -> String {
    run::controller_owner(&config.jobs.owner)
}

/// What a run printed when it ended.
#[derive(Serialize)]
struct Ran<'a> {
    run: &'a Path,
    manifest: &'a RunManifest,
}

impl Report for Ran<'_> {
    fn human(&self) -> String {
        let mut out = format!("run {} of {}\n", self.run.display(), self.manifest.recipe);
        for stage in &self.manifest.stages {
            let how = if stage.computed { "computed" } else { "reused" };
            out.push_str(&format!("  {:<28} {how}\n", stage.key));
        }
        for halted in &self.manifest.halted {
            out.push_str(&format!("stopped: {}\n", halted.reason));
        }
        out.push_str(&format!(
            "report: {}\n",
            self.run.join(REPORT_FILE).display()
        ));
        out
    }
}

/// Run `resolved` into `dir`.
pub(crate) fn execute(
    config: &Config,
    format: Format,
    resolved: &Resolved,
    dir: &Path,
) -> Result<Exit, Error> {
    execute_served(config, format, resolved, dir, None)
}

/// [`execute`], serving the run's status endpoint at `endpoint` when given,
/// else as the run records it.
fn execute_served(
    config: &Config,
    format: Format,
    resolved: &Resolved,
    dir: &Path,
    endpoint: Option<splinter_sdk::endpoint::Bind>,
) -> Result<Exit, Error> {
    let announce = |at: &splinter_sdk::endpoint::Serving| {
        let trust = if at.tls {
            format!(
                ", its authority {}",
                dir.join(splinter_sdk::endpoint::AUTHORITY_FILE).display()
            )
        } else {
            String::new()
        };
        eprintln!(
            "splinter: serving the run's status at {}://{}/v1 (its token is {}{trust})",
            if at.tls { "https" } else { "http" },
            at.reach(),
            dir.join(splinter_sdk::endpoint::TOKEN_FILE).display()
        );
    };
    match carry_out_served(config, resolved, dir, endpoint, announce)? {
        Ok(manifest) => {
            emit(
                format,
                &Ran {
                    run: dir,
                    manifest: &manifest,
                },
            );
            Ok(Exit::Ok)
        }
        Err(RunError::Cancelled) => {
            eprintln!(
                "splinter: the run was cancelled; `splinter resume {}` continues it",
                dir.display()
            );
            Ok(Exit::Failed)
        }
        Err(e) => {
            eprintln!(
                "splinter: {e}\nwhat is committed stays; `splinter resume {}` continues",
                dir.display()
            );
            Ok(Exit::Failed)
        }
    }
}

/// The bindings a command line gives its recipe.
pub(crate) fn bound(config: &Config, args: &BindingArgs) -> Result<Bindings, Error> {
    splinter_sdk::factory::bindings_of(
        config,
        args.bindings.as_deref(),
        &args.input,
        &args.model,
        &args.param,
    )
    .map_err(refused)
}

/// `recipe` resolved for a run that is about to start: the seeds it drew are
/// the run's, and are said so that passing them back reproduces it.
pub(crate) fn resolve_seeded(
    config: &Config,
    recipe: &Path,
    bindings: &Bindings,
) -> Result<Resolved, Error> {
    let resolution = resolve_recipe(config, recipe, bindings).map_err(refused)?;
    for (name, seed) in &resolution.drawn_seeds {
        eprintln!(
            "no --param {name} given, using seed {seed} (pass --param {name}={seed} to reproduce)"
        );
    }
    Ok(resolution.resolved)
}

/// `run`.
pub fn run_recipe(config: &Config, format: Format, args: &RunArgs) -> Result<Exit, Error> {
    let bindings = bound(config, &args.bindings)?;
    let resolved = resolve_seeded(config, &args.recipe, &bindings)?;
    execute_served(config, format, &resolved, &args.out, args.status.bind())
}

/// `resume`.
pub fn resume(config: &Config, format: Format, args: &ResumeArgs) -> Result<Exit, Error> {
    let resolved = resolve_run(config, &args.run).map_err(refused)?;
    if args.no_serve_status {
        splinter_sdk::endpoint::forget(&args.run)?;
    }
    execute_served(config, format, &resolved, &args.run, args.status.bind())
}

/// `cancel`.
pub fn cancel(dir: &Path) -> Result<Exit, Error> {
    run::request_cancel(dir).map_err(refused)?;
    eprintln!(
        "asked the controller of {} to stop and kill the attempts it runs",
        dir.display()
    );
    Ok(Exit::Ok)
}

/// What `fork` runs: the changed recipe bound by the command line, or
/// with `--replicate` the one source's own recipe with every seed drawn
/// again (each said, so passing it back reproduces the run).
pub(crate) fn forked_recipe(config: &Config, args: &ForkArgs) -> Result<Resolved, Error> {
    match (&args.recipe, args.replicate, args.runs.as_slice()) {
        (_, true, [source]) => {
            let (resolved, drawn) = splinter_sdk::project::replicated(config, source)?;
            for (name, seed) in drawn {
                eprintln!("replicate: drew {name} = {seed}");
            }
            Ok(resolved)
        }
        (_, true, _) => Err(refused("--replicate takes exactly one run")),
        (Some(recipe), false, _) => {
            let bindings = bound(config, &args.bindings)?;
            resolve_seeded(config, recipe, &bindings)
        }
        (None, false, _) => Err(refused("give the changed recipe with --recipe RECIPE")),
    }
}

/// `fork`.
pub fn fork(config: &Config, format: Format, args: &ForkArgs) -> Result<Exit, Error> {
    let resolved = forked_recipe(config, args)?;
    let sources: Vec<&Path> = args.runs.iter().map(PathBuf::as_path).collect();
    let forked = run::fork_from(&sources, &args.out).map_err(refused)?;
    report_fork(&forked, &sources);
    execute(config, format, &resolved, &args.out)
}

/// Says what a fork brought over from each source; copying is said, as it
/// is the slow path, and so is a stage two sources computed apart, as what
/// is downstream of it in the later one is not reused.
pub(crate) fn report_fork(forked: &run::Forked, sources: &[&Path]) {
    for (source, products) in sources.iter().zip(&forked.per_source) {
        eprintln!("reusing {products} products of {}", source.display());
    }
    eprintln!("{} blobs linked", forked.blobs_linked);
    if forked.blobs_copied > 0 {
        eprintln!(
            "warning: {} blobs could not be linked and were copied (is the output on another file system than its sources?)",
            forked.blobs_copied,
        );
    }
    for (stage, source) in &forked.conflicts {
        eprintln!(
            "warning: {} holds another product of stage {stage} than the one reused; the stages it computed downstream of {stage} are not reused (fork the sources from a common run so they share it)",
            source.display()
        );
    }
}

/// `eval RUN --plan PLAN --out DIR`: the run's recipe with its evaluation
/// plan replaced, forked from the run.
pub fn eval(
    config: &Config,
    format: Format,
    dir: &Path,
    plan: &Path,
    out: &Path,
) -> Result<Exit, Error> {
    let resolved =
        splinter_sdk::factory::resolve_run_under_plan(config, dir, plan).map_err(refused)?;
    let forked = run::fork(dir, out).map_err(refused)?;
    report_fork(&forked, &[dir]);
    execute(config, format, &resolved, out)
}

/// A run's stages as the run state records them; its JSON is the stages
/// alone, its text also says where they were read from.
struct StatusReport(run::RunReading);

impl Serialize for StatusReport {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.stages.serialize(serializer)
    }
}

impl Report for StatusReport {
    fn human(&self) -> String {
        let mut out = String::new();
        for stage in &self.0.stages {
            out.push_str(&format!("{:<30} {}", stage.key, stage.state));
            if !stage.slots.is_empty() {
                let slots: Vec<String> = stage
                    .slots
                    .iter()
                    .map(|(state, n)| format!("{n} {state}"))
                    .collect();
                out.push_str(&format!("  slots: {}", slots.join(", ")));
            }
            if let Some(error) = &stage.error {
                out.push_str(&format!("\n    {error}"));
            }
            out.push('\n');
        }
        if self.0.source == run::ReadFrom::Files {
            out.push_str("(read from the run's files: its controller runs on another host)\n");
        }
        out
    }
}

/// `status RUN`.
pub fn status(config: &Config, format: Format, dir: &Path) -> Result<Exit, Error> {
    let reading = run::read_run(
        dir,
        &config.jobs.owner,
        splinter_sdk::vocabulary::clock::unix_now(),
    )
    .map_err(refused)?;
    emit(format, &StatusReport(reading));
    Ok(Exit::Ok)
}

/// What `verify` found.
#[derive(Serialize)]
struct Verified {
    problems: Vec<String>,
}

impl Report for Verified {
    fn human(&self) -> String {
        if self.problems.is_empty() {
            "every product matches its blobs and its view\n".into()
        } else {
            self.problems.iter().map(|p| format!("{p}\n")).collect()
        }
    }
}

/// `verify RUN`.
pub fn verify(format: Format, dir: &Path) -> Result<Exit, Error> {
    let problems = run::verify(dir).map_err(refused)?;
    let failed = !problems.is_empty();
    emit(format, &Verified { problems });
    Ok(if failed { Exit::Failed } else { Exit::Ok })
}

/// `observe RUN [RUN ...]`.
pub fn observe(format: Format, args: &ObserveArgs) -> Result<Exit, Error> {
    use splinter_sdk::factory::observe::{self, system::Utilisation, Options};
    let utilisation = match &args.utilisation {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| refused(format!("{}: {e}", path.display())))?;
            Some(
                Utilisation::parse(&text, args.utilisation_utc_offset)
                    .map_err(|e| refused(format!("{}: {e}", path.display())))?,
            )
        }
        None => None,
    };
    let options = Options {
        seed: splinter_sdk::seed::resolve("seed", args.seed),
        utilisation,
    };
    let runs = args
        .runs
        .iter()
        .map(|run| observe::observe(run, &options).map_err(refused))
        .collect::<Result<Vec<_>, _>>()?;
    emit(format, &crate::observe_output::Observed(runs));
    Ok(Exit::Ok)
}

/// `probe RUN --knob NAME=VALUE --out DIR`: the run's recipe with one knob
/// set, forked from the run and carried out, both observed and compared.
/// Exits 1 when the knob did not move its variable (a defect of the knob).
pub fn probe(config: &Config, format: Format, args: &ProbeArgs) -> Result<Exit, Error> {
    use splinter_sdk::factory::observe::{probe, Options};
    let (knob, value) = splinter_sdk::factory::knobs::assignment(&args.knob).map_err(refused)?;
    let options = Options {
        seed: splinter_sdk::seed::resolve("seed", args.seed),
        utilisation: None,
    };
    let report = probe::probe(
        &args.run,
        &args.out,
        &knob,
        &value,
        &options,
        |repository, text, bound| {
            splinter_sdk::factory::resolve_text(config, repository, text, bound)
                .map_err(|e| e.to_string())
        },
        |resolved, out| match carry_out(config, resolved, out) {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(e)) => Err(format!(
                "the probe run stopped: {e}; `splinter resume {}` continues it",
                out.display()
            )),
            Err(e) => Err(e.to_string()),
        },
    )
    .map_err(refused)?;
    let defect = report.defect;
    emit(format, &crate::observe_output::Probed(report));
    Ok(if defect { Exit::Failed } else { Exit::Ok })
}

/// `report RUN`.
pub fn report(dir: &Path) -> Result<Exit, Error> {
    run::require_run(dir).map_err(refused)?;
    let path = dir.join(REPORT_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        refused(format!(
            "{}: {e} (a run writes its report when it finishes)",
            path.display()
        ))
    })?;
    print!("{text}");
    Ok(Exit::Ok)
}

/// `inspect`.
pub fn inspect(config: &Config, args: &InspectArgs) -> Result<Exit, Error> {
    let all = run::status(&args.run, &config.jobs.owner).map_err(refused)?;
    let keys: Vec<String> = all.iter().map(|s| s.key.clone()).collect();
    let stages: Vec<run::StageStatus> = all
        .into_iter()
        .filter(|s| {
            args.stage
                .as_ref()
                .is_none_or(|prefix| s.key.starts_with(prefix.as_str()))
        })
        .collect();
    if let (Some(prefix), true) = (&args.stage, stages.is_empty()) {
        return Err(refused(format!(
            "no stage of {} begins with {prefix:?}; its stages: {}",
            args.run.display(),
            keys.join(", ")
        )));
    }
    if let Some(viewer) = &args.viewer {
        if viewer != "harbor" {
            return Err(refused(format!("viewer {viewer} is not one of: harbor")));
        }
        return harbor_view(config, &args.run, &stages);
    }
    for stage in &stages {
        println!("== {} ({})", stage.key, stage.state);
        let report = args.run.join(&stage.key).join("report.md");
        if let Ok(text) = std::fs::read_to_string(&report) {
            println!("{text}");
        }
    }
    Ok(Exit::Ok)
}

/// Open the native trials of the completed `stages` in Harbor's viewer.
fn harbor_view(config: &Config, dir: &Path, stages: &[run::StageStatus]) -> Result<Exit, Error> {
    let mut jobs: Vec<PathBuf> = Vec::new();
    for stage in stages.iter().filter(|s| s.state == "completed") {
        let batches = dir.join(&stage.key).join("batches");
        for entry in std::fs::read_dir(&batches).into_iter().flatten().flatten() {
            let harbor = entry.path().join("harbor");
            if harbor.is_dir() {
                jobs.push(harbor);
            }
        }
    }
    let Some(first) = jobs.first() else {
        return Err(refused("no completed stage of those holds Harbor trials"));
    };
    // Harbor's viewer is installed beside the worker.
    let program = config
        .factory
        .harbor_worker
        .as_ref()
        .and_then(|w| w.parent().map(|d| d.join("harbor")))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("harbor"));
    if jobs.len() > 1 {
        eprintln!(
            "{} batches; opening {} (the others: {:?})",
            jobs.len(),
            first.display(),
            &jobs[1..]
        );
    }
    let status = Process::new(&program)
        .arg("view")
        .arg(first)
        .arg("--jobs")
        .status()
        .map_err(refused)?;
    Ok(if status.success() {
        Exit::Ok
    } else {
        Exit::Failed
    })
}

/// `export`: the run's products, views, state and record as one
/// `tar.zst`; the unfinished work and staging areas, and the status
/// endpoint's token, authority and record, are left out.
pub fn export(args: &ExportArgs) -> Result<Exit, Error> {
    splinter_sdk::factory::export(&args.run, &args.out)?;
    eprintln!(
        "wrote {}; `splinter verify` checks it once unpacked",
        args.out.display()
    );
    Ok(Exit::Ok)
}

/// `play`: one session of the run's interactive pass on this terminal, then
/// the run continued so the session reaches what depends on the pass.
pub fn play(config: &Config, format: Format, args: &PlayArgs) -> Result<Exit, Error> {
    let resolved = resolve_run(config, &args.run).map_err(refused)?;
    // A played session runs on the execution worker.
    let backend = worker(config).map_err(refused)?;
    let brain = trainer(config);
    let host_models = HostModels::of(config);
    let withdrawals = splinter_sdk::factory::withdrawals_of(config).map_err(refused)?;
    let services = Services {
        withdrawals: Some(&withdrawals),
        backend: &backend,
        trainer: brain.as_ref().map(|b| b as _),
        models: Some(&host_models),
        variables: Some(&host_variable),
        online: None,
        build: &config.build,
    };
    let trial = {
        let mut factory =
            Factory::open(&resolved, &args.run, services, &owner(config)).map_err(refused)?;
        factory
            .play(&args.stage, &args.task, args.continue_from)
            .map_err(refused)?
    };
    eprintln!(
        "session {} of {}: {:?}, {}",
        trial.slot.slot,
        args.stage,
        trial.grade.status,
        if trial.verified_success() {
            "a verified success"
        } else {
            "not a success"
        }
    );
    if args.no_run {
        return Ok(Exit::Ok);
    }
    execute(config, format, &resolved, &args.run)
}

/// `generate`.
pub fn generate(config: &Config, collection: &Path) -> Result<Exit, Error> {
    splinter_sdk::factory::collection::generate(&config.working_dir, &collection.to_string_lossy())
        .map_err(refused)?;
    Ok(Exit::Ok)
}

/// What `index` filed.
#[derive(Serialize)]
pub struct Indexed(pub Vec<splinter_sdk::factory_index::IndexedPass>);

impl Report for Indexed {
    fn human(&self) -> String {
        self.0
            .iter()
            .map(|p| {
                let set = p
                    .experience_set
                    .as_ref()
                    .map_or_else(|| "no set".to_owned(), ToString::to_string);
                format!(
                    "{:<28} {set} {:?}, {} skipped\n",
                    p.pass,
                    p.verdicts,
                    p.skipped.len()
                )
            })
            .collect()
    }
}
