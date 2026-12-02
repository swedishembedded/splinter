// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in teaching models what your documents say and
// proving that they learned it, you can procure our services by sending an
// email to info@swedishembedded.com.

//! `document-learning`: the one document-learning workflow, run through the
//! SDK on a corpus whose every fact is known.
//!
//! - `smoke` runs it against scripted services, with no model, no device and
//!   no network: the corpus is prepared, tasks are proposed and answered, and
//!   every dataset and export is made, without training. It proves the path
//!   works and claims nothing about learning.
//! - `learn` runs it against real services: the machine's connections reach
//!   the three models and a brain server with training takes the student. It
//!   trains a candidate, measures it against the student on held-out tasks of
//!   the trained documents, on documents it never saw and on retention
//!   tasks, and prints what the run's own evaluations say.
//!
//! - `corpus` writes N invented documents (to `OUT/corpus/`) and their facts (to `OUT/facts.json`) from a seed, for
//!   a run that needs more than the twelve the sample carries.
//!
//! Exit status: 0 the run completed; 1 it failed; 2 a usage error; 3 a
//! prerequisite is missing, in which case nothing was run and nothing is
//! claimed.

mod corpus;
mod report;
mod scripted;
mod workflow;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use clap::{Parser, Subcommand};
use splinter_sdk::interrupt::{self, Interrupted, Interrupts};
use splinter_sdk::model::served_train::ArtifactStore;
use splinter_sdk::model::BrainEndpoints;
use splinter_sdk::vocabulary::build::BuildInfo;
use splinter_sdk::Config;

use crate::workflow::{Binding, Outcome};

/// The share of the tasks, in percent, that is held out as the exam. A
/// corpus of a dozen documents proposes a few dozen tasks, and the exam's
/// paired sign test decides only when the candidate answers at least six of
/// its tasks better than the student at the workflow's level, shared between
/// the two comparisons the release is decided by.
const EXAM_PERCENT: u32 = 35;

/// The share of the documents (in percent) that is set aside, never trained
/// on, for the transfer comparison.
const TRANSFER_PERCENT: u32 = 20;

/// The fewest supervised records the sample's candidate is trained on. Twelve
/// documents make about a dozen, far below the workflow's floor for a corpus
/// of a real size, which would end the run at its datasets.
const MIN_RECORDS: u64 = 8;

/// The sample's corpus and its facts, beside its source, so the binary finds
/// them from any working directory.
const CORPUS: &str = corpus::CORPUS_DIR;
const FACTS: &str = corpus::FACTS_FILE;

/// `file` of the sample's own directory.
fn sample_file(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(file)
}

/// The corpus a command names, or the sample's.
fn corpus_of(named: Option<&Path>) -> PathBuf {
    named.map_or_else(|| sample_file(CORPUS), Path::to_path_buf)
}

#[derive(Parser)]
#[command(about = "The document-learning workflow, run through the SDK on a corpus of known facts")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scripted services, no training: every dataset and export is made.
    Smoke(SmokeArgs),
    /// Real services: train a candidate and measure it against the student.
    Learn(Box<LearnArgs>),
    /// Write a corpus of invented documents and its facts, from a seed.
    Corpus(CorpusArgs),
}

#[derive(clap::Args)]
struct CorpusArgs {
    /// How many documents to write.
    #[arg(long, default_value_t = corpus::DEFAULT_DOCUMENTS)]
    documents: usize,
    /// The seed the corpus is drawn from: the same seed writes the same bytes.
    #[arg(long, default_value_t = corpus::DEFAULT_SEED)]
    seed: u64,
    /// The new or empty directory that gets `corpus/` (the documents) and
    /// `facts.json` (the answer key, kept out of the documents).
    #[arg(long)]
    out: PathBuf,
}

#[derive(clap::Args)]
struct SmokeArgs {
    /// The corpus: a directory of documents; the sample's own when not given.
    #[arg(long)]
    corpus: Option<PathBuf>,
    /// The corpus's facts, which the scripted teacher proposes tasks from;
    /// the sample's own when not given.
    #[arg(long)]
    facts: Option<PathBuf>,
    /// The run directory; a scratch one when not given.
    #[arg(long)]
    out: Option<PathBuf>,
    /// The run's seed; drawn and printed when not given.
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(clap::Args)]
struct LearnArgs {
    /// The corpus: a directory of documents; the sample's own when not given.
    #[arg(long)]
    corpus: Option<PathBuf>,
    /// The model that learns, `CONNECTION:NAME`.
    #[arg(long)]
    student: Option<String>,
    /// The model that proposes and answers tasks, `CONNECTION:NAME`.
    #[arg(long)]
    teacher: Option<String>,
    /// The model that grades what code cannot, `CONNECTION:NAME`; not the
    /// teacher or the student.
    #[arg(long)]
    judge: Option<String>,
    /// The run directory; `splinter resume DIR` continues a run that stopped.
    #[arg(long)]
    out: PathBuf,
    /// The run's seed; drawn and printed when not given.
    #[arg(long)]
    seed: Option<u64>,
    /// A workflow parameter, `NAME=VALUE`, after the sample's own
    /// (`exam_percent`, `transfer_percent`).
    #[arg(long = "param")]
    params: Vec<String>,
    /// The brain server that trains the student, and reaches its models.
    #[arg(long = "brain-endpoint")]
    brain_endpoint: Vec<String>,
    /// The file holding the brain server's key.
    #[arg(long)]
    brain_key_file: Option<PathBuf>,
    /// Where the trainer's datasets and adapters are exchanged.
    #[arg(long)]
    brain_artifact_store: Option<PathBuf>,
    /// The directory the brain server loads adapters from.
    #[arg(long)]
    brain_adapter_dir: Option<PathBuf>,
    /// How many requests are asked of the brain server at once, in all.
    #[arg(long)]
    attempt_concurrency: Option<usize>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let outcome = match &cli.command {
        Command::Smoke(args) => smoke(args),
        Command::Learn(args) => learn(args),
        Command::Corpus(args) => return corpus_command(args),
    };
    match outcome {
        Ok(Outcome::Completed(summary)) => {
            match serde_json::to_string_pretty(&summary) {
                Ok(text) => println!("{text}"),
                Err(why) => {
                    eprintln!("document-learning: {why}");
                    return ExitCode::from(1);
                }
            }
            ExitCode::SUCCESS
        }
        Ok(Outcome::Failed(why)) => {
            eprintln!("document-learning: the run failed: {why}");
            ExitCode::from(1)
        }
        Ok(Outcome::Missing(why)) => missing(&why),
        Err(why) => {
            eprintln!("document-learning: {why:#}");
            ExitCode::from(1)
        }
    }
}

/// Writes the corpus the command line asks for.
fn corpus_command(args: &CorpusArgs) -> ExitCode {
    let written = corpus::generate(args.documents, args.seed)
        .and_then(|documents| corpus::write(&documents, &args.out).map(|()| documents.len()));
    match written {
        Ok(count) => {
            println!(
                "wrote {count} documents to {} and their facts to {} (seed {})",
                args.out.join(corpus::CORPUS_DIR).display(),
                args.out.join(corpus::FACTS_FILE).display(),
                args.seed
            );
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("document-learning: {why:#}");
            ExitCode::from(1)
        }
    }
}

/// Nothing was run and nothing is claimed.
fn missing(why: &str) -> ExitCode {
    eprintln!(
        "document-learning: prerequisite missing, nothing was run and nothing is claimed: {why}"
    );
    ExitCode::from(3)
}

/// The workflow against scripted services, without training.
fn smoke(args: &SmokeArgs) -> Result<Outcome> {
    let facts = scripted::read_facts(&args.facts.clone().unwrap_or_else(|| sample_file(FACTS)))?;
    let endpoint = scripted::endpoint(facts);
    let scratch = tempfile::tempdir().context("a scratch directory")?;
    // A machine of its own: its configuration reaches the scripted endpoint
    // and nothing else.
    let home = scratch.path().join("home");
    let config_file = home.join(".config/splinter/config.yaml");
    std::fs::create_dir_all(config_file.parent().context("a config directory")?)?;
    std::fs::write(
        &config_file,
        format!(
            "schema: splinter.config/v1\nconnections:\n  hosted: {{ protocol: openai, url: \"{}\" }}\n",
            endpoint.url()
        ),
    )?;
    let mut config = Config::from_vars(|_| None, &home);
    config.working_dir = scratch.path().to_path_buf();
    config.build = BuildInfo::this_executable().clone();
    let corpus = absolute(&corpus_of(args.corpus.as_deref()))?;
    let out = match &args.out {
        Some(out) => absolute(out)?,
        None => scratch.path().join("run"),
    };
    let mut params = vec!["train=false".to_owned(), "practice=true".to_owned()];
    params.extend(args.seed.map(|seed| format!("seed={seed}")));
    let binding = Binding {
        documents: &corpus,
        models: [
            format!("student=hosted:{}", scripted::STUDENT),
            format!("teacher=hosted:{}", scripted::TEACHER),
            format!("judge=hosted:{}", scripted::JUDGE),
        ],
        params,
    };
    Ok(workflow::run(&config, &binding, &out))
}

/// The workflow against real services, training a candidate.
fn learn(args: &LearnArgs) -> Result<Outcome> {
    let (Some(student), Some(teacher), Some(judge)) = (&args.student, &args.teacher, &args.judge)
    else {
        return Ok(Outcome::Missing(
            "name the three models: --student, --teacher and --judge (each CONNECTION:NAME)".into(),
        ));
    };
    if args.brain_endpoint.is_empty() {
        return Ok(Outcome::Missing(
            "no brain server to train on: give --brain-endpoint URL (and its --brain-key-file)"
                .into(),
        ));
    }
    let mut config = Config::from_env();
    config.brain = Some(brain_of(args)?);
    config.build = BuildInfo::this_executable().clone();
    install_interrupts();
    let corpus = absolute(&corpus_of(args.corpus.as_deref()))?;
    let mut params = vec![
        format!("exam_percent={EXAM_PERCENT}"),
        format!("transfer_percent={TRANSFER_PERCENT}"),
        format!("min_records={MIN_RECORDS}"),
    ];
    params.extend(args.seed.map(|seed| format!("seed={seed}")));
    params.extend(args.params.iter().cloned());
    let binding = Binding {
        documents: &corpus,
        models: [
            format!("student={student}"),
            format!("teacher={teacher}"),
            format!("judge={judge}"),
        ],
        params,
    };
    Ok(workflow::run(&config, &binding, &absolute(&args.out)?))
}

/// The brain server the command line names.
fn brain_of(args: &LearnArgs) -> Result<BrainEndpoints> {
    let key = match &args.brain_key_file {
        Some(file) => std::fs::read_to_string(file)
            .with_context(|| file.display().to_string())?
            .trim()
            .to_owned(),
        None => String::new(),
    };
    let mut brain =
        BrainEndpoints::new(args.brain_endpoint.clone(), key).context("--brain-endpoint")?;
    if let Some(dir) = &args.brain_adapter_dir {
        brain = brain.with_adapter_directory(dir.clone());
    }
    if let Some(width) = args.attempt_concurrency {
        brain = brain.with_attempt_concurrency(width);
    }
    if let Some(dir) = &args.brain_artifact_store {
        brain =
            brain.with_artifact_store(ArtifactStore::open(dir).context("--brain-artifact-store")?);
    }
    Ok(brain)
}

/// Ctrl-C and SIGTERM stop the run and drop what it waits for, as they do
/// the command line's; running `learn` again on the directory continues it.
fn install_interrupts() {
    let installed = interrupt::handle_interrupts(Interrupts::Cancel, |what| {
        eprintln!(
            "{}",
            match what {
                Interrupted::Cancelling =>
                    "interrupted: stopping the run (interrupt again to exit at once)",
                Interrupted::Detaching | Interrupted::Exiting => "interrupted",
            }
        );
    });
    if let Err(why) = installed {
        eprintln!(
            "Ctrl-C will not stop the run cleanly: the signal handlers failed to install: {why}"
        );
    }
}

/// `path` as an absolute path: the workflow binds the corpus by it.
fn absolute(path: &Path) -> Result<PathBuf> {
    std::path::absolute(path).with_context(|| path.display().to_string())
}

#[cfg(test)]
mod corpus_tests;
#[cfg(test)]
mod tests;
