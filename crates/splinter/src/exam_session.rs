// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `exam-set create` and the powered `exam`, as recorded runs.

use serde_json::json;
use splinter_sdk::checkpoints::{select as select_checkpoint, SelectRequest, Selected};
use splinter_sdk::exam_set::{build, ExamBuilt, ExamSet, NewExam};
use splinter_sdk::powered::plan::{sign_planned, simulate, Plan, Planned, SignPlanned};
use splinter_sdk::powered::{audit, memorisation, reports};
use splinter_sdk::powered::{run, ArmChoice, PoweredExam, PoweredRequest, DEFAULT_RESAMPLES};
use splinter_sdk::runs::{record, Recorded};
use splinter_sdk::seed::{resolve, Seed};
use splinter_sdk::sources::SourceTarget;
use splinter_sdk::train::{adopt_checkpoint, load_candidate};
use splinter_sdk::vocabulary::model_ref::ModelRef;
use splinter_sdk::{Context, Error};

use splinter_sdk::measure::pilot::pilot_reasons;

use crate::cli::{ExamArgs, ExamReportCommand, ExamSetArgs, ExamSetCommand, PowerArgs, SelectArgs};
use crate::output::{emit, Format};

/// Captures the sources, reserves the exam's families and freezes the exam.
pub fn create(ctx: &Context, args: &ExamSetArgs) -> Result<Recorded<ExamBuilt>, Error> {
    let targets = args
        .sources
        .iter()
        .map(|s| SourceTarget::from_learn_arg(s))
        .collect::<Result<Vec<_>, _>>()?;
    let generator = args
        .generator
        .clone()
        .unwrap_or_else(ModelRef::policy_default);
    let arguments = json!({
        "sources": args.sources,
        "families": args.families,
        "tasks_per_family": args.tasks_per_family,
        "dev_families": args.dev_families,
        "dev_tasks_per_family": args.dev_tasks_per_family,
        "kinds": args.kinds,
        "seed": args.seed,
        "not_trained_by": args.not_trained_by,
    });
    record(ctx, "exam-set", &arguments, |run| {
        build(
            ctx,
            &NewExam {
                sources: &targets,
                families: args.families,
                seed: run.seed("seed", args.seed)?,
                tasks_per_family: args.tasks_per_family,
                dev_families: args.dev_families,
                dev_tasks_per_family: args.dev_tasks_per_family,
                kinds: &args.kinds,
                generator: &generator,
                goal: args.goal.as_deref(),
                author: args.persona.as_deref(),
                not_trained_by: &args.not_trained_by,
                cancel: run.cancel_token(),
            },
        )
    })
}

/// Puts the candidate to the frozen exam `args` names.
pub fn powered(ctx: &Context, args: &ExamArgs) -> Result<Recorded<PoweredExam>, Error> {
    let named = args.exam_set.clone().unwrap_or_default();
    let exam = ExamSet::load(ctx, &named)?;
    let arguments = json!({
        "candidate": args.candidate,
        "exam_set": exam.id,
        "judge": args.judge,
        "prompt": args.prompt,
        "resamples": args.resamples,
        "pilot_families": args.pilot_families,
        "voice": !args.no_voice,
        "deployed_only": args.deployed_only,
        "interval_seed": args.interval_seed,
    });
    record(ctx, "exam", &arguments, |recorder| {
        let cancel = recorder.cancel_token();
        // Nothing is compared when only the deployed arm is asked, so no
        // interval is resampled.
        let interval_seed = (!args.deployed_only)
            .then(|| recorder.seed("interval-seed", args.interval_seed))
            .transpose()?;
        match run(
            ctx,
            &PoweredRequest {
                exam: &exam,
                candidate: &args.candidate,
                base: None,
                judge: args.judge.as_ref(),
                goal: args.prompt.as_deref(),
                resamples: args.resamples.map_or(DEFAULT_RESAMPLES, |n| n as usize),
                pilot_families: args.pilot_families,
                voice: !args.no_voice,
                arms: if args.deployed_only {
                    ArmChoice::Deployed
                } else {
                    ArmChoice::All
                },
                interval_seed,
                adapter: None,
                cancel: &cancel,
            },
        ) {
            Ok(powered) => Ok(PoweredExam::Ran(Box::new(powered))),
            Err(e) if e.is_refusal() => Ok(PoweredExam::NotRun(e.to_string())),
            Err(e) => Err(e),
        }
    })
}

/// What `select` found, and the candidate made of the evaluation chosen when
/// that was asked.
#[derive(serde::Serialize)]
pub struct Picked {
    /// Every kept evaluation as the dev suite scored it, and the choice.
    #[serde(flatten)]
    pub selected: Selected,
    /// The candidate that carries the chosen evaluation's adapter, with
    /// `--adopt`.
    pub adopted: Option<String>,
}

/// Puts each evaluation the candidate kept to the dev suite and chooses one.
pub fn select(ctx: &Context, args: &SelectArgs) -> Result<Recorded<Picked>, Error> {
    let exam = ExamSet::load(ctx, &args.exam_set)?;
    let arguments = json!({
        "candidate": args.candidate,
        "exam_set": exam.id,
        "judge": args.judge,
        "adopt": args.adopt,
    });
    record(ctx, "select", &arguments, |running| {
        let selected = select_checkpoint(
            ctx,
            &SelectRequest {
                candidate: &args.candidate,
                exam: &exam,
                judge: args.judge.as_ref(),
                cancel: &running.cancel_token(),
            },
        )?;
        let adopted = if args.adopt {
            let trained = load_candidate(ctx, &selected.candidate)?;
            Some(adopt_checkpoint(ctx, &trained, selected.chosen.step)?.candidate)
        } else {
            None
        };
        Ok(Picked { selected, adopted })
    })
}

/// What `exam-set power` found: the plan and what it came to.
#[derive(serde::Serialize)]
pub struct PlannedExam {
    /// The assumptions, the discordance and clustering taken from a pilot's
    /// report when one was named.
    pub plan: Plan,
    /// What simulating the planned test gave.
    pub planned: Planned,
    /// The exact sign test over families the release gate decides on: its
    /// power at the planned effect and the smallest lead it could see.
    pub sign_test: SignPlanned,
    /// Why a result of this exam is a pilot; empty when it is not one.
    pub pilot: Vec<String>,
}

/// Simulates the planned paired test.
pub fn power(args: &PowerArgs) -> Result<PlannedExam, Error> {
    let (discordance, icc) = match &args.from_report {
        None => (args.discordance, args.icc),
        Some(file) => {
            let text = std::fs::read_to_string(file)
                .map_err(|e| Error::Refused(format!("{}: {e}", file.display())))?;
            let report: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| Error::Refused(format!("{}: {e}", file.display())))?;
            // The report is the run's record or the bare report.
            let powered = report["outputs"]["ran"]
                .as_object()
                .map(|_| &report["outputs"]["ran"])
                .or_else(|| report["ran"].as_object().map(|_| &report["ran"]))
                .unwrap_or(&report);
            let power = &powered["comparisons"][0]["power"];
            let read = |name: &str| {
                power[name].as_f64().ok_or_else(|| {
                    Error::Refused(format!(
                        "{} holds no primary comparison's {name}",
                        file.display()
                    ))
                })
            };
            (read("discordance")?, read("icc")?)
        }
    };
    // A lead is a share of the discordant tasks won over lost: it cannot
    // exceed the discordance, and a plan that asks for one is no plan (its
    // power would be the largest possible lead's, under another name).
    if !(0.0..=1.0).contains(&discordance) || !(0.0..=discordance).contains(&args.effect) {
        return Err(Error::Refused(format!(
            "an effect of {} with a discordance of {discordance}: the effect is a lead in the share of \
             tasks right, between 0 and the discordance (at most 1)",
            args.effect
        )));
    }
    let plan = Plan {
        families: args.families,
        tasks_per_family: args.tasks_per_family,
        effect: args.effect,
        discordance,
        icc,
        replicates: args.replicates,
        resamples: 500,
        seed: Seed::new(resolve("seed", args.seed.map(Seed::value))),
    };
    Ok(PlannedExam {
        plan,
        planned: simulate(&plan),
        sign_test: sign_planned(&plan),
        pilot: pilot_reasons(args.families, args.training_runs),
    })
}

/// What `exam-report labels-export` wrote.
#[derive(serde::Serialize)]
pub struct LabelsExported {
    /// Items to label.
    pub items: usize,
    /// The seed the sample was drawn with; exporting again from the same
    /// report with it gives the same sample.
    pub seed: u64,
    /// The file of items.
    pub out: std::path::PathBuf,
    /// The key.
    pub key: std::path::PathBuf,
}

/// Writes the sample to label and its key.
pub fn labels_export(
    ctx: &Context,
    report: &std::path::Path,
    out: &std::path::Path,
    key: &std::path::Path,
    n: usize,
    seed: Option<Seed>,
) -> Result<LabelsExported, Error> {
    let records = reports::read_records(report)?;
    let seed = resolve("seed", seed.map(Seed::value));
    let (items, keyed) = audit::export(&records, &reports::StoredWording(ctx), n, seed);
    let lines: Vec<String> = items
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<_, _>>()
        .map_err(|e| Error::Refused(e.to_string()))?;
    std::fs::write(out, lines.join("\n") + "\n")
        .map_err(|e| Error::Refused(format!("{}: {e}", out.display())))?;
    let key_text =
        serde_json::to_string_pretty(&keyed).map_err(|e| Error::Refused(e.to_string()))?;
    std::fs::write(key, key_text).map_err(|e| Error::Refused(format!("{}: {e}", key.display())))?;
    Ok(LabelsExported {
        items: items.len(),
        seed,
        out: out.to_path_buf(),
        key: key.to_path_buf(),
    })
}

/// What the labels in `labels` say of the judge, by the key in `key`.
pub fn labels_import(
    labels: &std::path::Path,
    key: &std::path::Path,
) -> Result<audit::Agreement, Error> {
    let read = |path: &std::path::Path| {
        std::fs::read_to_string(path)
            .map_err(|e| Error::Refused(format!("{}: {e}", path.display())))
    };
    let keyed: std::collections::BTreeMap<String, audit::Keyed> = serde_json::from_str(&read(key)?)
        .map_err(|e| Error::Refused(format!("{}: {e}", key.display())))?;
    let mut given = std::collections::BTreeMap::new();
    for line in read(labels)?.lines().filter(|l| !l.trim().is_empty()) {
        let item: audit::Item = serde_json::from_str(line)
            .map_err(|e| Error::Refused(format!("{}: {e}", labels.display())))?;
        if let Some(label) = item.label {
            given.insert(item.id, label);
        }
    }
    Ok(audit::agreement(&given, &keyed))
}

/// Each arm's memorisation against what the candidate was trained to produce.
#[derive(serde::Serialize)]
pub struct Memorisation {
    /// The arms.
    pub arms: Vec<memorisation::ArmMemorisation>,
}

/// Measures the answers of the report against the candidate's training text.
pub fn memorise(
    ctx: &Context,
    report: &std::path::Path,
    candidate: &str,
) -> Result<Memorisation, Error> {
    let records = reports::read_records(report)?;
    let corpus = reports::training_corpus(ctx, candidate)?;
    let arms: std::collections::BTreeSet<String> = records
        .iter()
        .flat_map(|r| r.arms.keys().cloned())
        .collect();
    let arms: Vec<String> = arms.into_iter().collect();
    Ok(Memorisation {
        arms: memorisation::summarise(&corpus, &records, &arms),
    })
}

/// Runs an `exam-report` command.
pub fn report(ctx: &Context, format: Format, command: ExamReportCommand) -> Result<(), Error> {
    match command {
        ExamReportCommand::LabelsExport {
            report,
            out,
            key,
            n,
            seed,
        } => emit(format, &labels_export(ctx, &report, &out, &key, n, seed)?),
        ExamReportCommand::LabelsImport { labels, key } => {
            emit(format, &labels_import(&labels, &key)?);
        }
        ExamReportCommand::Memorisation { report, candidate } => {
            emit(format, &memorise(ctx, &report, &candidate)?);
        }
    }
    Ok(())
}

/// Runs an `exam-set` command.
pub fn set(ctx: &Context, format: Format, command: ExamSetCommand) -> Result<(), Error> {
    match command {
        ExamSetCommand::Create(args) => emit(format, &create(ctx, &args)?),
        ExamSetCommand::Power(args) => emit(format, &power(&args)?),
        ExamSetCommand::Show { id } => emit(format, &ExamSet::load(ctx, &id)?),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::cli::{Cli, Command};

    fn planned(words: &[&str]) -> PlannedExam {
        planning(words).unwrap()
    }

    fn planning(words: &[&str]) -> Result<PlannedExam, Error> {
        let argv = [
            "splinter",
            "exam-set",
            "power",
            "--replicates",
            "5",
            "--seed",
            "1",
        ]
        .into_iter()
        .chain(words.iter().copied());
        match Cli::try_parse_from(argv).unwrap().command {
            Some(Command::ExamSet(ExamSetCommand::Power(args))) => power(&args),
            other => panic!("not an exam-set power: {other:?}"),
        }
    }

    #[test]
    fn an_exam_of_few_families_or_one_training_seed_is_planned_as_a_pilot() {
        // seed: fixed so the five simulated exams are the same every run; the
        // pilot label does not depend on them.
        assert_eq!(planned(&["--families", "8"]).pilot.len(), 2);
        assert_eq!(planned(&["--families", "120"]).pilot.len(), 1);
        let enough = planned(&["--families", "120", "--training-runs", "3"]);
        assert!(enough.pilot.is_empty(), "{:?}", enough.pilot);
    }

    /// A lead larger than the discordance cannot happen: such a plan is
    /// refused, not given the power of a smaller lead.
    #[test]
    fn an_effect_beyond_the_discordance_is_refused() {
        let refused = planning(&["--effect", "0.4", "--discordance", "0.3"])
            .err()
            .expect("refused")
            .to_string();
        assert!(refused.contains("discordance"), "{refused}");
        assert!(planning(&["--effect", "0.3", "--discordance", "0.3"]).is_ok());
    }
}
