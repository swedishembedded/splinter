// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the choice between retraining, a better
// harness, more search or no change at all, on measured cost-adjusted gain,
// for its clients. If your team needs expertise in deciding how an agent
// should be improved before spending a training budget, you can procure our
// services by sending an email to info@swedishembedded.com.

//! `improve`: choosing how to improve an agent.

use std::fmt::Write as _;

use serde::Serialize;
use splinter_sdk::improve::{
    decision_of, fixed_comparison, improve, parse_experiment, FixedComparison, ImprovementReport,
    SolveArms,
};
use splinter_sdk::measure::intervention::Decision;
use splinter_sdk::runs::Recorded;
use splinter_sdk::tasks::resolve_set;
use splinter_sdk::vocabulary::improvement::TrainingPrecondition;
use splinter_sdk::{Context, Error};

use crate::cli::ImproveArgs;
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// What `improve` reports over one or more experiments.
#[derive(Serialize)]
pub struct ImproveOutput {
    /// Each experiment, in the order given.
    pub experiments: Vec<Recorded<ImprovementReport>>,
    /// The choices against every fixed strategy, when asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fixed: Option<FixedComparison>,
}

impl Report for ImproveOutput {
    fn human(&self) -> String {
        let mut out = String::new();
        for run in &self.experiments {
            let report = &run.report;
            let _ = writeln!(out, "{}  (run {})", report.target_capability, run.run);
            for score in &report.verdict.scores {
                let _ = writeln!(
                    out,
                    "  {:<28} gain {} bound {} cost {:.0}s net {}{}",
                    score.label,
                    score.mean_gain.map_or("-".into(), |g| format!("{g:+.3}")),
                    score.lower_bound.map_or("-".into(), |g| format!("{g:+.3}")),
                    score.cost,
                    score.net_value.map_or("-".into(), |n| format!("{n:.0}")),
                    score
                        .ineligible
                        .as_ref()
                        .map_or(String::new(), |why| format!("  ({why:?})")),
                );
            }
            for arm in report.arms.iter().filter(|a| a.measured.is_none()) {
                let _ = writeln!(
                    out,
                    "  {:<28} {}",
                    arm.label,
                    arm.note.as_deref().unwrap_or("")
                );
            }
            match &report.verdict.decision {
                Decision::Apply { label, net_value } => {
                    let _ = writeln!(out, "  choose {label} (net {net_value:.0}s)");
                }
                Decision::NoChange { reason } => {
                    let _ = writeln!(out, "  change nothing: {reason}");
                }
            }
            let _ = writeln!(
                out,
                "  training: {}",
                match &report.training {
                    TrainingPrecondition::Permitted =>
                        "permitted: no arm that trains nothing is worth applying".to_string(),
                    TrainingPrecondition::NotNeeded { arm } =>
                        format!("not needed: apply {arm}, which trains nothing"),
                    TrainingPrecondition::Unmet { reason } => format!("not permitted: {reason}"),
                }
            );
        }
        if let Some(fixed) = &self.fixed {
            let _ = writeln!(out, "choices {:.0}s in all", fixed.selected_net);
            for (label, strategy) in &fixed.strategies {
                let _ = writeln!(
                    out,
                    "  always {label}: {:.0}s over {} experiment(s) (the choices there: {:.0}s)",
                    strategy.net, strategy.experiments, strategy.selected_net_on_these
                );
            }
            let _ = writeln!(
                out,
                "{}",
                if fixed.beats_every_fixed_strategy {
                    "the choices are worth at least every fixed strategy"
                } else {
                    "some fixed strategy was worth more than the choices"
                }
            );
        }
        out
    }
}

/// Runs `improve` over the files named.
pub fn improve_command(ctx: &Context, format: Format, args: ImproveArgs) -> Result<Exit, Error> {
    if args.decision.is_some() && args.experiments.len() != 1 {
        return Err(Error::Refused(
            "--decision writes the decision of one experiment; name exactly one".into(),
        ));
    }
    let mut experiments = Vec::new();
    for file in &args.experiments {
        let text = std::fs::read_to_string(file).map_err(|e| {
            Error::Refused(format!(
                "cannot read the experiment {}: {e}",
                file.display()
            ))
        })?;
        let parsed = parse_experiment(&text)?;
        let tasks = resolve_set(ctx, parsed.tasks())?;
        let experiment = parsed.into_experiment(ctx, tasks)?;
        let mut arms = SolveArms::new(ctx, splinter_sdk::agent::CancelToken::new());
        experiments.push(improve(ctx, &experiment, &mut arms)?);
    }
    if let (Some(file), [recorded]) = (&args.decision, experiments.as_slice()) {
        let text = serde_json::to_string_pretty(&decision_of(recorded))
            .map_err(|e| Error::Refused(format!("the improvement decision: {e}")))?;
        std::fs::write(file, format!("{text}\n"))
            .map_err(|e| Error::Refused(format!("cannot write {}: {e}", file.display())))?;
    }
    let fixed = (args.compare_fixed || experiments.len() > 1)
        .then(|| fixed_comparison(&experiments.iter().map(|e| &e.report).collect::<Vec<_>>()));
    emit(format, &ImproveOutput { experiments, fixed });
    Ok(Exit::Ok)
}
