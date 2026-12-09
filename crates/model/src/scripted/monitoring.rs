// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose training runs as a
// job on a shared model service, for its clients. If your team needs
// expertise in testing training clients against a scripted service, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a scripted `train` job's report holds beyond its steps: a run that
//! names monitoring records and `eval_every > 0` evaluates them every
//! `eval_every` steps, stops once `patience` evaluations in a row did not beat
//! the best, evaluates the last step when it selects, and exports the best
//! evaluation's adapter, as brain's does; a
//! preference or feedback run reports the scores of its objective.

use serde_json::{json, Value};

use crate::scripted::jobs::JobScript;

/// How a run that watches monitoring records went: the evaluations it took,
/// the best of them, and where it stopped.
pub(crate) struct Monitored {
    /// `(step, monitoring loss)` of each evaluation, in order.
    points: Vec<(u32, f64)>,
    /// The step of the evaluation with the lowest loss.
    selected: u32,
    /// Steps trained before the budget or the patience ended the run.
    pub(crate) completed: u32,
    stopped_early: bool,
}

impl Monitored {
    /// The text of the adapter exported: it names the step it was taken at.
    pub(crate) fn adapter(&self, seed: &Value) -> String {
        format!("scripted adapter, seed {seed}, step {}", self.selected)
    }

    /// The monitoring fields of the job's report.
    pub(crate) fn report_into(&self, report: &mut Value) {
        report["monitor_records"] = json!(2);
        report["curve"] = self
            .points
            .iter()
            .map(|(step, loss)| {
                json!({"step": step, "train_loss": 1.0 / f64::from(*step), "monitor_loss": loss})
            })
            .collect();
        report["selected_step"] = json!(self.selected);
        report["selection"] = json!("best_monitor_loss");
        report["stopped_early"] = json!(self.stopped_early);
    }
}

/// The monitored run of a `train` job, or `None` where it watches nothing: an
/// evaluation every `eval_every` steps reads its loss from the script.
pub(crate) fn monitored(script: &JobScript, params: &Value) -> Option<Monitored> {
    let every = u32::try_from(params["eval_every"].as_u64()?).ok()?;
    let data: Value =
        serde_json::from_str(params["data"].as_str().unwrap_or("{}")).unwrap_or_default();
    // Brain evaluates after a step it has trained, so a job of no steps takes
    // none, and one whose budget is shorter than `eval_every` takes its last.
    if every == 0 || script.steps == 0 || data["monitor"].is_null() || params["objective"] != "sft"
    {
        return None;
    }
    let patience = params["patience"].as_u64().unwrap_or(0);
    let mut run = Monitored {
        points: Vec::new(),
        selected: script.steps,
        completed: script.steps,
        stopped_early: false,
    };
    let (mut best, mut stale) = (f64::INFINITY, 0);
    // A run that evaluates selects on it, patience or not, and evaluates the
    // budget's end too, as brain's does, whether or not the spacing reaches it.
    let last = (!script.steps.is_multiple_of(every)).then_some(script.steps);
    let due = (every..=script.steps).step_by(every as usize).chain(last);
    for (index, step) in due.enumerate() {
        let loss = script
            .validation_losses
            .get(index)
            .copied()
            .unwrap_or(1.0 / (index + 1) as f64);
        run.points.push((step, loss));
        if loss < best {
            (best, stale, run.selected) = (loss, 0, step);
        } else {
            stale += 1;
        }
        if patience > 0 && stale >= patience {
            (run.completed, run.stopped_early) = (step, true);
            break;
        }
    }
    Some(run)
}

/// The fields of a preference run's report.
pub(crate) fn preference_fields(report: &mut Value, params: &Value) {
    let pairs = json!({"accuracy": 0.75, "mean_margin": 0.5, "pairs": 4, "skipped": 0});
    report["beta"] = params["beta"].clone();
    report["nll_weight"] = params["nll_weight"].clone();
    report["trained_from"] = Value::Null;
    report["train_score"] = pairs.clone();
    report["held_out_score"] = pairs;
    report["base_score"] = Value::Null;
    report["tuned_score"] = Value::Null;
}

/// The fields of a feedback (KTO) run's report.
pub(crate) fn feedback_fields(report: &mut Value, params: &Value) {
    report["beta"] = json!(0.1);
    report["desirable_weight"] = params["desirable_weight"].clone();
    report["undesirable_weight"] = params["undesirable_weight"].clone();
    report["desirable_examples"] = json!(2);
    report["undesirable_examples"] = json!(1);
    report["initial_loss"] = json!(0.69);
    report["final_loss"] = json!(0.5);
    report["desirable_logratio"] = json!(0.2);
    report["undesirable_logratio"] = json!(-0.3);
    report["base_score"] = Value::Null;
    report["tuned_score"] = Value::Null;
}
