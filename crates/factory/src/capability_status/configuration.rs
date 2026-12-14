// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations whose baselines are
// measured under the very configuration their candidates are judged under,
// for its clients. If your team needs expertise in fair before-and-after
// comparisons of fine-tuned models, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The configuration a measurement was taken under, read from its trials:
//! the models, the agents (adapter and the version it reported) and the
//! sandboxes. A capability's baseline is measured before training under
//! the configuration its candidate's evaluation runs the baseline arm
//! under; [`compare`] says whether one was, and what differs.

use std::collections::BTreeSet;
use std::path::Path;

use serde::Serialize;
use splinter_core::factory::product::TrialResult;

use crate::query::{self, ArmSide, Page, TrialFilter};

/// What a measurement ran under.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Configuration {
    /// The models that made the attempts.
    pub models: BTreeSet<String>,
    /// The agents, each `adapter@version` (the version absent when the
    /// agent reported none).
    pub agents: BTreeSet<String>,
    /// The sandbox providers the attempts ran in; empty when none was
    /// recorded.
    pub sandboxes: BTreeSet<String>,
}

impl Configuration {
    /// Add what `trial` ran under.
    pub fn add(&mut self, trial: &TrialResult) {
        self.models.extend(trial.model.clone());
        let agent = &trial.agent;
        self.agents.insert(match &agent.version {
            Some(version) => format!("{}@{version}", agent.name),
            None => agent.name.clone(),
        });
        self.sandboxes
            .extend(trial.sandbox.as_ref().map(|s| s.provider.clone()));
    }

    /// What differs between this (the baseline measurement's) and
    /// `evaluated` (the evaluation's baseline arm's), one line each.
    #[must_use]
    pub fn differences(&self, evaluated: &Self) -> Vec<String> {
        let mut out = Vec::new();
        for (what, measured, arm) in [
            ("models", &self.models, &evaluated.models),
            ("agents", &self.agents, &evaluated.agents),
            ("sandboxes", &self.sandboxes, &evaluated.sandboxes),
        ] {
            if measured != arm {
                out.push(format!(
                    "{what}: {} against {}",
                    shown(measured),
                    shown(arm)
                ));
            }
        }
        out
    }
}

fn shown(set: &BTreeSet<String>) -> String {
    if set.is_empty() {
        "none recorded".to_owned()
    } else {
        set.iter().cloned().collect::<Vec<_>>().join(", ")
    }
}

/// The configuration the baseline arm of the evaluation `stage` of `run`
/// ran under; none when its trials cannot be read (a protected
/// evaluation's arms are its examiner's).
#[must_use]
pub fn of_baseline_arm(run: &Path, stage: &str) -> Option<Configuration> {
    let mut configuration = Configuration::default();
    let mut offset = 0;
    loop {
        let page = Page::new(offset, query::MAX_PAGE_SIZE).ok()?;
        let read =
            query::arm_trials(run, stage, ArmSide::Baseline, page, &TrialFilter::default()).ok()?;
        for row in &read.trials.items {
            configuration.add(&row.trial);
        }
        match read.trials.next {
            Some(next) if next > offset => offset = next,
            _ => return Some(configuration),
        }
    }
}

/// How a candidate's evaluation compares with the capability's baseline
/// measurements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BaselineCheck {
    /// The evaluation whose baseline arm was compared.
    pub evaluation: String,
    /// The baseline measurement it was compared with (`RUN#STAGE`); none
    /// when the capability has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline: Option<String>,
    /// Whether that measurement ran under the evaluation's configuration.
    pub matches: bool,
    /// What differs, one line each.
    pub differences: Vec<String>,
}

/// The evaluation `evaluation`, whose baseline arm ran under `evaluated`,
/// against `baselines` (each named, with its configuration): the first
/// that matches, else the newest with what differs.
#[must_use]
pub fn compare(
    evaluation: &str,
    evaluated: &Configuration,
    baselines: &[(String, &Configuration)],
) -> BaselineCheck {
    if let Some((name, _)) = baselines
        .iter()
        .find(|(_, c)| c.differences(evaluated).is_empty())
    {
        return BaselineCheck {
            evaluation: evaluation.to_owned(),
            baseline: Some(name.clone()),
            matches: true,
            differences: Vec::new(),
        };
    }
    match baselines.last() {
        Some((name, configuration)) => BaselineCheck {
            evaluation: evaluation.to_owned(),
            baseline: Some(name.clone()),
            matches: false,
            differences: configuration.differences(evaluated),
        },
        None => BaselineCheck {
            evaluation: evaluation.to_owned(),
            baseline: None,
            matches: false,
            differences: vec!["no baseline was measured on its collections".to_owned()],
        },
    }
}
