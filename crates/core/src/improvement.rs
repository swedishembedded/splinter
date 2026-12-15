// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the choice between retraining, a better
// harness, retrieval or no change at all, on measured cost-adjusted gain, for
// its clients. If your team needs expertise in deciding how an agent should be
// improved before spending a training budget, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The improvement decision as a precondition of training: what `improve`
//! decided for one capability, written to a file a learning-factory recipe's
//! `model.train` stage names, so the controller (which holds no state root)
//! refuses to train when a change that needs no training was shown to do.
//!
//! Training is permitted only when a harness or retrieval arm was measured
//! and, among the arms that train nothing, the decision was to change
//! nothing: a model is trained only when the tools and retrieval could not
//! fix the capability.

use serde::{Deserialize, Serialize};

/// The schema of an improvement decision file.
pub const IMPROVEMENT_DECISION_SCHEMA: &str = "splinter.improvement-decision/1";

/// What the decision says about training a model for the capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "training", rename_all = "snake_case")]
pub enum TrainingPrecondition {
    /// The arms that train nothing were measured and none was worth
    /// applying: training may go ahead.
    Permitted,
    /// An arm that trains nothing was worth applying: apply it instead.
    NotNeeded {
        /// The arm.
        arm: String,
    },
    /// The decision cannot permit training.
    Unmet {
        /// Why.
        reason: String,
    },
}

/// One `improve` decision, as the precondition file holds it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImprovementDecision {
    /// [`IMPROVEMENT_DECISION_SCHEMA`].
    pub schema: String,
    /// The capability, as the experiment named it.
    pub capability: String,
    /// The task set that stood for it.
    pub target_tasks: String,
    /// The incumbent the arms were measured against.
    pub incumbent: String,
    /// The recorded `improve` run that decided.
    pub run: String,
    /// The arms measured that train nothing (harness, retrieval, samples),
    /// by label.
    pub measured_without_training: Vec<String>,
    /// The arm the whole decision applies; `None` for no change.
    pub chosen: Option<String>,
    /// What it says about training.
    #[serde(flatten)]
    pub precondition: TrainingPrecondition,
}

impl ImprovementDecision {
    /// The decision `bytes` hold, checked against its schema.
    ///
    /// # Errors
    /// The bytes are not an improvement decision.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let decision: Self = serde_json::from_slice(bytes)
            .map_err(|e| format!("not an improvement decision: {e}"))?;
        if decision.schema != IMPROVEMENT_DECISION_SCHEMA {
            return Err(format!(
                "schema {:?} is not {IMPROVEMENT_DECISION_SCHEMA}",
                decision.schema
            ));
        }
        Ok(decision)
    }

    /// Refuses training unless the decision permits it, saying why and what
    /// to do instead.
    ///
    /// # Errors
    /// The refusal.
    pub fn permits_training(&self) -> Result<(), String> {
        match &self.precondition {
            TrainingPrecondition::Permitted => Ok(()),
            TrainingPrecondition::NotNeeded { arm } => Err(format!(
                "improve (run {}) found that {arm}, which trains nothing, is worth applying to \
                 {:?}: apply it instead of training",
                self.run, self.capability
            )),
            TrainingPrecondition::Unmet { reason } => Err(format!(
                "improve (run {}) cannot permit training for {:?}: {reason}",
                self.run, self.capability
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decision(precondition: TrainingPrecondition) -> ImprovementDecision {
        ImprovementDecision {
            schema: IMPROVEMENT_DECISION_SCHEMA.into(),
            capability: "repair failing tests".into(),
            target_tasks: "blake3:00".into(),
            incumbent: "policy:default".into(),
            run: "run-1".into(),
            measured_without_training: vec!["more follow-ups".into()],
            chosen: None,
            precondition,
        }
    }

    #[test]
    fn only_a_permitted_decision_permits_training_and_the_file_round_trips() {
        let permitted = decision(TrainingPrecondition::Permitted);
        let text = serde_json::to_vec(&permitted).unwrap();
        assert!(String::from_utf8_lossy(&text).contains("\"training\":\"permitted\""));
        assert_eq!(ImprovementDecision::parse(&text).unwrap(), permitted);
        assert!(permitted.permits_training().is_ok());
        let why = decision(TrainingPrecondition::NotNeeded {
            arm: "retrieval".into(),
        })
        .permits_training()
        .unwrap_err();
        assert!(
            why.contains("retrieval") && why.contains("instead"),
            "{why}"
        );
        assert!(decision(TrainingPrecondition::Unmet {
            reason: "no arm".into()
        })
        .permits_training()
        .is_err());
        let mut other = permitted;
        other.schema = "x".into();
        assert!(ImprovementDecision::parse(&serde_json::to_vec(&other).unwrap()).is_err());
    }
}
