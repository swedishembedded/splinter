// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-set curation that projects
// verified agent experience into supervised datasets, for its clients. If
// your team needs expertise in dataset curation for fine-tuning, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The names a dataset build is asked in: its views, and the advantage a
//! policy-gradient dataset is read by, as the command line spells them.

use std::str::FromStr;

use serde::Serialize;
use splinter_core::annotation::Strength;
use splinter_data::{
    AdvantageKind, Cpt, Critic, DecisionView, DenoiseView, Feedback, OutcomeView, PolicyGradient,
    Preference, Rehearsal, Retrieval, SftFinal, SftStep, Transition, VerifierView, Voice,
};

use splinter_orchestrator::error::OrchestratorError;

/// The weakest decision a view counts when a build names none:
/// consistency admits critiques verified by their retry's outcome and
/// agreement among answers, and leaves judged verdicts to be asked for.
pub const DEFAULT_MIN_STRENGTH: Strength = Strength::Consistency;

/// The views a dataset can be built through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ViewName {
    /// A passed experience's instruction and final answer.
    SftFinal,
    /// Each action of a trajectory, in the context before it.
    SftStep,
    /// A task and candidate answer, and a verified critique of it.
    Critic,
    /// A prompt and two continuations of it, the first preferred: a verified
    /// pass and a verified fail of one task by one policy, or a repair against
    /// the failure it continues.
    Preference,
    /// A verified attempt's continuation of its prompt, desirable when it
    /// passed: KTO.
    Feedback,
    /// A task and candidate answer, and `pass` or `fail`.
    Verifier,
    /// The passing action where a passing and a failed attempt part.
    Decision,
    /// An instruction and the source span it is grounded in.
    Retrieval,
    /// A whole trajectory and its derived reward.
    Outcome,
    /// A denoise task's corrupted passage and its original.
    Denoise,
    /// The raw text of source parts.
    Cpt,
    /// The writer's own text as the answer, in the shape the policy is
    /// asked in.
    Voice,
    /// A model's own answers as given, unless a verifier decided one wrong:
    /// what a run rehearses so the new data does not move it off them.
    Rehearsal,
    /// Each action of every graded attempt, with the attempt's advantage over
    /// the other attempts of its task: reinforcement learning from rollouts.
    PolicyGradient,
    /// The student's own conversation of every attempt, passed or failed, with
    /// a teacher context built from what the verifier knows (the hidden checks
    /// that failed, the reference change): on-policy self-distillation, dense
    /// per-token credit where no group advantage exists.
    SelfDistill,
    /// What the environment answered each action of every attempt, passed or
    /// failed, in the context through the action: implicit world modelling.
    Transition,
}

impl ViewName {
    /// Every view, in the order `--help` lists them.
    pub const ALL: [Self; 16] = [
        Self::SftFinal,
        Self::SftStep,
        Self::Critic,
        Self::Preference,
        Self::Feedback,
        Self::Verifier,
        Self::Decision,
        Self::Retrieval,
        Self::Outcome,
        Self::Denoise,
        Self::Cpt,
        Self::Voice,
        Self::Rehearsal,
        Self::PolicyGradient,
        Self::SelfDistill,
        Self::Transition,
    ];

    /// The name a command line uses: the view's own, which its records
    /// carry.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SftFinal => SftFinal::NAME,
            Self::SftStep => SftStep::NAME,
            Self::Critic => Critic::NAME,
            Self::Preference => Preference::NAME,
            Self::Feedback => Feedback::NAME,
            Self::Verifier => VerifierView::NAME,
            Self::Decision => DecisionView::NAME,
            Self::Retrieval => Retrieval::NAME,
            Self::Outcome => OutcomeView::NAME,
            Self::Denoise => DenoiseView::NAME,
            Self::Cpt => Cpt::NAME,
            Self::Voice => Voice::NAME,
            Self::Rehearsal => Rehearsal::NAME,
            Self::PolicyGradient => PolicyGradient::NAME,
            Self::SelfDistill => PolicyGradient::SELF_DISTILL,
            Self::Transition => Transition::NAME,
        }
    }
}

impl FromStr for ViewName {
    type Err = OrchestratorError;

    fn from_str(text: &str) -> Result<Self, OrchestratorError> {
        Self::ALL
            .into_iter()
            .find(|view| view.as_str() == text)
            .ok_or_else(|| {
                let names: Vec<&str> = Self::ALL.iter().map(|v| v.as_str()).collect();
                OrchestratorError::Refused(format!(
                    "unknown view {text:?}; the views are {}",
                    names.join(", ")
                ))
            })
    }
}

/// An `--advantage`: `standardised`, `mean-centred`, `leave-one-out` or
/// `positive`.
pub fn parse_advantage(text: &str) -> Result<AdvantageKind, OrchestratorError> {
    match text {
        "standardised" => Ok(AdvantageKind::Standardised),
        "mean-centred" => Ok(AdvantageKind::MeanCentred),
        "leave-one-out" => Ok(AdvantageKind::LeaveOneOut),
        "positive" => Ok(AdvantageKind::Positive),
        _ => Err(OrchestratorError::Refused(format!(
            "{text:?} is not an advantage: standardised (GRPO's, the default), mean-centred, \
             leave-one-out or positive"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advantages_and_view_names_parse_or_are_refused() {
        assert_eq!(
            parse_advantage("mean-centred").ok(),
            Some(AdvantageKind::MeanCentred)
        );
        assert_eq!(
            parse_advantage("positive").ok(),
            Some(AdvantageKind::Positive)
        );
        assert_eq!(
            parse_advantage("leave-one-out").ok(),
            Some(AdvantageKind::LeaveOneOut)
        );
        assert!(parse_advantage("raw").is_err());
        for view in ViewName::ALL {
            assert_eq!(view.as_str().parse::<ViewName>().ok(), Some(view));
        }
        assert!("sft".parse::<ViewName>().is_err());
    }
}
