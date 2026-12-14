// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The transformations a counterfactual makes of a recorded trajectory, by
//! kind, and the steps each names
//! ([`super::counterfactual`] lays them out over a trajectory).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::{NewCall, NewMessage};

/// What an injected fault says when no failure text is given.
pub const DEFAULT_FAILURE: &str = "the tool returned an error and changed nothing";

/// The kinds of transformation, by name.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum TransformationKind {
    /// Continue from a chosen message.
    Branch,
    /// Replace a failed action by a written one.
    CorrectAction,
    /// Replace an action's tool calls.
    ReplaceToolCall,
    /// Omit actions that were not needed.
    RemoveRedundant,
    /// Remove user turns that were not needed.
    RemoveInstructions,
    /// Solve the task again from its request.
    AlternativeSolution,
    /// Make an action fail, and let the agent recover.
    InjectFault,
    /// Omit a span of actions of a long solution.
    Shorten,
    /// A teacher's correction at a failed step, continued as a fork
    /// correction.
    GenerateCorrection,
}

/// How many messages a transformation names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arity {
    /// None.
    None,
    /// Exactly one: its branch point.
    One,
    /// Exactly two: the first and last of a span.
    Span,
    /// One or more.
    Many,
}

impl TransformationKind {
    /// Every kind.
    pub const ALL: [Self; 9] = [
        Self::Branch,
        Self::CorrectAction,
        Self::ReplaceToolCall,
        Self::RemoveRedundant,
        Self::RemoveInstructions,
        Self::AlternativeSolution,
        Self::InjectFault,
        Self::Shorten,
        Self::GenerateCorrection,
    ];

    /// The kinds a model may propose: those that need no message written
    /// (a written message is a teacher's, asked for as a generated
    /// correction).
    pub const PROPOSABLE: [Self; 7] = [
        Self::Branch,
        Self::RemoveRedundant,
        Self::RemoveInstructions,
        Self::AlternativeSolution,
        Self::InjectFault,
        Self::Shorten,
        Self::GenerateCorrection,
    ];

    /// Its name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Branch => "branch",
            Self::CorrectAction => "correct-action",
            Self::ReplaceToolCall => "replace-tool-call",
            Self::RemoveRedundant => "remove-redundant",
            Self::RemoveInstructions => "remove-instructions",
            Self::AlternativeSolution => "alternative-solution",
            Self::InjectFault => "inject-fault",
            Self::Shorten => "shorten",
            Self::GenerateCorrection => "generate-correction",
        }
    }

    /// How many messages it names.
    #[must_use]
    pub fn arity(self) -> Arity {
        match self {
            Self::Branch
            | Self::CorrectAction
            | Self::ReplaceToolCall
            | Self::InjectFault
            | Self::GenerateCorrection => Arity::One,
            Self::RemoveRedundant | Self::RemoveInstructions => Arity::Many,
            Self::Shorten => Arity::Span,
            Self::AlternativeSolution => Arity::None,
        }
    }

    /// The transformation of this kind at the steps `steps` (as
    /// [`Self::arity`] says), for a kind that needs nothing written; an
    /// injected fault says [`DEFAULT_FAILURE`].
    ///
    /// # Errors
    /// The kind needs a written message, or `steps` is not its arity.
    pub fn at(self, steps: &[u64]) -> Result<Transformation, String> {
        let wrong = || {
            format!(
                "{self} names {}, not {} steps",
                match self.arity() {
                    Arity::None => "no step",
                    Arity::One => "one step",
                    Arity::Span => "two steps (the first and last of the span)",
                    Arity::Many => "one or more steps",
                },
                steps.len()
            )
        };
        let one = || match steps {
            [at] => Ok(*at),
            _ => Err(wrong()),
        };
        Ok(match self {
            Self::Branch => Transformation::Branch { at: one()? },
            Self::GenerateCorrection => Transformation::GenerateCorrection { at: one()? },
            Self::InjectFault => Transformation::InjectFault {
                at: one()?,
                failure: DEFAULT_FAILURE.into(),
            },
            Self::AlternativeSolution if steps.is_empty() => Transformation::AlternativeSolution,
            Self::Shorten => match steps {
                [from, to] => Transformation::Shorten {
                    from: *from.min(to),
                    to: *from.max(to),
                },
                _ => return Err(wrong()),
            },
            Self::RemoveRedundant if !steps.is_empty() => Transformation::RemoveRedundant {
                steps: steps.to_vec(),
            },
            Self::RemoveInstructions if !steps.is_empty() => Transformation::RemoveInstructions {
                steps: steps.to_vec(),
            },
            Self::CorrectAction | Self::ReplaceToolCall => {
                return Err(format!(
                    "{self} needs the message or calls written: a person writes them, or a \
                     teacher writes a generated correction"
                ))
            }
            _ => return Err(wrong()),
        })
    }
}

impl fmt::Display for TransformationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TransformationKind {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|k| k.as_str() == text)
            .ok_or_else(|| {
                format!(
                    "{text:?} is not a transformation: {}",
                    Self::ALL.map(Self::as_str).join(", ")
                )
            })
    }
}

/// A transformation of a recorded trajectory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Transformation {
    /// Continue from step `at`.
    Branch {
        /// The last step kept.
        at: u64,
    },
    /// The action of step `at` replaced by `message`.
    CorrectAction {
        /// The failed action.
        at: u64,
        /// The action in its place: an assistant message with tool calls.
        message: NewMessage,
    },
    /// The calls of the action of step `at` replaced by `calls`, its words
    /// kept.
    ReplaceToolCall {
        /// The action.
        at: u64,
        /// The calls in place of its own.
        calls: Vec<NewCall>,
    },
    /// The actions of `steps` omitted.
    RemoveRedundant {
        /// The actions.
        steps: Vec<u64>,
    },
    /// The user turns of `steps` removed; never the request.
    RemoveInstructions {
        /// The turns.
        steps: Vec<u64>,
    },
    /// The task solved again from its request.
    AlternativeSolution,
    /// The action of step `at` not run, and the agent told its call failed
    /// with `failure`.
    InjectFault {
        /// The action that fails.
        at: u64,
        /// What the failure says.
        failure: String,
    },
    /// The actions from step `from` to step `to` omitted.
    Shorten {
        /// The first action omitted.
        from: u64,
        /// The last.
        to: u64,
    },
    /// A teacher's guidance after the step before `at`, continued as a fork
    /// correction.
    GenerateCorrection {
        /// The failed step.
        at: u64,
    },
}

impl Transformation {
    /// Its kind.
    #[must_use]
    pub fn kind(&self) -> TransformationKind {
        match self {
            Self::Branch { .. } => TransformationKind::Branch,
            Self::CorrectAction { .. } => TransformationKind::CorrectAction,
            Self::ReplaceToolCall { .. } => TransformationKind::ReplaceToolCall,
            Self::RemoveRedundant { .. } => TransformationKind::RemoveRedundant,
            Self::RemoveInstructions { .. } => TransformationKind::RemoveInstructions,
            Self::AlternativeSolution => TransformationKind::AlternativeSolution,
            Self::InjectFault { .. } => TransformationKind::InjectFault,
            Self::Shorten { .. } => TransformationKind::Shorten,
            Self::GenerateCorrection { .. } => TransformationKind::GenerateCorrection,
        }
    }

    /// The steps it names, in order.
    #[must_use]
    pub fn steps(&self) -> Vec<u64> {
        match self {
            Self::Branch { at }
            | Self::CorrectAction { at, .. }
            | Self::ReplaceToolCall { at, .. }
            | Self::InjectFault { at, .. }
            | Self::GenerateCorrection { at } => vec![*at],
            Self::RemoveRedundant { steps } | Self::RemoveInstructions { steps } => steps.clone(),
            Self::Shorten { from, to } => vec![*from, *to],
            Self::AlternativeSolution => Vec::new(),
        }
    }
}
