// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations whose every verdict is
// produced by code that names itself, for its clients. If your team needs
// expertise in rigorous answer verification, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The verifiers of a task kind, and what each is made from.
//!
//! A task kind lists the verifiers its answers are held to
//! ([`VerifierKind`]); [`VerifierKind::needs`] is the one place that says
//! what each needs besides the task and the answer ([`Needs`]), so a stage
//! that grades provides what its kinds need and makes nothing by name. Some
//! read only the task and the answer: an exact match under a normalisation,
//! a stated reference, the claim gate's terms, a speech's form, a final
//! number, a line count. [`plain_verifier`] makes those, the same wherever an
//! answer is graded, by the producer names and versions every verdict they
//! write carries. The others are made from what they need:
//! [`evidence_verifier`] from the source store the task's evidence is in,
//! [`runtime_verifier`] from the runtimes its code runs in. A judge, other
//! answers and a workspace are a run's own.

use splinter_core::annotation::Producer;
use splinter_eval::verifiers::executable::ExecutableVerifier;
use splinter_eval::verifiers::form::{FinalNumberVerifier, LineCountVerifier};
use splinter_eval::verifiers::formal::{ExactMatchVerifier, StatedReferenceVerifier};
use splinter_eval::verifiers::grounding::{GroundingPolicy, GroundingVerifier};
use splinter_eval::verifiers::mutation::{MutationPolicy, MutationValidatedVerifier};
use splinter_eval::verifiers::normalise::Normalisation;
use splinter_eval::verifiers::quotation::{QuotationPolicy, QuotationVerifier, StoredEvidence};
use splinter_eval::verifiers::speech::SpeechVerifier;
use splinter_eval::verifiers::Verifier;
use splinter_sandbox::RuntimeEnvironment;
use splinter_store::sources::SourceStore;

use super::VerifierKind;
use crate::claims::answer::ClaimTermsVerifier;

/// The producer of the formal verifier's verdicts on generated tasks.
pub const FORMAL_PRODUCER: &str = "splinter-lab/exact-match:lenient";

/// The formal verifier's version: bumped with its normalisation.
pub const FORMAL_VERSION: &str = "1";

/// The producer of the stated-reference verifier's verdicts.
pub const STATED_PRODUCER: &str = "splinter-lab/reference-stated:lenient";

/// The stated-reference verifier's version: bumped with its normalisation,
/// its bound on the answer's length or what it takes for a hedge.
pub const STATED_VERSION: &str = "2";

/// Who the speech verdicts name as their producer.
pub const SPEECH_PRODUCER: &str = "splinter-lab/speech";

/// The version of the speech check; a changed check carries a new one.
pub const SPEECH_VERSION: &str = "1";

/// The producer of the final-number verifier's verdicts.
pub const FINAL_NUMBER_PRODUCER: &str = "splinter-lab/final-number";
/// Its version.
pub const FINAL_NUMBER_VERSION: &str = "1";

/// The producer of the line-count verifier's verdicts.
pub const LINE_COUNT_PRODUCER: &str = "splinter-lab/line-count";
/// Its version.
pub const LINE_COUNT_VERSION: &str = "1";

/// The producer of the quotation verifier's verdicts.
pub const QUOTATION_PRODUCER: &str = "splinter-lab/quotation";

/// The quotation verifier's version: bumped with its policy or the way it
/// reads a quotation.
pub const QUOTATION_VERSION: &str = "1";

/// The fewest words a quoted passage runs to count as a claim to a passage.
pub const QUOTATION_MIN_WORDS: usize = 8;

/// The share of the reference advice an answer must reproduce.
pub const QUOTATION_MIN_RECALL: f64 = 0.5;

/// Who the grounding verdicts name as their producer.
pub const GROUNDING_PRODUCER: &str = "splinter-lab/grounding";

/// The version of the grounding check; a changed check carries a new one.
pub const GROUNDING_VERSION: &str = "1";

/// The proper names a dialogue may state that nothing in its source grounds:
/// the check cannot tell a form of address or a common name from a person,
/// and one stray name is not the invented specifics it exists to refuse.
pub const GROUNDING_MAX_NAMES: usize = 1;

fn producer(name: &str, version: &str) -> Producer {
    Producer {
        name: name.into(),
        version: version.into(),
    }
}

/// The verifier `kind` names when it reads only the task and the answer;
/// `None` for a kind that needs a run's environment.
#[must_use]
pub fn plain_verifier(kind: VerifierKind) -> Option<Box<dyn Verifier>> {
    Some(match kind {
        VerifierKind::Formal => Box::new(ExactMatchVerifier::new(
            producer(FORMAL_PRODUCER, FORMAL_VERSION),
            Normalisation::LENIENT,
        )),
        VerifierKind::Stated => Box::new(StatedReferenceVerifier::new(
            producer(STATED_PRODUCER, STATED_VERSION),
            Normalisation::LENIENT,
        )),
        VerifierKind::Terms => Box::new(ClaimTermsVerifier::new()),
        VerifierKind::Speech => Box::new(SpeechVerifier::new(producer(
            SPEECH_PRODUCER,
            SPEECH_VERSION,
        ))),
        VerifierKind::FinalNumber => Box::new(FinalNumberVerifier::new(producer(
            FINAL_NUMBER_PRODUCER,
            FINAL_NUMBER_VERSION,
        ))),
        VerifierKind::LineCount => Box::new(LineCountVerifier::new(producer(
            LINE_COUNT_PRODUCER,
            LINE_COUNT_VERSION,
        ))),
        _ => return None,
    })
}

/// What a verifier is made from, besides the task and the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs {
    /// Nothing: [`plain_verifier`] makes it.
    Nothing,
    /// The source store the task's evidence is in: [`evidence_verifier`].
    Evidence,
    /// The runtimes the task's code runs in: [`runtime_verifier`].
    Runtime,
    /// A judge model of another identity, which a run is given.
    Judge,
    /// What only a run has (other answers to the same task, a workspace to
    /// build in): no stage given tasks and an answer alone can grade by it.
    Run,
}

impl Needs {
    /// What is needed, in words: "which needs ...".
    #[must_use]
    pub fn what(self) -> &'static str {
        match self {
            Self::Nothing => "nothing",
            Self::Evidence => "the sources of its evidence",
            Self::Runtime => "its runtime",
            Self::Judge => "a judge",
            Self::Run => "what only a run has",
        }
    }
}

impl VerifierKind {
    /// What a verifier of this kind is made from.
    #[must_use]
    pub fn needs(self) -> Needs {
        match self {
            Self::Formal
            | Self::Stated
            | Self::Terms
            | Self::Speech
            | Self::FinalNumber
            | Self::LineCount => Needs::Nothing,
            Self::Quotation | Self::Grounding => Needs::Evidence,
            Self::Executable | Self::MutationValidated => Needs::Runtime,
            Self::Judged => Needs::Judge,
            Self::Consistency | Self::Workspace => Needs::Run,
        }
    }
}

/// The grounding check over the sources in `store`.
#[must_use]
pub fn grounding_verifier(store: SourceStore) -> GroundingVerifier {
    GroundingVerifier::new(
        producer(GROUNDING_PRODUCER, GROUNDING_VERSION),
        Box::new(StoredEvidence::new(store)),
        GroundingPolicy {
            max_ungrounded_names: GROUNDING_MAX_NAMES,
            min_quote_words: QUOTATION_MIN_WORDS,
        },
    )
}

/// The verifier `kind` names when it reads the task's evidence in its
/// source store: a quotation, or grounding; `None` otherwise.
#[must_use]
pub fn evidence_verifier(kind: VerifierKind, store: &SourceStore) -> Option<Box<dyn Verifier>> {
    Some(match kind {
        VerifierKind::Quotation => Box::new(QuotationVerifier::new(
            producer(QUOTATION_PRODUCER, QUOTATION_VERSION),
            Box::new(StoredEvidence::new(store.clone())),
            QuotationPolicy {
                min_words: QUOTATION_MIN_WORDS,
                min_reference_recall: QUOTATION_MIN_RECALL,
            },
        )),
        VerifierKind::Grounding => Box::new(grounding_verifier(store.clone())),
        _ => return None,
    })
}

/// The verifier `kind` names when it runs the answer's code in
/// `runtimes`: its checks, or its generated tests; `None` otherwise.
#[must_use]
pub fn runtime_verifier(
    kind: VerifierKind,
    runtimes: Vec<RuntimeEnvironment>,
) -> Option<Box<dyn Verifier>> {
    Some(match kind {
        VerifierKind::Executable => Box::new(ExecutableVerifier::new(runtimes)),
        VerifierKind::MutationValidated => Box::new(MutationValidatedVerifier::new(
            runtimes,
            MutationPolicy::default(),
        )),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use splinter_store::workspace::Workspace;
    use splinter_store::StateRoot;

    use super::*;

    /// Every verifier kind; the match makes a new one a compile error here.
    fn every_kind() -> Vec<VerifierKind> {
        let all = [
            VerifierKind::Formal,
            VerifierKind::Stated,
            VerifierKind::Terms,
            VerifierKind::Executable,
            VerifierKind::MutationValidated,
            VerifierKind::Workspace,
            VerifierKind::Consistency,
            VerifierKind::Judged,
            VerifierKind::Quotation,
            VerifierKind::Grounding,
            VerifierKind::Speech,
            VerifierKind::FinalNumber,
            VerifierKind::LineCount,
        ];
        for kind in all {
            match kind {
                VerifierKind::Formal
                | VerifierKind::Stated
                | VerifierKind::Terms
                | VerifierKind::Executable
                | VerifierKind::MutationValidated
                | VerifierKind::Workspace
                | VerifierKind::Consistency
                | VerifierKind::Judged
                | VerifierKind::Quotation
                | VerifierKind::Grounding
                | VerifierKind::Speech
                | VerifierKind::FinalNumber
                | VerifierKind::LineCount => {}
            }
        }
        all.to_vec()
    }

    #[test]
    fn each_kind_is_made_by_exactly_the_maker_its_needs_name() {
        let dir = tempfile::tempdir().unwrap();
        let store = SourceStore::new(&Workspace::at(&StateRoot::new(dir.path())));
        for kind in every_kind() {
            let made = [
                (Needs::Nothing, plain_verifier(kind).is_some()),
                (Needs::Evidence, evidence_verifier(kind, &store).is_some()),
                (Needs::Runtime, runtime_verifier(kind, Vec::new()).is_some()),
            ];
            for (needs, is_made) in made {
                assert_eq!(is_made, kind.needs() == needs, "{kind:?} by {needs:?}");
            }
        }
    }
}
