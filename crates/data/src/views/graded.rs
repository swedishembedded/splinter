// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! What a graded view reads of an experience: the decision its verdicts add
//! up to, counted only at a minimum strength, and the turn the student is
//! shown of its task under a strip policy. The views that take exactly
//! these two options (sft-final, critic, verifier, decision, outcome,
//! retrieval) hold one [`Graded`] and apply its rules, so a decision too weak
//! or a student turn is judged the same way by each.

use splinter_core::annotation::Strength;
use splinter_store::decision::Decision;

use crate::render::student_turn;
use crate::{require_pass, Entry, Exclusion, Projection, Strip, View};

/// The weakest decision a graded view counts, and what its student is shown.
#[derive(Clone, Debug)]
pub(crate) struct Graded {
    min_strength: Strength,
    strip: Strip,
}

impl Graded {
    /// Decisions at `min_strength` or stronger, the student shown only the
    /// instruction ([`Strip::default`]).
    pub(crate) fn at_least(min_strength: Strength) -> Self {
        Self {
            min_strength,
            strip: Strip::default(),
        }
    }

    /// The same, the student shown what `strip` keeps.
    pub(crate) fn with_strip(self, strip: Strip) -> Self {
        Self { strip, ..self }
    }

    /// The strip policy the student is shown the task under.
    pub(crate) fn strip(&self) -> &Strip {
        &self.strip
    }

    /// `entry` decided pass at the minimum strength or stronger.
    pub(crate) fn passed(&self, entry: &Entry) -> Result<(), Exclusion> {
        require_pass(entry, self.min_strength)
    }

    /// The decision `entry`'s verdicts add up to, either way, when it is at
    /// the minimum strength ([`Exclusion::TooWeak`] when weaker, `undecided`
    /// when there is none).
    pub(crate) fn decided(
        &self,
        entry: &Entry,
        undecided: Exclusion,
    ) -> Result<Decision, Exclusion> {
        let decision = entry.decision().ok_or(undecided)?;
        if decision.strength < self.min_strength {
            return Err(Exclusion::TooWeak);
        }
        Ok(decision)
    }

    /// The turn the student is shown of `entry`'s task.
    pub(crate) fn student_turn(&self, entry: &Entry) -> Result<String, Exclusion> {
        student_turn(entry, &self.strip)
    }

    /// The empty projection of `view`, recording the strip and strength.
    pub(crate) fn projection(&self, view: &dyn View) -> Projection {
        view.projection(Some(self.strip.clone()), Some(self.min_strength))
    }
}
