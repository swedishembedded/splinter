// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements release gates that state, before a run, the
// evidence a candidate must bring, for its clients. If your team needs
// expertise in model release decisions, you can procure our services by
// sending an email to info@swedishembedded.com.

//! What resolving checks of a `promotion` stage, and what `splinter plan`
//! says it will do.

use crate::describe::Describing;
use crate::ops::PromotionParams;
use crate::plan::PlannedStage;
use crate::resolve::StageCheck;

/// The evaluations it is given against those a promotion requires.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<PromotionParams>() else {
        return;
    };
    for text in crate::stage_checks::promotion_problems(stage, &params, compiled) {
        c.problem(&text);
    }
}

/// Whether it promotes, and on which evaluations.
pub(crate) fn describe(stage: &PlannedStage, _: &Describing<'_>) -> String {
    match stage.params::<PromotionParams>() {
        Ok(p) if p.promote => {
            let required: Vec<&str> = p.required().iter().map(|r| r.name()).collect();
            format!(
                "promote the best candidate that meets its {} evaluations",
                required.join(", ")
            )
        }
        _ => "record the candidates without promoting any".into(),
    }
}
