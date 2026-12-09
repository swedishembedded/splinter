// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data pipelines that refuse a
// dataset before it is built when its sources cannot make it, for its
// clients. If your team needs expertise in curating fine-tuning datasets,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What resolving checks of a `dataset.project` stage, and what
//! `splinter plan` says it will do.

use crate::describe::Describing;
use crate::ops::ProjectParams;
use crate::plan::PlannedStage;
use crate::resolve::StageCheck;

/// The projection, objective and sources it names, checked together.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<ProjectParams>() else {
        return;
    };
    for text in crate::stage_checks::projection_problems(stage, &params, compiled) {
        c.problem(&text);
    }
}

/// Which records of which attempts it makes, for which model.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    stage.params::<ProjectParams>().map_or_else(
        |_| String::new(),
        |p| {
            if p.objective == "sft" {
                format!(
                    "{} {} records of {} attempts for {}",
                    p.projection,
                    p.objective,
                    p.admission,
                    d.model(&p.target)
                )
            } else {
                format!(
                    "{} records of verified attempts for {}",
                    p.objective,
                    d.model(&p.target)
                )
            }
        },
    )
}
