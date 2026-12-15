// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data and learning pipelines built from typed,
// reusable operations instead of one-off scripts, for its clients. If your
// team needs expertise in reproducible machine-learning data factories, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Every operation Splinter ships, registered: the one list a recipe's
//! `uses:` is checked against. The operations the controller runs itself
//! state their contracts in [`crate::ops`]; each other one is computed by
//! its own module's [`crate::execute::Execute`]. Nothing below the
//! controller and the resolver reads this list, so an operation module
//! depends on the vocabulary it uses, never on every other operation.

use crate::registry::Registry;

/// Every built-in operation.
#[must_use]
pub fn registry() -> Registry {
    crate::ops::register(
        Registry::default()
            .with(crate::agent_op::Agent)
            .with(crate::floor_op::Floor)
            .with(crate::model_job::ModelJob::Fit)
            .with(crate::model_job::ModelJob::Assess)
            .with(crate::vision_ops::Pack)
            .with(crate::vision_ops::Score)
            .with(crate::vision_ops::Merge)
            .with(crate::select_op::Select)
            .with(crate::failures_op::Failures)
            .with(crate::corrections_op::Corrections)
            .with(crate::curriculum_op::Select)
            .with(crate::practice_forward::Propose)
            .with(crate::practice_ops::Reproduce)
            .with(crate::practice_ops::Describe)
            .with(crate::practice_ops::Final)
            .with(crate::rlvr_op::Rlvr)
            .with(crate::run::online::Online)
            .with(crate::harness_op::HarnessOp)
            .with(crate::source_ops::Prepare)
            .with(crate::source_ops::Split)
            .with(crate::collection_ops::Flatten)
            .with(crate::collection_ops::Split)
            .with(crate::collection_ops::Anchor)
            .with(crate::run::eval_answers::Paired)
            .with(crate::knowledge_ops::Ingest)
            .with(crate::session_sections::Sessions)
            .with(crate::knowledge_ops::Admit)
            .with(crate::knowledge_ops::Query)
            .with(crate::task_ops::Generate)
            .with(crate::task_ops::Answer)
            .with(crate::task_ops::Gradable)
            .with(crate::judge_ops::Calibrate)
            .with(crate::curation_ops::CurationOp::Grade)
            .with(crate::curation_ops::CurationOp::Propose)
            .with(crate::counterfactual_ops::CounterfactualOp::Propose)
            .with(crate::counterfactual_ops::CounterfactualOp::Apply)
            .with(crate::export_op::Export)
            .with(crate::env_ops::Build)
            .with(crate::env_ops::Qualify),
    )
}
