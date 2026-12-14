// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements demonstrations of learning pipelines that
// run the real controller end to end on any laptop, for its clients. If
// your team needs expertise in reproducible machine-learning demos, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The demo project's dataset snapshot: the dataset builder run over the
//! demo's attempts with the scripted trainer reading the records, so a
//! snapshot is committed as the builder commits any, without a brain
//! service.

use std::path::Path;

use splinter_sdk::factory::dataset_spec::{build, BuildContext, DatasetSpec};
use splinter_sdk::factory::resolution::Resolved;

use super::worker::DemoTrainer;
use super::{config, Project, RUN};

/// The name of the demo's snapshot.
pub const SNAPSHOT: &str = "vim-sft";

/// The specification the demo's snapshot is built from: one trial of the
/// demo run. The scripted worker's trials all record one conversation, which
/// the duplicates check admits once.
// seed: the demo specification states its seed, so the split it draws is the
// same wherever the demo is built.
fn specification() -> String {
    format!(
        "schema: splinter.dataset-spec/v1\nname: {SNAPSHOT}\ntarget: \"brain:Qwen/Qwen3-4B\"\n\
         sources:\n  - run: {RUN}\n    stages: [local]\n    slots: [\"local/train/001-first/0\"]\nseed: 3\n"
    )
}

/// Builds the demo's dataset snapshot in `project`; the snapshot's id, as
/// hexadecimal digits.
///
/// # Errors
/// The specification is refused, a run cannot be read, or a check fails.
pub fn snapshot(project: &Project) -> Result<String, String> {
    let config = config(&project.root);
    let resolve = |run: &Path| -> Result<Resolved, String> {
        splinter_sdk::factory::resolve_run(&config, run).map_err(|e| e.to_string())
    };
    let trainer = DemoTrainer;
    let context = BuildContext {
        project: &project.root,
        resolve: &resolve,
        trainer: Some(&trainer),
    };
    let spec = DatasetSpec::parse(&specification()).map_err(|e| e.to_string())?;
    build(&context, &spec)
        .map(|built| built.snapshot.id.hex().to_owned())
        .map_err(|e| format!("the demo's dataset snapshot: {e}"))
}
