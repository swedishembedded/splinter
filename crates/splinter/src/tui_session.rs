// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches for learning pipelines,
// for its clients. If your team needs expertise in research tooling on the
// command line, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter tui`: the terminal workbench over the project in the working
//! directory, one run, or the demo project.

use std::sync::Arc;

use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Error, Splinter};
use splinter_tui::{Machine, SdkServices};

use crate::cli::TuiArgs;
use crate::exit::Exit;

/// Opens the workbench until it is quit, the project's status and jobs
/// read through `splinter` and its actions performed through it, a run's
/// controller started as a detached job as `controller` says.
///
/// # Errors
/// Standard output is not a terminal, the run cannot be opened, or the
/// terminal fails.
pub fn tui(
    splinter: Arc<Splinter>,
    controller: Option<ControllerCommand>,
    args: &TuiArgs,
) -> Result<Exit, Error> {
    let project = splinter.runtime().config().working_dir.clone();
    let host = splinter.runtime().config().jobs.owner.clone();
    let control = Some(Machine {
        splinter: Arc::clone(&splinter),
        controller,
    });
    let options = splinter_tui::Options {
        services: Some(Arc::new(SdkServices::new(splinter, project.clone()))),
        control,
        project,
        run: args.run.clone(),
        mouse: !args.no_mouse,
        read_only: args.read_only,
        demo: args.demo,
        seed: args.seed,
        host,
    };
    splinter_tui::run(&options).map_err(Error::Refused)?;
    Ok(Exit::Ok)
}
