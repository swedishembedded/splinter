// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches for learning pipelines,
// for its clients. If your team needs expertise in research tooling on the
// command line, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter tui`: the terminal workbench over the project in the working
//! directory, one run, or the demo project.

use splinter_sdk::Error;

use crate::cli::TuiArgs;
use crate::exit::Exit;

/// Opens the workbench until it is quit.
///
/// # Errors
/// Standard output is not a terminal, the run cannot be opened, or the
/// terminal fails.
pub fn tui(args: &TuiArgs) -> Result<Exit, Error> {
    let project = std::env::current_dir()
        .map_err(|e| Error::Refused(format!("the working directory: {e}")))?;
    let options = splinter_tui::Options {
        project,
        run: args.run.clone(),
        mouse: !args.no_mouse,
        read_only: args.read_only,
        demo: args.demo,
    };
    splinter_tui::run(&options).map_err(Error::Refused)?;
    Ok(Exit::Ok)
}
