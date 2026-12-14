// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces for training pipelines
// that stay responsive over a stalled SSH session, for its clients. If your
// team needs expertise in terminal user interfaces for research
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The terminal workbench: the state `splinter-app` holds, drawn on a
//! terminal.
//!
//! This crate owns:
//!
//! - **drawing** ([`render`]): a frame from the state and the model, every
//!   pane drawn by viewport from the projections the reducer pages over,
//!   with the frame's [`hits::HitMap`] of what was drawn where; every glyph
//!   outside ASCII is in [`glyphs`], every style in [`theme`];
//! - **the mouse** ([`mouse`]): raw events resolved against the last frame's
//!   hit map into clicks, double clicks, right clicks, the wheel and
//!   splitter drags;
//! - **the terminal** ([`terminal`]): raw mode, the alternate screen, an
//!   input thread and a writer thread, restored on exit, panic and Ctrl+Z;
//! - **the event loop** ([`event_loop`]) and the **readers** it runs for the
//!   views on screen ([`readers`]).
//!
//! [`run`] opens it; the `splinter tui` command is its only caller.

#![warn(missing_docs)]

pub mod controls;
pub mod event_loop;
pub mod glyphs;
pub mod hits;
pub mod mouse;
pub mod readers;
pub mod render;
pub mod terminal;
pub mod theme;

use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;

use splinter_app::control::{ProjectControl, SdkControl};
use splinter_app::demo;
use splinter_app::read::{ProjectServices, ProjectSource, RunDirectories};

pub use hits::HitMap;
pub use render::render;
/// What the workbench asks of the project and hears back, for a caller
/// that drives its actions without a terminal (its acceptance tests).
pub use splinter_app::control;
pub use splinter_app::control::Machine;
pub use splinter_app::read::SdkServices;

/// How the workbench is opened.
#[derive(Clone)]
pub struct Options {
    /// The project: the directory whose runs are listed.
    pub project: PathBuf,
    /// One run to open instead of the project's.
    pub run: Option<PathBuf>,
    /// Whether the mouse is used.
    pub mouse: bool,
    /// Whether actions that change the project are refused.
    pub read_only: bool,
    /// Open the demo project instead, built for the session.
    pub demo: bool,
    /// What answers the project's status and jobs; the demo brings its own.
    pub services: Option<Arc<dyn ProjectServices>>,
    /// The seed of the observations' bootstrap intervals; one is drawn and
    /// printed when none is given.
    pub seed: Option<u64>,
    /// This host's name, as its controllers give it: a run whose controller
    /// runs here is read from its database, one whose controller runs
    /// elsewhere through its status endpoint or from its files.
    pub host: String,
    /// How the workbench acts on the project; without it every action is
    /// refused, as in a read-only session.
    pub control: Option<Machine>,
}

/// Opens the workbench on this terminal until it is quit.
///
/// # Errors
/// Standard output is not a terminal, the run or the demo cannot be opened,
/// or the terminal fails.
pub fn run(options: &Options) -> Result<(), String> {
    if !std::io::stdout().is_terminal() {
        return Err(
            "the workbench draws on a terminal, and standard output is not one; \
                    `splinter status RUN` prints a run's stages"
                .into(),
        );
    }
    // Held for the session: the demo is removed when it ends.
    let mut kept = None;
    let mut demo_root = None;
    let (directories, services) = if options.demo {
        let dir = tempfile::Builder::new()
            .prefix("splinter-demo-")
            .tempdir()
            .map_err(|e| format!("a directory for the demo project: {e}"))?;
        eprintln!(
            "splinter tui: building the demo project in {}",
            dir.path().display()
        );
        let project = demo::build(dir.path())?;
        let services = demo::services(&project.root)?;
        demo_root = Some(project.root.clone());
        kept = Some(dir);
        (RunDirectories::discover(&project.root), Some(services))
    } else if let Some(run) = &options.run {
        (
            RunDirectories::single(run)?.on_host(&options.host),
            options.services.clone(),
        )
    } else {
        (
            RunDirectories::discover(&options.project).on_host(&options.host),
            options.services.clone(),
        )
    };
    let directories = match options.seed {
        Some(seed) => directories.with_seed(seed),
        None => {
            let seed = directories.seed();
            eprintln!(
                "splinter tui: evaluation intervals are drawn with seed {seed} \
                 (pass --seed {seed} to reproduce)"
            );
            directories
        }
    };
    // Comparisons the workbench asks for draw their intervals with the
    // seed the views' intervals are drawn with.
    let seed = directories.seed();
    let control: Option<Arc<dyn ProjectControl>> = match (&options.control, demo_root) {
        (Some(c), Some(root)) => Some(demo::control(
            &root,
            c.splinter.runtime().config(),
            c.controller.as_ref(),
            seed,
        )?),
        (Some(c), None) => Some(Arc::new(
            SdkControl::new(Arc::clone(&c.splinter), c.controller.clone()).with_seed(seed),
        )),
        (None, _) => None,
    };
    let source: Arc<dyn ProjectSource> = Arc::new(match services {
        Some(services) => directories.with_services(services),
        None => directories,
    });
    let result = event_loop::run(source, control, options.mouse, options.read_only)
        .map_err(|e| format!("the terminal failed: {e}"));
    drop(kept);
    result
}
