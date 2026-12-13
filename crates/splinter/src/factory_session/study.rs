// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements controlled learning experiments whose arms
// and seeds share every product they can, for its clients. If your team
// needs expertise in reproducible model-training studies, you can procure
// our services by sending an email to info@swedishembedded.com.

//! `study plan` and `study run`: a study's cells listed and checked, or run
//! one after another into the study's directory, each forked from the cells
//! (and the runs the study names under `reuse`) already there.

use std::path::{Path, PathBuf};

use serde::Serialize;
use splinter_sdk::factory::bindings::Bindings;
use splinter_sdk::factory::resolution::Resolved;
use splinter_sdk::factory::resolve_text;
use splinter_sdk::factory::run;
use splinter_sdk::factory::study::{Cell, Study};
use splinter_sdk::{Config, Error};

use super::{bound, execute, report_fork};
use crate::cli::StudyCommand;
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// `study ...`.
pub fn study(config: &Config, format: Format, command: StudyCommand) -> Result<Exit, Error> {
    match command {
        StudyCommand::Plan {
            study,
            cell: Some(cell),
            expanded: true,
            bindings,
        } => plan_cell(config, format, &study, &cell, &bound(config, &bindings)?),
        StudyCommand::Plan {
            study, bindings, ..
        } => plan(config, format, &study, &bound(config, &bindings)?),
        StudyCommand::Run {
            study,
            out,
            cell,
            bindings,
        } => run_cells(
            config,
            format,
            &study,
            &out,
            &cell,
            &bound(config, &bindings)?,
        ),
    }
}

/// `cell`'s recipe, already bound, resolved with the host paths the command
/// line bound to its inputs.
fn resolve_cell(config: &Config, cell: &Cell, bindings: &Bindings) -> Result<Resolved, String> {
    resolve_text(
        config,
        &config.working_dir,
        &cell.recipe_text,
        &bindings.bound_inputs(),
    )
    .map_err(|e| e.to_string())
}

/// The study at `path` and its cells.
fn cells_of(
    config: &Config,
    path: &Path,
    bindings: &Bindings,
) -> Result<(Study, Vec<Cell>), Error> {
    let file = config.working_dir.join(path);
    let text =
        std::fs::read_to_string(&file).map_err(|e| refused(format!("{}: {e}", file.display())))?;
    let study = Study::parse(&text).map_err(refused)?;
    let repository = &config.working_dir;
    let load = |relative: &str| {
        std::fs::read_to_string(repository.join(relative)).map_err(|e| format!("{relative}: {e}"))
    };
    let cells = study.cells(&load, bindings).map_err(refused)?;
    Ok((study, cells))
}

/// What `study plan` shows.
#[derive(Serialize)]
struct StudyPlan {
    study: String,
    recipe: String,
    cells: Vec<PlannedCell>,
}

/// One cell as `study plan` shows it.
#[derive(Serialize)]
struct PlannedCell {
    name: String,
    params: serde_json::Value,
    stages: usize,
}

impl Report for StudyPlan {
    fn human(&self) -> String {
        let mut out = format!(
            "{}: {} cells of {}\n",
            self.study,
            self.cells.len(),
            self.recipe
        );
        for cell in &self.cells {
            out.push_str(&format!(
                "  {:<16} {} stages  {}\n",
                cell.name, cell.stages, cell.params
            ));
        }
        out
    }
}

/// `study plan`: every cell's recipe resolved, every problem of every cell
/// reported before any is shown as valid.
fn plan(config: &Config, format: Format, path: &Path, bindings: &Bindings) -> Result<Exit, Error> {
    let (study, cells) = cells_of(config, path, bindings)?;
    let mut planned = Vec::new();
    let mut problems = Vec::new();
    for cell in cells {
        match resolve_cell(config, &cell, bindings) {
            Ok(resolved) => planned.push(PlannedCell {
                name: cell.name,
                params: cell.params,
                stages: resolved.plan.stages.len(),
            }),
            Err(e) => problems.push(format!("cell {}: {e}", cell.name)),
        }
    }
    if !problems.is_empty() {
        return Err(refused(problems.join("\n")));
    }
    emit(
        format,
        &StudyPlan {
            study: study.name,
            recipe: study.recipe,
            cells: planned,
        },
    );
    Ok(Exit::Ok)
}

/// `study plan --expanded --cell CELL`: that cell's compiled stages.
fn plan_cell(
    config: &Config,
    format: Format,
    path: &Path,
    name: &str,
    bindings: &Bindings,
) -> Result<Exit, Error> {
    let (_, cells) = cells_of(config, path, bindings)?;
    let cell = cells
        .iter()
        .find(|c| c.name == name)
        .ok_or_else(|| refused(no_cell(name, &cells)))?;
    let resolved =
        resolve_cell(config, cell, bindings).map_err(|e| refused(format!("cell {name}: {e}")))?;
    super::plan::emit_expanded(format, &resolved);
    Ok(Exit::Ok)
}

/// Why `name` is refused: the study has no such cell.
fn no_cell(name: &str, cells: &[Cell]) -> String {
    let names: Vec<&str> = cells.iter().map(|c| c.name.as_str()).collect();
    format!(
        "the study has no cell {name}; its cells: {}",
        names.join(", ")
    )
}

/// `study run`: the cells named (every cell when none is) run in the
/// study's order, each into `out/CELL` and forked first from the study's
/// `reuse` runs and every cell run before it.
fn run_cells(
    config: &Config,
    format: Format,
    path: &Path,
    out: &Path,
    only: &[String],
    bindings: &Bindings,
) -> Result<Exit, Error> {
    let (study, cells) = cells_of(config, path, bindings)?;
    if let Some(unknown) = only.iter().find(|n| !cells.iter().any(|c| &c.name == *n)) {
        return Err(refused(no_cell(unknown, &cells)));
    }
    let mut sources: Vec<PathBuf> = study
        .reuse
        .iter()
        .map(|r| config.working_dir.join(r))
        .collect();
    for cell in cells {
        let dir = out.join(&cell.name);
        if only.is_empty() || only.contains(&cell.name) {
            let resolved = resolve_cell(config, &cell, bindings)
                .map_err(|e| refused(format!("cell {}: {e}", cell.name)))?;
            let ran: Vec<&Path> = sources
                .iter()
                .map(PathBuf::as_path)
                .filter(|s| run::is_run(s))
                .collect();
            if !ran.is_empty() {
                let forked = run::fork_from(&ran, &dir).map_err(refused)?;
                report_fork(&forked, &ran);
            }
            eprintln!("cell {}", cell.name);
            if execute(config, format, &resolved, &dir)? != Exit::Ok {
                return Ok(Exit::Failed);
            }
        }
        sources.push(dir);
    }
    Ok(Exit::Ok)
}
