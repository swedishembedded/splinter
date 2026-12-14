// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment workbenches whose every question
// can be saved, shared and asked again, for its clients. If your team needs
// expertise in reviewable machine-learning experiments, you can procure our
// services by sending an email to info@swedishembedded.com.

//! `splinter query view`: the working directory's project's saved views
//! listed, shown, run through the query functions, or saved, as the SDK's
//! `query::views` does each. Text read from a run is printed with control
//! characters replaced.

use std::fmt::Write as _;
use std::path::PathBuf;

use serde::Serialize;
use splinter_sdk::project::Project;
use splinter_sdk::query::views::{self, SavedView, ViewKind, ViewResult, VIEW_SCHEMA};
use splinter_sdk::query::Page;
use splinter_sdk::{Config, Error};

use crate::cli::{ViewCommand, ViewKindArg, ViewSaveArgs};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// `text` on one line with control characters replaced.
fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// Runs one `query view` verb in the working directory's project.
pub fn view(config: &Config, format: Format, command: ViewCommand) -> Result<Exit, Error> {
    let project = &config.working_dir;
    match command {
        ViewCommand::List => {
            let listed = views::list(project).map_err(refused)?;
            emit(
                format,
                &Listed(
                    listed
                        .into_iter()
                        .map(|e| ListedView {
                            name: e.name,
                            path: e.path,
                            view: e.view.as_ref().ok().cloned(),
                            error: e.view.err(),
                        })
                        .collect(),
                ),
            );
        }
        ViewCommand::Show { name } => {
            emit(
                format,
                &Shown(views::load(project, &name).map_err(refused)?),
            );
        }
        ViewCommand::Run { name, page } => {
            let view = views::load(project, &name).map_err(refused)?;
            let roots: Vec<PathBuf> = Project::load(project)
                .map_err(refused)?
                .runs
                .into_iter()
                .filter(|root| root.is_dir())
                .collect();
            let page = Page::numbered(page.page, page.page_size).map_err(refused)?;
            let result =
                views::run(&view, project, &roots, &config.jobs.owner, page).map_err(refused)?;
            emit(format, &Rows(result));
        }
        ViewCommand::Save(args) => {
            let view = saved(*args);
            let path = views::save(project, &view).map_err(refused)?;
            emit(format, &Saved { path, view });
        }
    }
    Ok(Exit::Ok)
}

fn saved(args: ViewSaveArgs) -> SavedView {
    SavedView {
        schema: VIEW_SCHEMA.to_owned(),
        name: args.name,
        kind: match args.kind {
            ViewKindArg::Trials => ViewKind::Trials,
            ViewKindArg::Records => ViewKind::Records,
            ViewKindArg::Stages => ViewKind::Stages,
        },
        runs: args.runs,
        recipe: args.recipe,
        stage: args.stage,
        dataset: args.dataset,
        validation: args.validation,
        filter: args.filter,
        sort: args.sort,
        columns: args.columns,
    }
}

#[derive(Serialize)]
struct ListedView {
    name: String,
    path: PathBuf,
    view: Option<SavedView>,
    error: Option<String>,
}

#[derive(Serialize)]
#[serde(transparent)]
struct Listed(Vec<ListedView>);

impl Report for Listed {
    fn human(&self) -> String {
        if self.0.is_empty() {
            return format!("no saved views ({})\n", views::VIEWS_DIR);
        }
        let mut out = String::new();
        for entry in &self.0 {
            let _ = match (&entry.view, &entry.error) {
                (Some(view), _) => writeln!(
                    out,
                    "{:<24} {}",
                    entry.name,
                    crate::output::word(&view.kind)
                ),
                (None, Some(why)) => writeln!(out, "{:<24} does not load: {}", entry.name, why),
                (None, None) => writeln!(out, "{}", entry.name),
            };
        }
        out
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Shown(SavedView);

impl Report for Shown {
    fn human(&self) -> String {
        serde_yaml::to_string(&self.0).unwrap_or_default()
    }
}

#[derive(Serialize)]
struct Saved {
    path: PathBuf,
    view: SavedView,
}

impl Report for Saved {
    fn human(&self) -> String {
        format!("saved {}\n", self.path.display())
    }
}

#[derive(Serialize)]
#[serde(transparent)]
struct Rows(ViewResult);

impl Report for Rows {
    fn human(&self) -> String {
        let rows = &self.0.rows;
        let mut out = self.0.columns.join("\t") + "\n";
        for row in &rows.items {
            let cells: Vec<String> = row
                .cells
                .iter()
                .map(|cell| match cell {
                    serde_json::Value::Null => "-".to_owned(),
                    serde_json::Value::String(text) => clean(text),
                    other => clean(&other.to_string()),
                })
                .collect();
            out += &cells.join("\t");
            out.push('\n');
        }
        let shown = rows.items.len() as u64;
        let first = if shown == 0 { 0 } else { rows.offset + 1 };
        let _ = write!(out, "{first}-{} of {}", rows.offset + shown, rows.total);
        if let Some(next) = rows.next {
            let _ = write!(out, " (next page from {})", next + 1);
        }
        out.push('\n');
        out
    }
}
