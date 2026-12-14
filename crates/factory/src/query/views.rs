// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment workbenches whose every question
// can be saved, shared and asked again, for its clients. If your team needs
// expertise in reviewable machine-learning experiments, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Saved views: a named query kept in a project as YAML, under `views/`,
//! one file per view named after it.
//!
//! ```yaml
//! schema: splinter.view/v1
//! name: failures                 # the file is views/failures.yaml
//! kind: trials                   # trials, records or stages
//! runs: [runs/vim-g1]            # run directories in the project; all under its run roots when absent
//! recipe: vim-mastery            # only runs of this recipe
//! stage: local                   # trials: the attempt stage (or arm)
//! filter: grade=failed duration>5m   # trials: the trial filter grammar
//! sort: [-duration, slot]        # columns, `-` for descending
//! columns: [run, slot, grade, duration, tokens]
//! ```
//!
//! A records view names its `dataset` (and `validation: true` for that
//! split) instead of a stage. A view runs through the same functions a
//! script calls ([`super::trials`], [`super::records`], [`super::stages`]),
//! run by run, in the order the runs are found; sorting holds every
//! matching row, then pages them. A value that was not recorded is `null`
//! and sorts last in either direction: unmeasured is not 0.
//!
//! A view is saved whole or not at all: checked first, then written beside
//! its place and renamed over it.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    records, stages, trials, Page, Paged, Pager, QueryError, Record, Split, StageRow, TrialFilter,
    TrialRow, MAX_PAGE_SIZE,
};

/// The schema every saved view names.
pub const VIEW_SCHEMA: &str = "splinter.view/v1";
/// Where a project keeps its saved views.
pub const VIEWS_DIR: &str = "views";
/// The longest name a view may have.
pub const MAX_NAME_CHARS: usize = 64;

/// What a view lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    /// An attempt stage's trials, under a filter.
    Trials,
    /// A dataset's records.
    Records,
    /// A run's stages.
    Stages,
}

impl ViewKind {
    /// The columns a view of this kind may show and sort by, the default
    /// ones first.
    #[must_use]
    pub fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Trials => &[
                "run", "slot", "grade", "duration", "tokens", "model", "stage", "task", "attempt",
                "status", "guided",
            ],
            Self::Records => &[
                "run",
                "line",
                "slot",
                "task",
                "supervised",
                "dataset",
                "split",
                "pass",
            ],
            Self::Stages => &[
                "run",
                "key",
                "operation",
                "state",
                "origin",
                "started",
                "finished",
                "product",
            ],
        }
    }

    /// How many of [`Self::columns`] a view shows when it names none.
    fn defaults(self) -> usize {
        match self {
            Self::Trials => 6,
            Self::Records => 5,
            Self::Stages => 5,
        }
    }
}

/// A saved view as written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedView {
    /// Always [`VIEW_SCHEMA`].
    pub schema: String,
    /// Its name, which is its file's.
    pub name: String,
    /// What it lists.
    pub kind: ViewKind,
    /// The run directories it reads, relative to the project; every run
    /// under the project's run roots when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<String>,
    /// Only runs of this recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// A trials view's attempt stage (or evaluation arm).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// A records view's dataset stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    /// A records view of the validation records.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub validation: bool,
    /// A trials view's filter, in the trial filter grammar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<String>,
    /// The columns it sorts by, in order, each `-` prefixed for descending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sort: Vec<String>,
    /// The columns it shows; the kind's defaults when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columns: Vec<String>,
}

/// Why a view is refused.
#[derive(Debug, thiserror::Error)]
pub enum ViewError {
    /// It does not read, or is not a valid view.
    #[error("{0}")]
    Invalid(String),
    /// The project has no view of that name.
    #[error("the project has no view {0} ({VIEWS_DIR}/{0}.yaml)")]
    NotFound(String),
    /// A file could not be read or written.
    #[error("{path}: {reason}")]
    Io {
        /// The file.
        path: PathBuf,
        /// Why.
        reason: String,
    },
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> ViewError + '_ {
    move |e| ViewError::Io {
        path: path.to_path_buf(),
        reason: e.to_string(),
    }
}

/// Whether `name` may name a view: letters, digits, `.`, `_` and `-`, not
/// starting with `.`, at most [`MAX_NAME_CHARS`].
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= MAX_NAME_CHARS
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

impl SavedView {
    /// `text` as a view, checked ([`Self::validate`]).
    ///
    /// # Errors
    /// Not YAML of a view, or not a valid one.
    pub fn parse(text: &str) -> Result<Self, ViewError> {
        let view: Self =
            serde_yaml::from_str(text).map_err(|e| ViewError::Invalid(e.to_string()))?;
        view.validate()?;
        Ok(view)
    }

    /// Every problem of the view at once: its schema and name, a run path
    /// that is not inside the project, what its kind needs and refuses, a
    /// filter that does not parse, a column the kind has not.
    ///
    /// # Errors
    /// [`ViewError::Invalid`] naming each problem.
    pub fn validate(&self) -> Result<(), ViewError> {
        let mut problems = Vec::new();
        if self.schema != VIEW_SCHEMA {
            problems.push(format!(
                "this is a {} file, not a view ({VIEW_SCHEMA})",
                self.schema
            ));
        }
        if !valid_name(&self.name) {
            problems.push(format!(
                "{:?} is not a view name: letters, digits, `.`, `_` and `-`, not starting with `.`",
                self.name
            ));
        }
        for run in &self.runs {
            let inside = !run.is_empty()
                && Path::new(run)
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_)));
            if !inside {
                problems.push(format!(
                    "run {run:?} is not a path inside the project: relative, without `..`"
                ));
            }
        }
        match self.kind {
            ViewKind::Trials if self.stage.is_none() => {
                problems.push("a trials view names its `stage`".into());
            }
            ViewKind::Records if self.dataset.is_none() => {
                problems.push("a records view names its `dataset`".into());
            }
            _ => {}
        }
        if self.kind != ViewKind::Trials {
            for (field, set) in [
                ("stage", self.stage.is_some()),
                ("filter", self.filter.is_some()),
            ] {
                if set {
                    problems.push(format!("only a trials view takes `{field}`"));
                }
            }
        }
        if self.kind != ViewKind::Records && (self.dataset.is_some() || self.validation) {
            problems.push("only a records view takes `dataset` and `validation`".into());
        }
        if let Some(filter) = &self.filter {
            if let Err(e) = filter.parse::<TrialFilter>() {
                problems.push(e.to_string());
            }
        }
        let known = self.kind.columns();
        let sorted = self.sort.iter().map(|s| s.strip_prefix('-').unwrap_or(s));
        for column in self.columns.iter().map(String::as_str).chain(sorted) {
            if !known.contains(&column) {
                problems.push(format!(
                    "{column:?} is not a column of a {} view ({})",
                    serde_json::to_value(self.kind)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default(),
                    known.join(", ")
                ));
            }
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(ViewError::Invalid(problems.join("; ")))
        }
    }

    /// The columns it shows.
    #[must_use]
    pub fn shown_columns(&self) -> Vec<String> {
        if self.columns.is_empty() {
            let kind = self.kind;
            kind.columns()[..kind.defaults()]
                .iter()
                .map(|c| (*c).to_owned())
                .collect()
        } else {
            self.columns.clone()
        }
    }
}

fn path_of(project: &Path, name: &str) -> PathBuf {
    project.join(VIEWS_DIR).join(format!("{name}.yaml"))
}

/// The view `name` of the project at `project`, checked, its name its
/// file's.
///
/// # Errors
/// No such view, or one that does not read or is not valid.
pub fn load(project: &Path, name: &str) -> Result<SavedView, ViewError> {
    if !valid_name(name) {
        return Err(ViewError::Invalid(format!("{name:?} is not a view name")));
    }
    let path = path_of(project, name);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ViewError::NotFound(name.to_owned()))
        }
        Err(e) => return Err(io(&path)(e)),
    };
    let view = SavedView::parse(&text)
        .map_err(|e| ViewError::Invalid(format!("{}: {e}", path.display())))?;
    if view.name != name {
        return Err(ViewError::Invalid(format!(
            "{} names the view {:?}, not {name:?}",
            path.display(),
            view.name
        )));
    }
    Ok(view)
}

/// One file of a project's `views/`.
#[derive(Debug)]
pub struct ViewEntry {
    /// Its name (the file's stem).
    pub name: String,
    /// The file.
    pub path: PathBuf,
    /// The view, or why it does not load.
    pub view: Result<SavedView, String>,
}

/// Every view of the project at `project`, by name, each loaded or with
/// why it does not load; none when the project has no `views/`.
///
/// # Errors
/// `views/` cannot be read.
pub fn list(project: &Path) -> Result<Vec<ViewEntry>, ViewError> {
    let dir = project.join(VIEWS_DIR);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io(&dir)(e)),
    };
    let mut out: Vec<ViewEntry> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let path = e.path();
            let name = path
                .file_name()?
                .to_str()?
                .strip_suffix(".yaml")?
                .to_owned();
            valid_name(&name).then_some((name, path))
        })
        .map(|(name, path)| ViewEntry {
            view: load(project, &name).map_err(|e| e.to_string()),
            name,
            path,
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Saves `view` into the project at `project` as `views/NAME.yaml`, whole
/// or not at all, replacing a view of that name; returns the file.
///
/// # Errors
/// The view is not valid, or it cannot be written.
pub fn save(project: &Path, view: &SavedView) -> Result<PathBuf, ViewError> {
    view.validate()?;
    let path = path_of(project, &view.name);
    let dir = project.join(VIEWS_DIR);
    std::fs::create_dir_all(&dir).map_err(io(&dir))?;
    let text = serde_yaml::to_string(view).map_err(|e| ViewError::Invalid(e.to_string()))?;
    let staging = dir.join(format!(".{}.yaml.{}", view.name, std::process::id()));
    let written = std::fs::write(&staging, text)
        .and_then(|()| std::fs::File::open(&staging)?.sync_all())
        .and_then(|()| std::fs::rename(&staging, &path));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&staging);
        return Err(io(&path)(e));
    }
    Ok(path)
}

/// One row a view lists.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ViewItem {
    /// A trial, as [`super::trials`] returns it.
    Trial(Box<TrialRow>),
    /// A record, as [`super::records`] returns it.
    Record(Box<Record>),
    /// A stage, as [`super::stages`] returns it.
    Stage(Box<StageRow>),
}

/// One row of a view's result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewRow {
    /// The run it is of.
    pub run: PathBuf,
    /// Its cells, in the order of the result's columns (`null` where the
    /// value was not recorded).
    pub cells: Vec<Value>,
    /// The item itself.
    pub item: ViewItem,
}

/// What a view lists.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewResult {
    /// The view.
    pub view: SavedView,
    /// The columns of every row's cells.
    pub columns: Vec<String>,
    /// The rows, by page.
    pub rows: Paged<ViewRow>,
}

fn cell(run: &Path, item: &ViewItem, column: &str) -> Value {
    let text = |s: &str| Value::from(s);
    match item {
        ViewItem::Trial(row) => {
            let t = &row.trial;
            match column {
                "run" => text(&run.display().to_string()),
                "slot" => text(&t.slot.to_string()),
                "stage" => text(&t.slot.pass),
                "task" => text(&t.task),
                "attempt" => json!(t.attempt),
                "grade" => text(match (t.grade.counted, t.grade.passed) {
                    (false, _) => "uncounted",
                    (true, Some(true)) => "passed",
                    (true, _) => "failed",
                }),
                "status" => serde_json::to_value(t.grade.status).unwrap_or(Value::Null),
                "model" => json!(t.model),
                "guided" => json!(t.guided),
                "duration" => json!(row.seconds),
                "tokens" => json!(row.tokens),
                _ => Value::Null,
            }
        }
        ViewItem::Record(record) => {
            let p = record.provenance.as_ref();
            match column {
                "run" => text(&run.display().to_string()),
                "line" => json!(record.line),
                "split" => serde_json::to_value(record.split).unwrap_or(Value::Null),
                "slot" => json!(p.and_then(|p| p.slot.as_deref())),
                "task" => json!(p.and_then(|p| p.task.as_deref())),
                "pass" => json!(p.and_then(|p| p.pass.as_deref())),
                "supervised" => json!(p.map(|p| p.supervised_messages.len())),
                _ => Value::Null,
            }
        }
        ViewItem::Stage(row) => match column {
            "run" => text(&run.display().to_string()),
            "key" => text(&row.key),
            "operation" => text(&row.operation),
            "state" => text(&row.state),
            "origin" => serde_json::to_value(&row.origin)
                .ok()
                .and_then(|o| o["origin"].as_str().map(Value::from))
                .unwrap_or(Value::Null),
            "started" => json!(row.started_at),
            "finished" => json!(row.finished_at),
            "product" => json!(row.product),
            _ => Value::Null,
        },
    }
}

/// `a` against `b`: numbers by value, everything else by its text; `null`
/// is not compared here (it sorts last whatever the direction).
fn order(a: &Value, b: &Value) -> Ordering {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        _ => match (a.as_str(), b.as_str()) {
            (Some(x), Some(y)) => x.cmp(y),
            _ => a.to_string().cmp(&b.to_string()),
        },
    }
}

/// The run directories `view` reads: its named runs (inside the project),
/// else every run under `roots`, of its recipe when it names one.
fn selected(
    view: &SavedView,
    project: &Path,
    roots: &[PathBuf],
    host: &str,
) -> Result<Vec<PathBuf>, QueryError> {
    let roots: Vec<PathBuf> = if view.runs.is_empty() {
        roots.to_vec()
    } else {
        view.runs
            .iter()
            .map(|run| {
                crate::view::confined(project, run).map_err(|e| QueryError::Refused(e.to_string()))
            })
            .collect::<Result<_, _>>()?
    };
    Ok(super::runs(&roots, host)?
        .into_iter()
        .filter(|run| view.recipe.is_none() || run.recipe == view.recipe)
        .map(|run| run.path)
        .collect())
}

/// Every page of a listing, `read` given each page in turn.
fn every<T>(
    mut read: impl FnMut(Page) -> Result<Paged<T>, QueryError>,
) -> Result<Vec<T>, QueryError> {
    let mut out = Vec::new();
    let mut at = Page::new(0, MAX_PAGE_SIZE)?;
    loop {
        let page = read(at)?;
        out.extend(page.items);
        match page.next {
            Some(next) => at = Page::new(next, MAX_PAGE_SIZE)?,
            None => return Ok(out),
        }
    }
}

/// The items of `view` in the run `run`; none when the run has no such
/// stage or dataset.
fn items(view: &SavedView, run: &Path, host: &str) -> Result<Vec<ViewItem>, QueryError> {
    let found = match view.kind {
        ViewKind::Trials => {
            let stage = view.stage.as_deref().unwrap_or_default();
            let filter: TrialFilter = view
                .filter
                .as_deref()
                .unwrap_or_default()
                .parse()
                .map_err(|e: super::FilterError| QueryError::Refused(e.to_string()))?;
            every(|page| trials(run, stage, page, &filter)).map(|rows| {
                rows.into_iter()
                    .map(|r| ViewItem::Trial(Box::new(r)))
                    .collect()
            })
        }
        ViewKind::Records => {
            let dataset = view.dataset.as_deref().unwrap_or_default();
            let split = if view.validation {
                Split::Validation
            } else {
                Split::Train
            };
            every(|page| records(run, dataset, split, page)).map(|rows| {
                rows.into_iter()
                    .map(|r| ViewItem::Record(Box::new(r)))
                    .collect()
            })
        }
        ViewKind::Stages => stages(run, host, None).map(|rows| {
            rows.into_iter()
                .map(|r| ViewItem::Stage(Box::new(r)))
                .collect()
        }),
    };
    match found {
        Err(QueryError::NotFound(_)) => Ok(Vec::new()),
        other => other,
    }
}

/// The rows `view` lists, by `page`: its runs (those it names inside the
/// project at `project`, else every run under `roots`, `host` deciding
/// how each is read) read in turn through the query functions, sorted by
/// its sort columns, each with its cells.
///
/// # Errors
/// The view is not valid, names a run outside the project, or a read is
/// refused (a sealed stage, a path outside a run) or fails.
pub fn run(
    view: &SavedView,
    project: &Path,
    roots: &[PathBuf],
    host: &str,
    page: Page,
) -> Result<ViewResult, QueryError> {
    view.validate()
        .map_err(|e| QueryError::Refused(e.to_string()))?;
    let columns = view.shown_columns();
    let keys: Vec<(String, bool)> = view
        .sort
        .iter()
        .map(|s| match s.strip_prefix('-') {
            Some(column) => (column.to_owned(), true),
            None => (s.clone(), false),
        })
        .collect();
    let row = |run: &Path, item: ViewItem| ViewRow {
        run: run.to_path_buf(),
        cells: columns.iter().map(|c| cell(run, &item, c)).collect(),
        item,
    };
    let mut pager = Pager::new(page);
    if keys.is_empty() {
        for run in selected(view, project, roots, host)? {
            for item in items(view, &run, host)? {
                pager.push_with(|| Ok(row(&run, item)))?;
            }
        }
    } else {
        let mut all: Vec<(Vec<Value>, ViewRow)> = Vec::new();
        for run in selected(view, project, roots, host)? {
            for item in items(view, &run, host)? {
                let sort = keys.iter().map(|(c, _)| cell(&run, &item, c)).collect();
                all.push((sort, row(&run, item)));
            }
        }
        all.sort_by(|(a, _), (b, _)| {
            for ((x, y), (_, descending)) in a.iter().zip(b).zip(&keys) {
                let ordering = match (x.is_null(), y.is_null()) {
                    (true, true) => Ordering::Equal,
                    (true, false) => Ordering::Greater,
                    (false, true) => Ordering::Less,
                    _ if *descending => order(y, x),
                    _ => order(x, y),
                };
                if ordering != Ordering::Equal {
                    return ordering;
                }
            }
            Ordering::Equal
        });
        for (_, row) in all {
            pager.push_with(|| Ok(row))?;
        }
    }
    Ok(ViewResult {
        view: view.clone(),
        columns,
        rows: pager.finish(),
    })
}
