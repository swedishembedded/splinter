// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow from anywhere without being able to
// change them, for its clients. If your team needs expertise in read-only
// status services for machine-learning jobs, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The endpoint's routes, version 1: the query verbs over HTTP, each
//! answering the JSON its verb prints with `--json`.
//!
//! An endpoint serves one run (its controller's, `run --serve-status`) or a
//! whole project (`project serve`). A project's run is named by the
//! `run` parameter, as its path relative to the project directory exactly
//! as `GET /v1/project` lists it; it is looked up among the runs the
//! project finds, never opened as a path. A run endpoint takes no `run`
//! parameter (or `.`).

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};
use splinter_agent::live::LiveError;
use splinter_factory::plan::Plan;
use splinter_factory::query::compute::Recorded;
use splinter_factory::query::{self, Page, QueryError, Split, TrialFilter};

use crate::attempts::{self, AttemptSummary};

use super::http::{Answer, Handler, Request};

/// The API's name and version; every route is under `/v1`.
pub const API: &str = "splinter.endpoint/v1";

/// The `sven` executable looked up on `PATH` when none is named.
const DEFAULT_SVEN: &str = "sven";

/// Every route, with its parameters and what it answers.
pub const ROUTES: &[(&str, &str, &str)] = &[
    ("/v1", "", "the API's name, its scope and these routes"),
    (
        "/v1/project",
        "",
        "the project: its settings, its runs and what each needs, as `query project` (a project endpoint)",
    ),
    (
        "/v1/run",
        "run",
        "the run's summary, as one entry of `query runs`",
    ),
    ("/v1/run/stages", "run", "its stages, as `query stages`"),
    (
        "/v1/run/trials",
        "run, stage, filter, page, page_size",
        "an attempt stage's trials by page, as `query trials`",
    ),
    (
        "/v1/run/trial",
        "run, stage, slot, attempt, page, page_size",
        "one trial with its trace's steps by page, as `query trial`",
    ),
    (
        "/v1/run/progress",
        "run, stage, page, page_size",
        "a training stage's progress by page, with its checkpoints and selected step, as `query progress`",
    ),
    (
        "/v1/run/records",
        "run, stage, split, page, page_size",
        "a dataset stage's records (`split` train, the default, or validation) by page, each with its provenance, as `query records`",
    ),
    (
        "/v1/run/compute",
        "run",
        "what the run records of where it ran, as `query compute`; the jobs that ran its controller are the reader's state root's records and are read locally",
    ),
    (
        "/v1/run/events",
        "run, since, limit",
        "the run's events from line `since`, as `query events`",
    ),
    (
        "/v1/run/attempts",
        "run",
        "the attempts running now with where each stands (live, gone with why, or no live view), as `attempts live`",
    ),
    (
        "/v1/run/attempt",
        "run, name",
        "one running attempt's session read now, bounded: its transcript, state and tokens (read-only; a correction is sent from the host the attempt runs on)",
    ),
];

/// Why `/v1/run/compute` names no job: the jobs are the reader's state
/// root's records, not the run's.
pub const JOBS_READ_LOCALLY: &str = "the jobs that ran a run's controller are its state root's \
     records, not the run's: they are read locally, with the state root (`splinter query compute`)";

/// What answers `GET /v1/project`: the project as JSON, as
/// `query project` prints it.
pub type ProjectSnapshot<'a> = &'a (dyn Fn() -> Result<Value, String> + Sync);

/// The plan of a project's run, as `splinter plan --expanded` compiles its
/// recipe here (`None` when it does not resolve): what names the stages a
/// run has not begun, as `query stages` names them.
pub type PlanOf<'a> = &'a (dyn Fn(&Path) -> Option<Plan> + Sync);

/// The run directories of a project, found again on every request: a run
/// started after the endpoint is served too.
pub type RunsOf<'a> = &'a (dyn Fn() -> Vec<PathBuf> + Sync);

/// What an endpoint serves.
enum Scope<'a> {
    Run {
        run: PathBuf,
        plan: Option<Plan>,
    },
    Project {
        dir: PathBuf,
        runs: RunsOf<'a>,
        snapshot: ProjectSnapshot<'a>,
        plan_of: PlanOf<'a>,
    },
}

/// The routes of one endpoint.
pub struct Routes<'a> {
    scope: Scope<'a>,
    host: String,
    /// The `sven` executable that reads running attempts' sessions.
    sven: PathBuf,
}

impl Routes<'static> {
    /// The routes of the run in `run` carried out under `plan`, read by a
    /// reader on the host `host`.
    #[must_use]
    pub fn run(run: &Path, host: &str, plan: Option<Plan>) -> Self {
        Self {
            scope: Scope::Run {
                run: run.to_path_buf(),
                plan,
            },
            host: host.to_owned(),
            sven: PathBuf::from(DEFAULT_SVEN),
        }
    }
}

impl<'a> Routes<'a> {
    /// The routes of the project in `dir` whose runs `runs` finds, read by
    /// a reader on the host `host`; `snapshot` answers `GET /v1/project`,
    /// `plan_of` gives a run's plan.
    #[must_use]
    pub fn project(
        dir: &Path,
        runs: RunsOf<'a>,
        host: &str,
        snapshot: ProjectSnapshot<'a>,
        plan_of: PlanOf<'a>,
    ) -> Self {
        Self {
            scope: Scope::Project {
                dir: dir.to_path_buf(),
                runs,
                snapshot,
                plan_of,
            },
            host: host.to_owned(),
            sven: PathBuf::from(DEFAULT_SVEN),
        }
    }

    /// These routes, reading running attempts' sessions through the `sven`
    /// executable `sven` (the `sven` on `PATH` otherwise).
    #[must_use]
    pub fn reaching_sessions_with(mut self, sven: PathBuf) -> Self {
        self.sven = sven;
        self
    }

    /// The plan of the run in `run`.
    fn plan(&self, run: &Path) -> Option<Plan> {
        match &self.scope {
            Scope::Run { plan, .. } => plan.clone(),
            Scope::Project { plan_of, .. } => plan_of(run),
        }
    }

    /// The run a request names.
    fn run_of(&self, request: &Request) -> Result<PathBuf, Answer> {
        let named = request.parameter("run");
        match &self.scope {
            Scope::Run { run, .. } => match named {
                None | Some(".") => Ok(run.clone()),
                Some(_) => Err(Answer::refuse(
                    404,
                    "this endpoint serves one run: name none, or `.`",
                )),
            },
            Scope::Project { dir, runs, .. } => {
                let named = named.ok_or_else(|| {
                    Answer::refuse(400, "name the run: `run=` its path as /v1/project lists it")
                })?;
                runs()
                    .into_iter()
                    .find(|run| relative(run, dir) == named)
                    .ok_or_else(|| Answer::refuse(404, "no run of the project has that name"))
            }
        }
    }

    fn route(&self, request: &Request) -> Result<Value, Answer> {
        let path = request.path.trim_end_matches('/');
        match path {
            "/v1" | "" => Ok(json!({
                "api": API,
                "scope": match self.scope { Scope::Run { .. } => "run", Scope::Project { .. } => "project" },
                "routes": ROUTES.iter().map(|(route, parameters, answers)| json!({
                    "route": route, "parameters": parameters, "answers": answers,
                })).collect::<Vec<_>>(),
            })),
            "/v1/project" => match &self.scope {
                Scope::Project { snapshot, .. } => {
                    snapshot().map_err(|why| Answer::refuse(500, &why))
                }
                Scope::Run { .. } => Err(Answer::refuse(404, "this endpoint serves one run")),
            },
            "/v1/run" => {
                let run = self.run_of(request)?;
                let summary = query::runs(std::slice::from_ref(&run), &self.host)
                    .map_err(queried)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| Answer::refuse(404, "not a run"))?;
                to_json(&summary)
            }
            "/v1/run/stages" => {
                let run = self.run_of(request)?;
                let plan = self.plan(&run);
                to_json(&query::stages(&run, &self.host, plan.as_ref()).map_err(queried)?)
            }
            "/v1/run/trials" => {
                let run = self.run_of(request)?;
                let stage = required(request, "stage")?;
                let filter: TrialFilter =
                    request
                        .parameter("filter")
                        .unwrap_or_default()
                        .parse()
                        .map_err(|e: query::FilterError| Answer::refuse(400, &e.to_string()))?;
                let page = page(request)?;
                to_json(&query::trials(&run, stage, page, &filter).map_err(queried)?)
            }
            "/v1/run/trial" => {
                let run = self.run_of(request)?;
                let stage = required(request, "stage")?;
                let slot = required(request, "slot")?;
                let attempt = number(request, "attempt")?
                    .map(|n| {
                        u32::try_from(n).map_err(|_| Answer::refuse(400, "attempt: too large"))
                    })
                    .transpose()?;
                let page = page(request)?;
                to_json(&query::trial(&run, stage, slot, attempt, page).map_err(queried)?)
            }
            "/v1/run/progress" => {
                let run = self.run_of(request)?;
                let stage = required(request, "stage")?;
                let page = page(request)?;
                to_json(&query::progress(&run, stage, page).map_err(queried)?)
            }
            "/v1/run/records" => {
                let run = self.run_of(request)?;
                let stage = required(request, "stage")?;
                let split = match request.parameter("split").unwrap_or("train") {
                    "train" => Split::Train,
                    "validation" => Split::Validation,
                    _ => return Err(Answer::refuse(400, "`split` is train or validation")),
                };
                let page = page(request)?;
                to_json(&query::records(&run, stage, split, page).map_err(queried)?)
            }
            "/v1/run/compute" => {
                let run = self.run_of(request)?;
                let recorded = query::compute::recorded(&run, &self.host).map_err(queried)?;
                // `query compute`'s answer, whose jobs this endpoint never
                // names.
                #[derive(Serialize)]
                struct Served {
                    jobs: Recorded<()>,
                    #[serde(flatten)]
                    recorded: query::compute::Compute,
                }
                to_json(&Served {
                    jobs: Recorded::Absent(JOBS_READ_LOCALLY.to_owned()),
                    recorded,
                })
            }
            "/v1/run/events" => {
                let run = self.run_of(request)?;
                let since = number(request, "since")?.unwrap_or(0);
                let limit = number(request, "limit")?.unwrap_or(query::DEFAULT_PAGE_SIZE);
                let page = Page::new(0, limit).map_err(queried)?;
                to_json(&query::events(&run, since, page).map_err(queried)?)
            }
            "/v1/run/attempts" => {
                let run = self.run_of(request)?;
                // An evaluation arm never serves a session; one that is
                // recorded under a protected evaluation is passed over all
                // the same.
                let listed: Vec<AttemptSummary> =
                    attempts::live_attempts_via(&self.sven, std::slice::from_ref(&run))
                        .iter()
                        .filter(|a| !query::is_sealed(&run, &a.attempt.slot.pass))
                        .map(AttemptSummary::from)
                        .collect();
                Ok(json!({ "attempts": listed }))
            }
            "/v1/run/attempt" => {
                let run = self.run_of(request)?;
                let name = required(request, "name")?;
                let attempt = attempts::find(&run, name).map_err(|_| {
                    Answer::refuse(404, &format!("no running attempt {name} in this run"))
                })?;
                if query::is_sealed(&run, &attempt.slot.pass) {
                    return Err(Answer::refuse(
                        403,
                        &format!("{}: sealed exam material", attempt.slot.pass),
                    ));
                }
                let status = attempts::status_via(&self.sven, &attempt);
                let snapshot =
                    attempts::snapshot(&self.sven, &attempt, &status).map_err(|why| match why {
                        LiveError::Sven(_) => Answer::refuse(502, &why.to_string()),
                        _ => Answer::refuse(409, &why.to_string()),
                    })?;
                to_json(&snapshot)
            }
            _ => Err(Answer::refuse(404, "no such route: GET /v1 lists them")),
        }
    }
}

impl Handler for Routes<'_> {
    fn answer(&self, request: &Request) -> Answer {
        self.route(request)
            .map_or_else(|refused| refused, Answer::ok)
    }
}

/// `run` relative to the project directory `dir`, as the project names it.
fn relative(run: &Path, dir: &Path) -> String {
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    match run.strip_prefix(&dir) {
        Ok(inside) if inside.as_os_str().is_empty() => ".".to_owned(),
        Ok(inside) => inside.display().to_string(),
        Err(_) => run.display().to_string(),
    }
}

fn to_json(value: &impl Serialize) -> Result<Value, Answer> {
    serde_json::to_value(value).map_err(|e| Answer::refuse(500, &e.to_string()))
}

fn queried(e: QueryError) -> Answer {
    let status = match &e {
        QueryError::Refused(_) => 400,
        QueryError::Sealed(_) => 403,
        QueryError::NotFound(_) => 404,
        QueryError::Read { .. } => 500,
    };
    Answer::refuse(status, &e.to_string())
}

fn required<'r>(request: &'r Request, name: &str) -> Result<&'r str, Answer> {
    request
        .parameter(name)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| Answer::refuse(400, &format!("the parameter `{name}` is required")))
}

fn number(request: &Request, name: &str) -> Result<Option<u64>, Answer> {
    request
        .parameter(name)
        .map(|value| {
            value
                .parse()
                .map_err(|_| Answer::refuse(400, &format!("`{name}` is a whole number")))
        })
        .transpose()
}

fn page(request: &Request) -> Result<Page, Answer> {
    let number = number(request, "page")?.unwrap_or(1);
    let size = number_or(request, "page_size", query::DEFAULT_PAGE_SIZE)?;
    Page::numbered(number, size).map_err(queried)
}

fn number_or(request: &Request, name: &str, default: u64) -> Result<u64, Answer> {
    Ok(number(request, name)?.unwrap_or(default))
}
