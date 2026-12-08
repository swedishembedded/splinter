// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data pipelines that fan work out over large
// corpora and put the results back together with stable identities and no
// leakage between a training side and a held-out side, for its clients. If
// your team needs expertise in resumable, leak-free data factories, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Operations on collections of items.
//!
//! * `collection.flatten` turns the product of a fan-out whose items are
//!   themselves collections (one per document, each of the tasks made from
//!   it) into one collection: the item `INNER` of the item `OUTER` is
//!   `OUTER--INNER`, so ids are stable across runs and unique as long as
//!   ids are. Each item's tree is linked, not copied, where the store
//!   allows. What an inner or outer collection rejected is listed under
//!   the same names.
//! * `task.split` takes one side of a split of a collection of tasks. Each
//!   task goes to a side by its own draw ([`crate::holdout::held_out_by_id`],
//!   from `seed` and the task's id), so one more task moves no other, and
//!   the two stages of a split, given one seed and share, take
//!   complementary sides. A held-out task that repeats a task of the
//!   training side under the generator's near-duplicate rule
//!   ([`splinter_knowledge::tasks::dedup`]) is dropped, and listed among
//!   the held-out side's rejected items with the reason.
//! * `task.anchor` builds retention tasks by code
//!   ([`splinter_knowledge::rehearsal::form_tasks`]: arithmetic and format
//!   tasks, fresh numbers and subjects from a seed, each with its reference
//!   computed) as task items beside the kind that grades them, so
//!   `answer.collect` grades them like any task. They are made of no
//!   document, so they carry no terms and rest on no sources.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::experience::Task;
use splinter_core::factory::items::{item_id, Item, ItemIndex, Rejection, ITEMS_FILE};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_knowledge::rehearsal::{form_tasks, salted_seed};
use splinter_knowledge::tasks::catalogue_file::parse;
use splinter_knowledge::tasks::dedup::{Repeat, Seen};
use splinter_knowledge::tasks::GenerationPolicy;

use splinter_core::factory::execution::Isolation;

use crate::execute::{write_json, Call, Execute, Outcome};
use crate::holdout::held_out_by_id;
use crate::knowledge_ops::read_index;
use crate::registry::{no_params, params, Contract, OperationSpec};
use crate::run::dataset::dataset_of;
use crate::run::training::records_in;
use crate::task_ops::{KIND_FILE, TASK_FILE};
use crate::tree::link_tree;

/// `collection.flatten`.
pub const FLATTEN: &str = "collection.flatten";
/// `task.split`.
pub const SPLIT: &str = "task.split";
/// `task.anchor`.
pub const ANCHOR: &str = "task.anchor";

/// The most tasks a replay draw asks for, however few of the base's answers
/// pass: the draw that makes up for a low pass rate is bounded, and a base that
/// passes none of the drawn kinds is asked this many and may leave the replay
/// empty.
pub const MAX_REPLAY_TASKS: usize = 2048;

/// The catalogue the anchor tasks' kinds are read from unless stated.
const STANDARD_CATALOGUE: &str = "std:catalogues/knowledge@1.yaml";

/// The kinds of task `form_tasks` builds: what the catalogue must define.
const FORM_KINDS: [&str; 2] = ["arithmetic", "format"];

/// The separator between an outer item's id and an inner one's.
const JOIN: &str = "--";

/// The `collection.flatten` operation.
pub struct Flatten;

impl OperationSpec for Flatten {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: FLATTEN,
            revision: 1,
            summary: "a collection of collections as one collection, each item named for both",
            inputs: vec![Port::new("collections", ArtifactKind::Files)],
            output: Port::new("collection", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .without_parameters()
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        no_params(params)
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// Links `from` (a tree, or one file) to `to`.
pub(crate) fn link(from: &Path, to: &Path) -> Result<(), String> {
    if from.is_dir() {
        return link_tree(from, to).map_err(|e| e.to_string());
    }
    std::fs::hard_link(from, to)
        .or_else(|_| std::fs::copy(from, to).map(|_| ()))
        .map_err(|e| format!("{}: {e}", to.display()))
}

impl Execute for Flatten {
    fn implementation(&self) -> String {
        format!("{FLATTEN} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let view = call
            .inputs
            .get("collections")
            .and_then(|v| v.first())
            .ok_or("collections is not bound")?;
        let outer = read_index(view)?;
        let (mut items, mut rejected) = (Vec::new(), outer.rejected);
        for item in outer.items {
            let dir = view.join(&item.path);
            let inner =
                read_index(&dir).map_err(|e| format!("{} is not a collection: {e}", item.id))?;
            for found in inner.items {
                let id = format!("{}{JOIN}{}", item.id, found.id);
                if !item_id(&id) {
                    return Err(format!("an item cannot be named {id:?}"));
                }
                link(&dir.join(&found.path), &call.out.join(&id))?;
                items.push(Item {
                    path: id.clone(),
                    id,
                });
            }
            rejected.extend(inner.rejected.into_iter().map(|r| Rejection {
                id: format!("{}{JOIN}{}", item.id, r.id),
                reason: r.reason,
            }));
        }
        let index = ItemIndex::new(items, rejected).map_err(|e| e.to_string())?;
        write_json(&call.out.join(ITEMS_FILE), &index)?;
        Ok(Outcome::Produced)
    }
}

/// A side of a split of tasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TaskSide {
    /// What is trained on.
    Train,
    /// What is held out of training, minus what repeats a task trained on.
    HeldOut,
}

/// `task.split`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SplitParams {
    /// The draw: the same seed and share put every task on the same side
    /// whatever else is in the collection.
    pub seed: u64,
    /// The share of tasks, in percent (1 to 99), that are held out.
    pub percent: u32,
    /// The side this stage takes.
    pub side: TaskSide,
}

/// The `task.split` operation.
pub struct Split;

impl OperationSpec for Split {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: SPLIT,
            revision: 1,
            summary:
                "one side of a split of tasks, a held-out task that repeats a trained one dropped",
            inputs: vec![Port::new("tasks", ArtifactKind::Files)],
            output: Port::new("tasks", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<SplitParams>()
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        let p = crate::registry::params::<SplitParams>(params)?;
        if !(1..=99).contains(&p.percent) {
            return Err("percent is between 1 and 99".into());
        }
        Ok(())
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Split {
    fn implementation(&self) -> String {
        format!("{SPLIT} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params::<SplitParams>(call.params)?;
        let view = call
            .inputs
            .get("tasks")
            .and_then(|v| v.first())
            .ok_or("tasks is not bound")?;
        let policy = GenerationPolicy::default();
        let mut trained = Seen::new(policy.shingle_words, policy.max_overlap);
        let mut held = Vec::new();
        let mut items = Vec::new();
        for item in read_index(view)?.items {
            let path = view.join(&item.path).join(TASK_FILE);
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let task: Task =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if held_out_by_id(p.seed, &item.id, p.percent) {
                held.push((item, task.instruction));
            } else {
                trained.admit(&task.instruction);
                items.push(item);
            }
        }
        let mut rejected = Vec::new();
        if p.side == TaskSide::HeldOut {
            items.clear();
            for (item, instruction) in held {
                match trained.repeats(&instruction) {
                    None => items.push(item),
                    Some(repeat) => rejected.push(Rejection {
                        id: item.id,
                        reason: format!(
                            "repeats a task of the training side ({})",
                            match repeat {
                                Repeat::Exact => "the same question",
                                Repeat::Near => "a near duplicate",
                            }
                        ),
                    }),
                }
            }
        }
        for item in &items {
            link(&view.join(&item.path), &call.out.join(&item.id))?;
        }
        let items = items
            .into_iter()
            .map(|item| Item {
                path: item.id.clone(),
                id: item.id,
            })
            .collect();
        let index = ItemIndex::new(items, rejected).map_err(|e| e.to_string())?;
        write_json(&call.out.join(ITEMS_FILE), &index)?;
        Ok(Outcome::Produced)
    }
}

fn standard_catalogue() -> String {
    STANDARD_CATALOGUE.into()
}

/// `task.anchor`'s parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchorParams {
    /// The seed the tasks are built from: the same seed and count give the
    /// same tasks.
    pub seed: u64,
    /// How many tasks to build (at least 1), arithmetic and format turn
    /// about. Left out when `replay_share` sizes the draw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
    /// The share, between 0 and 1, of a training stage's draws these tasks'
    /// answers are to make up beside the `dataset` input's training records:
    /// the records wanted are `ceil(share / (1 - share) * records)`, so that
    /// each replayed record comes up no more often than each of the dataset's,
    /// and only the base's verified answers are records. The draw is that many
    /// over the base's pass rate on the kinds drawn, read from the `baseline`
    /// input (its answers to the retention anchors) and bounded by
    /// [`MAX_REPLAY_TASKS`]. Given instead of `count`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_share: Option<f64>,
    /// The catalogue file (`splinter.task-catalogue/v1`) that defines the
    /// `arithmetic` and `format` kinds: a repository file, or a standard
    /// one (`std:PATH`).
    #[serde(default = "standard_catalogue")]
    pub catalogue: String,
    /// A name that makes the draw one of its own from `seed`: the same seed
    /// under another salt gives other tasks. Unsalted, the draw is `seed`'s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub salt: Option<String>,
    /// The kinds this draw makes, among `arithmetic` and `format`; both when
    /// unset. `count` is then the tasks of these kinds: a run that rehearses
    /// one kind leaves the other to the retention it is measured on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<String>>,
    /// A draw whose tasks this one leaves out, so that two draws of one run
    /// never share a task: the retention anchors a candidate is measured on
    /// are not what it rehearses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<AnchorDraw>,
}

/// A draw of anchor tasks, named by what makes it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchorDraw {
    /// The draw's seed.
    pub seed: u64,
    /// How many tasks it makes.
    pub count: usize,
}

/// The item an anchor task is: named by its content.
fn anchor_id(task: &Task) -> String {
    format!("anchor--{}", &task.task.id.hex()[..16])
}

/// `count` form tasks of `kinds` (every kind when `None`) from `seed`. A draw
/// of every kind is `form_tasks`' own; one of some kinds is the first `count`
/// of them from a draw that holds enough of each.
fn drawn_tasks(seed: u64, count: usize, kinds: Option<&[String]>) -> Vec<Task> {
    let Some(kinds) = kinds else {
        return form_tasks(seed, count);
    };
    form_tasks(seed, count * FORM_KINDS.len())
        .into_iter()
        .filter(|task| kinds.contains(&task.task.kind))
        .take(count)
        .collect()
}

/// How many tasks the draw makes, and the report of how that was reached:
/// `count`, or the replay a share of the `dataset` input's training records
/// asks for, over the base's pass rate.
fn count_of(p: &AnchorParams, call: &Call<'_>) -> Result<(usize, Option<String>), String> {
    if let Some(count) = p.count {
        return Ok((count, None));
    }
    let share = p
        .replay_share
        .ok_or("neither count nor replay_share is given")?;
    let view = call
        .inputs
        .get("dataset")
        .and_then(|v| v.first())
        .ok_or("replay_share sizes the draw from a dataset, and none is bound")?;
    let dataset = dataset_of(view).map_err(|e| e.to_string())?;
    let records = records_in(&view.join(&dataset.train.path)).map_err(|e| e.to_string())?;
    // At least one task: a dataset of no records is the training stage's to refuse.
    // A product that is whole in exact arithmetic is not rounded up past it on a last-bit error.
    let exact = share / (1.0 - share) * records as f64;
    let target = ((exact - exact.max(1.0) * 1e-9).ceil() as usize).max(1);
    let baseline = call
        .inputs
        .get("baseline")
        .filter(|views| !views.is_empty())
        .ok_or("replay_share sizes the draw by the base's pass rate, and no baseline of its answers is bound")?;
    let kinds: Vec<&str> = p.kinds.as_ref().map_or_else(
        || FORM_KINDS.to_vec(),
        |kinds| kinds.iter().map(String::as_str).collect(),
    );
    let sized = crate::anchor_sizing::size(target, &kinds, baseline)?;
    Ok((sized.tasks, Some(sized.report)))
}

/// The `task.anchor` operation.
pub struct Anchor;

impl OperationSpec for Anchor {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: ANCHOR,
            revision: 1,
            summary:
                "retention tasks built by code, arithmetic and format with computed references",
            inputs: vec![
                Port::new("dataset", ArtifactKind::Dataset).optional(),
                Port::new("baseline", ArtifactKind::Files).optional(),
            ],
            output: Port::new("tasks", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<AnchorParams>()
    }

    fn check(&self, params: &Value) -> Result<(), String> {
        let p = crate::registry::params::<AnchorParams>(params)?;
        match (p.count, p.replay_share) {
            (Some(0), None) => return Err("count is at least 1".into()),
            (Some(_), Some(_)) => {
                return Err("count and replay_share both size the draw; give one".into())
            }
            (None, None) => return Err("give count, or replay_share to size the draw".into()),
            (None, Some(share)) if !(share > 0.0 && share < 1.0) => {
                return Err(format!("replay_share is between 0 and 1, got {share}"))
            }
            _ => {}
        }
        if let Some(kinds) = &p.kinds {
            if kinds.is_empty() {
                return Err("kinds names at least one kind".into());
            }
            if let Some(other) = kinds.iter().find(|k| !FORM_KINDS.contains(&k.as_str())) {
                return Err(format!(
                    "kinds names {other:?}, which is not an anchor kind ({})",
                    FORM_KINDS.join(", ")
                ));
            }
            // A replay is sized by the base's pass rate on the retention
            // anchors of each of its kinds: the anchors draw the kinds turn
            // about, so a draw of one holds the first kind only.
            if let Some(held_out) = &p.exclude {
                if let Some((_, kind)) = FORM_KINDS
                    .iter()
                    .enumerate()
                    .find(|(at, kind)| *at >= held_out.count && kinds.iter().any(|k| k == *kind))
                {
                    return Err(format!(
                        "kinds names {kind}, and the {} retention anchors held out hold none of it: \
                         raise anchors, or leave {kind} out",
                        held_out.count
                    ));
                }
            }
            // A draw that leaves out the retention anchors is a replay: it
            // must leave a kind out, or retention has nothing the candidate
            // was not rehearsed on to be read apart.
            if p.exclude.is_some()
                && FORM_KINDS
                    .iter()
                    .all(|kind| kinds.iter().any(|k| k == kind))
            {
                return Err(format!(
                    "kinds names every anchor kind ({}) beside an excluded draw: leave at least one out, \
                     so that retention on it measures what training cost apart from what the replay protected",
                    FORM_KINDS.join(", ")
                ));
            }
        }
        Ok(())
    }

    fn files(&self, params: &Value) -> Vec<String> {
        crate::registry::params::<AnchorParams>(params)
            .map(|p| vec![p.catalogue])
            .unwrap_or_default()
    }

    fn check_files(&self, params: &Value, files: &BTreeMap<String, String>) -> Vec<String> {
        let Ok(p) = crate::registry::params::<AnchorParams>(params) else {
            return Vec::new();
        };
        let Some(text) = files.get(&p.catalogue) else {
            return Vec::new();
        };
        let said = |why: String| format!("{}: {why}", p.catalogue);
        match parse(text) {
            Err(e) => e.0.into_iter().map(said).collect(),
            Ok(catalogue) => FORM_KINDS
                .iter()
                .filter(|name| catalogue.get(name).is_none())
                .map(|name| {
                    said(format!(
                        "defines no task kind {name:?} for the anchor tasks"
                    ))
                })
                .collect(),
        }
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Anchor {
    fn implementation(&self) -> String {
        format!("{ANCHOR} 3")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params::<AnchorParams>(call.params)?;
        let text = call
            .files
            .get(&p.catalogue)
            .ok_or_else(|| format!("{} is not pinned", p.catalogue))?;
        let catalogue = parse(text).map_err(|e| format!("{}: {e}", p.catalogue))?;
        let drawn = p
            .salt
            .as_deref()
            .map_or(p.seed, |salt| salted_seed(p.seed, salt));
        let excluded: BTreeSet<String> = p
            .exclude
            .iter()
            .flat_map(|draw| form_tasks(draw.seed, draw.count))
            .map(|task| anchor_id(&task))
            .collect();
        let (count, sizing) = count_of(&p, call)?;
        let mut items = Vec::new();
        for task in drawn_tasks(drawn, count, p.kinds.as_deref()) {
            let kind = catalogue.get(&task.task.kind).ok_or_else(|| {
                format!("{} defines no task kind {:?}", p.catalogue, task.task.kind)
            })?;
            // Named by its content: the same task is the same item, and a
            // draw that repeats a task names it once.
            let id = anchor_id(&task);
            if excluded.contains(&id) || items.iter().any(|item: &Item| item.id == id) {
                continue;
            }
            let dir = call.out.join(&id);
            std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            write_json(&dir.join(TASK_FILE), &task)?;
            write_json(&dir.join(KIND_FILE), kind)?;
            items.push(Item {
                path: id.clone(),
                id,
            });
        }
        let index = ItemIndex::new(items, Vec::new()).map_err(|e| e.to_string())?;
        write_json(&call.out.join(ITEMS_FILE), &index)?;
        if let Some(report) = sizing {
            std::fs::write(call.out.join("report.md"), report)
                .map_err(|e| format!("report.md: {e}"))?;
        }
        Ok(Outcome::Produced)
    }
}
