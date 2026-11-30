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

use std::path::Path;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::experience::Task;
use splinter_core::factory::items::{item_id, Item, ItemIndex, Rejection, ITEMS_FILE};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor};
use splinter_knowledge::tasks::dedup::{Repeat, Seen};
use splinter_knowledge::tasks::GenerationPolicy;

use crate::execute::{Call, Execute, Outcome};
use crate::holdout::held_out_by_id;
use crate::knowledge_ops::{descriptor, empty_schema, no_params, port, read_index, write};
use crate::registry::OperationSpec;
use crate::tree::link_tree;

/// `collection.flatten`.
pub const FLATTEN: &str = "collection.flatten";
/// `task.split`.
pub const SPLIT: &str = "task.split";

/// The separator between an outer item's id and an inner one's.
const JOIN: &str = "--";

/// The file a task item keeps its task in.
const TASK_FILE: &str = "task.json";

/// The `collection.flatten` operation.
pub struct Flatten;

impl OperationSpec for Flatten {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            FLATTEN,
            "a collection of collections as one collection, each item named for both",
            vec![port("collections", ArtifactKind::Files)],
            port("collection", ArtifactKind::Files),
            empty_schema(),
        )
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        no_params(params)
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// Links `from` (a tree, or one file) to `to`.
fn link(from: &Path, to: &Path) -> Result<(), String> {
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
        write(&call.out.join(ITEMS_FILE), &index)?;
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

fn split_params(value: &Value) -> Result<SplitParams, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// The `task.split` operation.
pub struct Split;

impl OperationSpec for Split {
    fn descriptor(&self) -> OperationDescriptor {
        descriptor(
            SPLIT,
            "one side of a split of tasks, a held-out task that repeats a trained one dropped",
            vec![port("tasks", ArtifactKind::Files)],
            port("tasks", ArtifactKind::Files),
            serde_json::to_value(schema_for!(SplitParams)).unwrap_or(Value::Null),
        )
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        let p = split_params(params)?;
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
        let p = split_params(call.params)?;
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
        write(&call.out.join(ITEMS_FILE), &index)?;
        Ok(Outcome::Produced)
    }
}
