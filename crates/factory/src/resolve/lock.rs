// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible learning runs that refuse to
// continue on inputs that changed under them, for its clients. If your team
// needs expertise in reproducible machine learning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The lock a run is started on: what its inputs were.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

/// The schema of a [`Lock`].
pub const LOCK_SCHEMA: &str = "splinter.lock/v2";

/// What a run was started on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lock {
    /// Always [`LOCK_SCHEMA`].
    pub schema: String,
    /// The recipe's digest.
    pub recipe: Digest,
    /// Every file the recipe names, and every imported Harbor job directory
    /// (by its tree digest), by repository-relative path, and every
    /// champion, by reference.
    pub files: BTreeMap<String, Digest>,
    /// The pinned tasks of every `tasks.pin` stage.
    pub tasks: Digest,
    /// The connections the recipe's models are reached through, as
    /// configured (names of credential variables only); a connection no
    /// model uses is not part of it.
    pub connections: Digest,
    /// Whether each of those connections asked its models to reason when the
    /// run began, so that a run resumed without the `--thinking` it began
    /// with is refused saying so. Empty in a lock made before it was kept.
    #[serde(default)]
    pub thinking: BTreeMap<String, bool>,
    /// Every workflow file a subrecipe stage loaded, by repository-relative
    /// path: the graph the run carries out is compiled from their text.
    /// Absent in a lock made before they were kept, which is then compared
    /// without them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflows: Option<BTreeMap<String, Digest>>,
}

impl Lock {
    /// What differs between this lock and `now`, one line each; empty when
    /// the inputs are unchanged.
    #[must_use]
    pub fn changes(&self, now: &Self) -> Vec<String> {
        let mut out = Vec::new();
        if self.recipe != now.recipe {
            out.push("the recipe changed".into());
        }
        if self.tasks != now.tasks {
            out.push("the task collection changed".into());
        }
        if self.connections != now.connections {
            out.push(self.connections_changed(now));
        }
        for (path, digest) in &self.files {
            match now.files.get(path) {
                Some(d) if d == digest => {}
                Some(_) => out.push(format!("{path} changed")),
                None => out.push(format!("{path} is no longer named")),
            }
        }
        for path in now.files.keys().filter(|p| !self.files.contains_key(*p)) {
            out.push(format!("{path} is newly named"));
        }
        if let (Some(was), Some(is)) = (&self.workflows, &now.workflows) {
            for (path, digest) in was {
                match is.get(path) {
                    Some(d) if d == digest => {}
                    Some(_) => out.push(format!("the workflow {path} changed")),
                    None => out.push(format!("the workflow {path} is no longer loaded")),
                }
            }
            for path in is.keys().filter(|p| !was.contains_key(*p)) {
                out.push(format!("the workflow {path} is newly loaded"));
            }
        }
        out
    }

    /// The change of connections, naming the thinking setting when that is
    /// what differs: it is the one a person changes by forgetting a flag.
    fn connections_changed(&self, now: &Self) -> String {
        let moved = |from: bool| -> Vec<&str> {
            self.thinking
                .iter()
                .filter(|(name, was)| **was == from && now.thinking.get(*name) == Some(&!from))
                .map(|(name, _)| name.as_str())
                .collect()
        };
        let (was_on, was_off) = (moved(true), moved(false));
        let mut said = Vec::new();
        if !was_on.is_empty() {
            said.push(format!(
                "thinking was on for {} when the run began and is off now (pass --thinking as the run began, or state `thinking` in the connection)",
                was_on.join(", ")
            ));
        }
        if !was_off.is_empty() {
            said.push(format!(
                "thinking was off for {} when the run began and is on now (drop --thinking as the run began, or state `thinking` in the connection)",
                was_off.join(", ")
            ));
        }
        if said.is_empty() {
            "the connections changed".into()
        } else {
            format!("the connections changed: {}", said.join("; "))
        }
    }
}
