// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into practice tasks, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `source.sessions`: a developer's recorded sven sessions as sections a
//! model reads, one per session, the way `source.ingest` makes sections of
//! documents.
//!
//! Every `*.json` under the input is read as a session by the one reader of
//! sessions ([`crate::session_files`]): validated, its recognised secrets
//! removed with `redact: true`, and a session that carries a host's usage
//! record always redacted and scrubbed of personal data. A session whose
//! terms refuse training ([`splinter_core::terms::training_refusal`]; a
//! session nobody stated terms for does, unless `usage_policy` states them)
//! is left out with why, as is a file that is not a session. Each session
//! kept is an item holding its conversation as Markdown (`text.md`,
//! [`splinter_knowledge::capture::conversation_markdown`]) and `source.json`
//! (its file, session id and the SHA-256 of the file as read).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{item_id, Item, ItemIndex, Rejection, ITEMS_FILE};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_core::terms::{training_refusal, UsagePolicy};
use splinter_knowledge::capture::{conversation_markdown, session_terms, Secrets};

use crate::execute::{write_json, Call, Execute, Outcome};
use crate::registry::{Contract, OperationSpec};
use crate::session_files::{read_session, session_files};

/// `source.sessions`.
pub const SESSIONS: &str = "source.sessions";

/// A section's text in its item.
const TEXT: &str = "text.md";
/// A section's provenance in its item.
const SOURCE: &str = "source.json";

/// `source.sessions`' parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionsParams {
    /// Remove the secrets the filter recognises from every session.
    #[serde(default)]
    pub redact: bool,
    /// The usage policy of a session that carries no usage record of its
    /// own; such a session is left out when none is given.
    #[serde(default)]
    pub usage_policy: Option<UsagePolicy>,
}

/// Where a session's section came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionSource {
    /// The session's file, relative to the input.
    pub file: String,
    /// Its session id, when it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// The SHA-256 of the file as read.
    pub sha256: Digest,
}

/// The `source.sessions` operation.
pub struct Sessions;

impl OperationSpec for Sessions {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: SESSIONS,
            revision: 1,
            summary: "recorded sessions as sections, one per session, read with their secrets \
                      handled and their terms held",
            inputs: vec![Port::new("sessions", ArtifactKind::Files)],
            output: Port::new("sections", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<SessionsParams>()
    }
    fn check(&self, params: &Value) -> Result<(), String> {
        serde_json::from_value::<SessionsParams>(params.clone())
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// The item id of the session in `file` (its path in the input).
fn section_id(file: &str) -> String {
    let stem = file.strip_suffix(".json").unwrap_or(file);
    stem.chars()
        .map(|c| if c == '/' || c.is_control() { '-' } else { c })
        .collect::<String>()
        .trim_start_matches('.')
        .to_owned()
}

impl Execute for Sessions {
    fn implementation(&self) -> String {
        format!("{SESSIONS} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let params: SessionsParams =
            serde_json::from_value(call.params.clone()).map_err(|e| e.to_string())?;
        let now = splinter_core::clock::utc_now();
        let (mut items, mut rejected) = (Vec::new(), Vec::new());
        for root in call.inputs.get("sessions").into_iter().flatten() {
            for (name, file) in session_files(root)? {
                let id = section_id(&name);
                if !item_id(&id) {
                    return Err(format!("{name}: its section cannot be named ({id:?})"));
                }
                let mut refuse = |reason: String| {
                    rejected.push(Rejection {
                        id: id.clone(),
                        reason: format!("{name}: {reason}"),
                    })
                };
                let read = match read_session(&file, Secrets::of(params.redact))
                    .map_err(|e| format!("{}: {e}", file.display()))?
                {
                    Ok(read) => read,
                    Err(unread) => {
                        refuse(unread.reason().1);
                        continue;
                    }
                };
                let terms = match session_terms(&read.trajectory, params.usage_policy) {
                    Ok(terms) => terms,
                    Err(why) => {
                        refuse(why.to_string());
                        continue;
                    }
                };
                if let Some(why) = training_refusal(Some(&terms), &now) {
                    refuse(why);
                    continue;
                }
                let dir = call.out.join(&id);
                std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                std::fs::write(dir.join(TEXT), conversation_markdown(&read.trajectory))
                    .map_err(|e| e.to_string())?;
                write_json(
                    &dir.join(SOURCE),
                    &SessionSource {
                        file: name.clone(),
                        session_id: read.trajectory.session_id.clone(),
                        sha256: read.sha256,
                    },
                )?;
                items.push(Item {
                    path: id.clone(),
                    id,
                });
            }
        }
        if items.is_empty() {
            let why: Vec<String> = rejected.iter().map(|r| r.reason.clone()).collect();
            return Ok(Outcome::Rejected(if why.is_empty() {
                "no session to read".into()
            } else {
                format!("no session can be read: {}", why.join("; "))
            }));
        }
        let index = ItemIndex::new(items, rejected).map_err(|e| e.to_string())?;
        write_json(&call.out.join(ITEMS_FILE), &index)?;
        Ok(Outcome::Produced)
    }
}
