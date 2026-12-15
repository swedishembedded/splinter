// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning what a person taught
// an agent in an ordinary session, condition included, for its clients. If
// your team needs expertise in turning corrections into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `sessions.corrections`: the steps of corrected answers in recorded
//! sessions that acted on something the agent saw, as a collection a writer
//! can state the reasons of.
//!
//! A person's correction often says when a rule applies ("with a file called
//! mode-b the password is the name in upper case"). `dataset.sessions` writes
//! such a correction as the conversation that should have happened, which
//! leaves the correction out: the record shows which action followed what the
//! agent saw and never why, and a learner shown a few of them learns the
//! actions without their condition. Each item here is one step to explain
//! ([`splinter_data::observed::decided_steps`]) and holds `correction.md`:
//! the request, what the person said, and the agent's steps up to that one
//! with the results it had seen. An `agent` stage over the collection writes
//! `{ seen, rule }` per item
//! (`std:prompts/reasons@1.md`, `std:schemas/reasons@1.json`), and
//! `dataset.sessions` given that stage's product as `reasons` makes each
//! reason the words of its action ([`state_reasons`]), after the checks of
//! [`splinter_data::observed::state_reason`]. Whether a reason is true of
//! its session no check here decides: the candidate trained on it is
//! measured like any other.

use std::collections::BTreeMap;
use std::path::PathBuf;

use atif::{StepOrigin, Trajectory};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{Item, ItemIndex, ITEMS_FILE};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_data::observed::{corrections, decided_steps, state_reason, ReasonRefused, Stated};

use crate::execute::{Call, Execute, Outcome};
use crate::registry::{params, Contract, OperationSpec};
use crate::session_files::{bound_files, read_session, session_files};
use splinter_knowledge::capture::Secrets;

/// The operation's name.
pub const CORRECTIONS: &str = "sessions.corrections";

/// What a correction's item holds for the writer.
const CORRECTION_FILE: &str = "correction.md";
/// What the writer leaves in the item.
const REASONS_FILE: &str = "output.json";
/// The most characters of one tool result shown to the writer.
const RESULT_CHARS: usize = 2000;

/// `sessions.corrections`' parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrectionsParams {
    /// Remove the secrets recognised in the sessions before they are read,
    /// as the `dataset.sessions` stage that takes the reasons does.
    #[serde(default)]
    pub redact: bool,
}

/// The `sessions.corrections` operation.
pub struct Corrections;

impl OperationSpec for Corrections {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: CORRECTIONS,
            revision: 5,
            summary: "the steps of the corrections of recorded sessions whose answer acted on what the agent \
                      saw, for a writer of the reasons",
            inputs: vec![Port::new("sessions", ArtifactKind::Files)],
            output: Port::new("corrections", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<CorrectionsParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params::<CorrectionsParams>(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Corrections {
    fn implementation(&self) -> String {
        format!("{CORRECTIONS} 5")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let secrets = Secrets::of(params::<CorrectionsParams>(call.params)?.redact);
        let root = call.inputs["sessions"]
            .first()
            .ok_or("no sessions are bound")?;
        let mut items = Vec::new();
        for (name, file) in session_files(root)? {
            // A file that is not read as a session is `dataset.sessions`' to list.
            let Ok(session) = read_session(&file, secrets).map_err(|e| format!("{name}: {e}"))?
            else {
                continue;
            };
            for correction in corrections(&session.trajectory) {
                // One item a step to explain: the writer answers one
                // question and has no step to name, so it cannot give a
                // right reason to the wrong step.
                for step in decided_steps(&correction.conversation) {
                    let Some(id) = step_item(&name, &correction.conversation, step) else {
                        continue;
                    };
                    let dir = call.out.join(&id);
                    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                    let shown = shown(&correction.conversation, &correction.said, step);
                    std::fs::write(dir.join(CORRECTION_FILE), shown)
                        .map_err(|e| format!("{}: {e}", dir.display()))?;
                    items.push(Item {
                        path: id.clone(),
                        id,
                    });
                }
            }
        }
        items.sort_by(|a, b| a.id.cmp(&b.id));
        let index = ItemIndex::new(items, Vec::new()).map_err(|e| e.to_string())?;
        let text = serde_json::to_string_pretty(&index).map_err(|e| e.to_string())?;
        std::fs::write(call.out.join(ITEMS_FILE), text + "\n").map_err(|e| e.to_string())?;
        Ok(Outcome::Produced)
    }
}

/// The item of the correction that made `conversation`, in the session file
/// `name`: the file's path without `.json`, each `/` written `--` (an item id
/// is one path component), and the step at which the person corrected.
#[must_use]
pub fn correction_item(name: &str, conversation: &Trajectory) -> Option<String> {
    let corrected_by = conversation
        .extra
        .as_ref()?
        .pointer("/correction/corrected_by")?
        .as_u64()?;
    let stem = name
        .strip_suffix(".json")
        .unwrap_or(name)
        .replace('/', "--");
    Some(format!("{stem}-{corrected_by}"))
}

/// The item of step `step` of the correction that made `conversation`: the
/// correction's ([`correction_item`]) and the step.
fn step_item(name: &str, conversation: &Trajectory, step: u64) -> Option<String> {
    Some(format!("{}-{step}", correction_item(name, conversation)?))
}

/// What the writer reads of a correction to explain its step `explained`:
/// the request, what the person said, and the agent's steps up to that one,
/// each with its result but the explained step's own, which the agent had
/// not seen when it decided.
fn shown(conversation: &Trajectory, said: &str, explained: u64) -> String {
    let answer: Vec<_> = conversation
        .steps
        .iter()
        .filter(|s| !s.is_excluded_from_sft())
        .collect();
    let request = answer
        .iter()
        .find(|s| s.source == StepOrigin::User)
        .and_then(|s| s.message.as_text())
        .unwrap_or_default();
    let mut out = format!(
        "# A correction that worked\n\n## The request\n\n{request}\n\n## What the person said after \
         the agent's first attempt\n\n{said}\n\n## What the agent then did\n\n"
    );
    for step in answer
        .iter()
        .filter(|s| s.source == StepOrigin::Agent && s.step_id <= explained)
    {
        let last = step.step_id == explained;
        out.push_str(if last {
            "### the step to explain\n\n"
        } else {
            "### an earlier step and its result\n\n"
        });
        if let Some(text) = step.message.as_text().filter(|t| !t.trim().is_empty()) {
            out.push_str(&format!("{text}\n\n"));
        }
        for call in step.tool_calls.iter().flatten() {
            out.push_str(&format!("-> {}({})\n", call.function_name, call.arguments));
        }
        for result in step
            .observation
            .iter()
            .flat_map(|o| &o.results)
            .filter(|_| !last)
        {
            if let Some(text) = result.content.as_ref().and_then(|c| c.as_text()) {
                let cut: String = text.chars().take(RESULT_CHARS).collect();
                out.push_str(&format!("<- {cut}\n"));
            }
        }
        out.push('\n');
    }
    out
}

/// What a writer left for one step: what the agent saw and the rule that
/// applies.
#[derive(Deserialize)]
struct Written {
    seen: String,
    rule: String,
}

/// Make the reasons the collections at `readings` hold for `conversation`
/// (a correction of the session file `name`) the words of its actions, and
/// say which actions were left without one and why. Each collection is one
/// reading of the corrections by a writer; an action takes the first reason
/// given for it that is not refused, so a writer asked again supplies what
/// its earlier reading got wrong. An action no reading has a reason for is
/// left as it happened and listed by its last refusal; one no reading
/// mentions is left as it happened.
pub fn state_reasons(
    readings: &[PathBuf],
    name: &str,
    conversation: &mut Trajectory,
) -> Vec<(u64, ReasonRefused)> {
    let mut refused = BTreeMap::new();
    for step in decided_steps(conversation) {
        let Some(item) = step_item(name, conversation, step) else {
            continue;
        };
        for reading in readings {
            let file = bound_files(reading).join(&item).join(REASONS_FILE);
            let Some(written) = std::fs::read(file)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Written>(&bytes).ok())
            else {
                continue;
            };
            let reason = Stated {
                seen: &written.seen,
                rule: &written.rule,
            };
            match state_reason(conversation, step, &reason) {
                Ok(()) => {
                    refused.remove(&step);
                    break;
                }
                Err(why) => {
                    refused.insert(step, why);
                }
            }
        }
    }
    refused.into_iter().collect()
}
