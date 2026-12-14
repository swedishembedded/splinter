// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning what a person taught
// an agent in an ordinary session, condition included, for its clients. If
// your team needs expertise in turning corrections into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `sessions.corrections`: the corrections of recorded sessions whose
//! answer acted on something the agent saw, as a collection a writer can
//! state the reasons of.
//!
//! A person's correction often says when a rule applies ("with a file called
//! mode-b the password is the name in upper case"). `dataset.sessions` writes
//! such a correction as the conversation that should have happened, which
//! leaves the correction out: the record shows which action followed what the
//! agent saw and never why, and a learner shown a few of them learns the
//! actions without their condition. Each item here ([`correction_item`])
//! holds `correction.md`: the request, what the person said, and the steps
//! the agent then took with their results, the steps a reason can be stated
//! for named ([`splinter_data::observed::decided_steps`]). An `agent` stage
//! over the collection writes `{ reasons: [{ step, reason }] }` per item
//! (`std:prompts/reasons@1.md`, `std:schemas/reasons@1.json`), and
//! `dataset.sessions` given that stage's product as `reasons` makes each
//! reason the words of its action ([`state_reasons`]), after the checks of
//! [`splinter_data::observed::state_reason`]. Whether a reason is true of
//! its session no check here decides: the candidate trained on it is
//! measured like any other.

use std::path::{Path, PathBuf};

use atif::{StepOrigin, Trajectory};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{Item, ItemIndex, ITEMS_FILE};
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};
use splinter_data::observed::{corrections, decided_steps, state_reason, ReasonRefused};
use splinter_knowledge::capture::redact_session;

use crate::execute::{Call, Execute, Outcome};
use crate::registry::{params, Contract, OperationSpec};

/// The operation's name.
pub const CORRECTIONS: &str = "sessions.corrections";

/// What a correction's item holds for the writer.
const CORRECTION_FILE: &str = "correction.md";
/// What the writer leaves in the item.
const REASONS_FILE: &str = "output.json";
/// The most characters of one tool result shown to the writer.
const RESULT_CHARS: usize = 2000;

/// `sessions.corrections`' parameters: none.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrectionsParams {}

/// The `sessions.corrections` operation.
pub struct Corrections;

impl OperationSpec for Corrections {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: CORRECTIONS,
            revision: 1,
            summary: "the corrections of recorded sessions whose answer acted on what the agent \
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
        format!("{CORRECTIONS} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let root = call.inputs["sessions"]
            .first()
            .ok_or("no sessions are bound")?;
        let mut items = Vec::new();
        for (name, file) in session_files(root)? {
            let bytes = std::fs::read(&file).map_err(|e| format!("{name}: {e}"))?;
            // A file that is not a session is `dataset.sessions`' to list.
            let Ok(session) = redact_session(&bytes) else {
                continue;
            };
            for correction in corrections(&session.trajectory) {
                let steps = decided_steps(&correction.conversation);
                let Some(id) = correction_item(&name, &correction.conversation) else {
                    continue;
                };
                if steps.is_empty() {
                    continue;
                }
                let dir = call.out.join(&id);
                std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                let shown = shown(&correction.conversation, &correction.said, &steps);
                std::fs::write(dir.join(CORRECTION_FILE), shown)
                    .map_err(|e| format!("{}: {e}", dir.display()))?;
                items.push(Item {
                    path: id.clone(),
                    id,
                });
            }
        }
        items.sort_by(|a, b| a.id.cmp(&b.id));
        let index = ItemIndex::new(items, Vec::new()).map_err(|e| e.to_string())?;
        let text = serde_json::to_string_pretty(&index).map_err(|e| e.to_string())?;
        std::fs::write(call.out.join(ITEMS_FILE), text + "\n").map_err(|e| e.to_string())?;
        Ok(Outcome::Produced)
    }
}

/// Every `*.json` below a sessions input at `root`, by its path relative to
/// the input, in order.
///
/// # Errors
/// A directory cannot be read.
pub fn session_files(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    fn collect(dir: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                collect(&path, files)?;
            } else if path.extension().is_some_and(|e| e == "json") {
                files.push(path);
            }
        }
        Ok(())
    }
    let root = bound_files(root);
    let mut files = Vec::new();
    collect(&root, &mut files).map_err(|e| format!("{}: {e}", root.display()))?;
    files.sort();
    Ok(files
        .into_iter()
        .map(|file| {
            let name = file
                .strip_prefix(&root)
                .unwrap_or(&file)
                .display()
                .to_string();
            (name, file)
        })
        .collect())
}

/// Where a files input at `root` keeps its files: a pinned recipe input keeps
/// what it was bound to under `files/`, beside its own item index; a stage's
/// product is its own root.
fn bound_files(root: &Path) -> PathBuf {
    if root.join(ITEMS_FILE).is_file() && root.join("files").is_dir() {
        root.join("files")
    } else {
        root.to_path_buf()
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

/// What the writer reads of a correction.
fn shown(conversation: &Trajectory, said: &str, decided: &[u64]) -> String {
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
    for step in answer.iter().filter(|s| s.source == StepOrigin::Agent) {
        let wanted = if decided.contains(&step.step_id) {
            " (state the reason for this step)"
        } else {
            ""
        };
        out.push_str(&format!("### step {}{wanted}\n\n", step.step_id));
        if let Some(text) = step.message.as_text().filter(|t| !t.trim().is_empty()) {
            out.push_str(&format!("{text}\n\n"));
        }
        for call in step.tool_calls.iter().flatten() {
            out.push_str(&format!("-> {}({})\n", call.function_name, call.arguments));
        }
        for result in step.observation.iter().flat_map(|o| &o.results) {
            if let Some(text) = result.content.as_ref().and_then(|c| c.as_text()) {
                let cut: String = text.chars().take(RESULT_CHARS).collect();
                out.push_str(&format!("<- {cut}\n"));
            }
        }
        out.push('\n');
    }
    out
}

/// One reason a writer gave.
#[derive(Deserialize)]
struct Written {
    step: u64,
    reason: String,
}

/// What a writer left for one correction.
#[derive(Deserialize)]
struct WrittenReasons {
    #[serde(default)]
    reasons: Vec<Written>,
}

/// Make the reasons the collection at `reasons` holds for `conversation`
/// (a correction of the session file `name`) the words of its actions, and
/// say which were refused and why. A correction the collection holds nothing
/// for, or nothing readable, is left as it happened.
pub fn state_reasons(
    reasons: &Path,
    name: &str,
    conversation: &mut Trajectory,
) -> Vec<(u64, ReasonRefused)> {
    let written = correction_item(name, conversation)
        .and_then(|item| std::fs::read(bound_files(reasons).join(item).join(REASONS_FILE)).ok())
        .and_then(|bytes| serde_json::from_slice::<WrittenReasons>(&bytes).ok())
        .map(|w| w.reasons)
        .unwrap_or_default();
    written
        .iter()
        .filter_map(|w| {
            state_reason(conversation, w.step, &w.reason)
                .err()
                .map(|why| (w.step, why))
        })
        .collect()
}
