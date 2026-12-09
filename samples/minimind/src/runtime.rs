// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agents trained to work through the tools a
// runtime offers them, for its clients. If your team needs expertise in
// agent tool use and its training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! What the agent runtime puts in a conversation, as sven writes it: the
//! tools it offers, a shell tool's result and the time notice that ends the
//! task and every tool result. The world's pretraining conversations imitate
//! it, the expert reads it and the episodes offer it.

use crate::template::ToolSig;

/// The tools as the pretraining conversations list them: sven's names, with
/// the arguments the episodes use, in the order its requests offer them.
#[must_use]
pub fn tool_sigs() -> Vec<ToolSig> {
    let sig = |name: &str, params: &[&str]| ToolSig {
        name: name.into(),
        params: params.iter().map(|p| (*p).to_string()).collect(),
    };
    vec![
        sig("read_file", &["path"]),
        sig("shell", &["shell_command"]),
        sig("write_file", &["path", "text"]),
    ]
}

/// A shell command's result as the agent's shell tool returns it: the
/// output, then its status line (the duration as a record states it).
#[must_use]
pub fn shell_result(stdout: &str, exit: i32) -> String {
    let status = format!("Exit: {exit} | Duration: 0.0s");
    let stdout = stdout.trim_end();
    if stdout.is_empty() {
        status
    } else {
        format!("{stdout}\n\n{status}")
    }
}

/// The line the agent runtime ends the task and every tool result with when
/// a run has `deadline_secs` (sven's wording, at the start of the run: a
/// small model's episode ends within its first minute), or nothing for a
/// run without a deadline.
#[must_use]
pub fn time_notice(deadline_secs: u64) -> String {
    if deadline_secs == 0 {
        return String::new();
    }
    let total = deadline_secs.div_ceil(60);
    format!("{TIME_PREFIX}0 of {total} min used, {total} min left{TIME_SUFFIX}")
}

const TIME_PREFIX: &str = "Time: ";
const TIME_SUFFIX: &str = "; leave time to verify and finish.";
const TIME_SEPARATOR: &str = "\n\n";

/// `text` with `notice` appended as the runtime appends it; `text` itself
/// for no notice.
#[must_use]
pub fn with_time_notice(text: &str, notice: &str) -> String {
    if notice.is_empty() {
        text.to_string()
    } else {
        format!("{text}{TIME_SEPARATOR}{notice}")
    }
}

/// `text` without the time notice the runtime appended, as the tool or the
/// person wrote it; `text` itself when it ends with none.
#[must_use]
pub fn without_time_notice(text: &str) -> &str {
    match text.rsplit_once(TIME_SEPARATOR) {
        Some((head, line)) if line.starts_with(TIME_PREFIX) && line.ends_with(TIME_SUFFIX) => head,
        _ => text,
    }
}
