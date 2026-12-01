// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets that leave the building
// in the formats other trainers and hubs read, without mangling a record or
// leaking what a teacher alone was shown, for its clients. If your team
// needs expertise in portable fine-tuning datasets then you can procure our
// services by sending an email to info@swedishembedded.com.

//! A chat dataset's records as lines of the portable formats.
//!
//! Brain's `generic-messages-v2` is the authority a chat dataset is trained
//! from; these are projections of it for other readers:
//!
//! * [`ExportFormat::MessagesJsonl`] is OpenAI's chat fine-tuning lines,
//!   `{"messages":[{"role","content"}...],"tools":[...]}`, tool calls and
//!   tool results as that format writes them. An assistant turn the record
//!   does not supervise is written with `weight: 0` (and a supervised one
//!   with `weight: 1`) when any assistant turn is unsupervised; otherwise no
//!   weights are written.
//! * [`ExportFormat::Alpaca`] is `{"instruction","input","output"}` (and
//!   `system` when the record opens with one), for a record that is one
//!   user request answered by one supervised assistant turn.
//! * [`ExportFormat::Sharegpt`] is `{"conversations":[{"from","value"}...]}`
//!   with the roles `system`, `human` and `gpt`. The format has no mask, so
//!   every `gpt` turn is trained on: a record with an unsupervised assistant
//!   turn cannot be held.
//! * [`ExportFormat::TextJsonl`] is `{"text"}` lines, the one format a raw
//!   text dataset (continued pretraining, brain's `text` records) is held
//!   by, and the only one: a text has no conversation to write as turns, and
//!   no turn is made up for it. A conversation is no text, and is left out of
//!   it.
//!
//! Only a supervised assistant turn is ever an output; whatever is
//! unsupervised stays context. A record a format cannot hold is
//! [`LeftOut`] with the reason, never written changed into something else.
//! Only the conversation is read from a dataset line: its metadata, sampled
//! tokens and the context only a teacher was shown ([`ChatRecord`] does not
//! declare them) are never in an export.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::chat::WireMessage;

/// A portable format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ExportFormat {
    /// OpenAI chat fine-tuning lines.
    #[serde(rename = "messages-jsonl")]
    MessagesJsonl,
    /// Instruction, input and output.
    #[serde(rename = "alpaca")]
    Alpaca,
    /// Conversations of `from` and `value`.
    #[serde(rename = "sharegpt")]
    Sharegpt,
    /// Lines of `text`, for a raw text dataset.
    #[serde(rename = "text-jsonl")]
    TextJsonl,
}

impl ExportFormat {
    /// Every format, in the order they are written.
    pub const ALL: [ExportFormat; 4] = [
        Self::MessagesJsonl,
        Self::Alpaca,
        Self::Sharegpt,
        Self::TextJsonl,
    ];

    /// The formats a conversation is written in.
    pub const CONVERSATIONS: [ExportFormat; 3] =
        [Self::MessagesJsonl, Self::Alpaca, Self::Sharegpt];

    /// The name the format goes by in parameters and file names.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::MessagesJsonl => "messages-jsonl",
            Self::Alpaca => "alpaca",
            Self::Sharegpt => "sharegpt",
            Self::TextJsonl => "text-jsonl",
        }
    }
}

/// Why a record is not in an export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeftOut {
    /// The line is not a conversation (a preference pair, a judged completion,
    /// a raw text).
    NotAConversation,
    /// The line is not a raw text: the format holds texts, and a
    /// conversation is none.
    NotRawText,
    /// The record is an attempt with a reward: a policy's sample, not a
    /// demonstration to imitate.
    RewardedAttempt,
    /// The record supervises no assistant turn.
    NoSupervisedTurn,
    /// The record supervises a turn that is not an assistant's.
    SupervisedContext,
    /// The record has several supervised turns and the format holds one.
    SeveralSupervisedTurns,
    /// The record has an assistant turn it does not supervise and the format
    /// has no mask to say so.
    UnsupervisedAssistantTurn,
    /// The record has tools, tool calls or tool results the format cannot
    /// write.
    Tools,
    /// The record has images.
    Images,
    /// The record has no user turn to be the request.
    NoUserTurn,
    /// The record has turns around its request and answer the format has no
    /// place for.
    ExtraTurns,
}

impl LeftOut {
    /// The reason as it is counted in a manifest.
    #[must_use]
    pub fn name(self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default()
    }
}

/// What an export reads of a chat dataset line: the conversation, its tools
/// and whether it is a rewarded attempt.
#[derive(Clone, Debug, Deserialize)]
pub struct ChatRecord {
    messages: Vec<WireMessage>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    reward: Option<f64>,
}

impl ChatRecord {
    /// The record of one line of a chat dataset.
    ///
    /// # Errors
    /// [`LeftOut::NotAConversation`]: the line has no messages.
    pub fn parse(line: &str) -> Result<Self, LeftOut> {
        serde_json::from_str(line).map_err(|_| LeftOut::NotAConversation)
    }

    /// The conversation.
    #[must_use]
    pub fn messages(&self) -> &[WireMessage] {
        &self.messages
    }
}

/// `record` as one line of `format`.
///
/// # Errors
/// Why the format cannot hold the record.
pub fn export_line(record: &ChatRecord, format: ExportFormat) -> Result<String, LeftOut> {
    if format == ExportFormat::TextJsonl {
        return Err(LeftOut::NotRawText);
    }
    let supervised = supervised_turn_count(record)?;
    let value = match format {
        ExportFormat::MessagesJsonl => messages_line(record),
        ExportFormat::Alpaca => alpaca_line(record, supervised)?,
        ExportFormat::Sharegpt => sharegpt_line(record)?,
        ExportFormat::TextJsonl => unreachable!("refused above"),
    };
    Ok(value.to_string())
}

/// What a raw text dataset line holds beside its provenance: the text.
#[derive(Deserialize)]
struct TextRecord {
    text: String,
}

/// One line of a dataset, whatever it holds, as one line of `format`.
///
/// # Errors
/// Why the format cannot hold the record: a text in a conversation format is
/// [`LeftOut::NotAConversation`], a conversation in [`ExportFormat::TextJsonl`]
/// [`LeftOut::NotRawText`], and a conversation as [`export_line`] says.
pub fn export_dataset_line(line: &str, format: ExportFormat) -> Result<String, LeftOut> {
    match (serde_json::from_str::<TextRecord>(line), format) {
        (Ok(record), ExportFormat::TextJsonl) => Ok(json!({ "text": record.text }).to_string()),
        (Ok(_), _) => Err(LeftOut::NotAConversation),
        (Err(_), ExportFormat::TextJsonl) => Err(LeftOut::NotRawText),
        (Err(_), _) => export_line(&ChatRecord::parse(line)?, format),
    }
}

/// How many turns the record supervises, once it is known to be a
/// demonstration of assistant turns every format can start from.
fn supervised_turn_count(record: &ChatRecord) -> Result<usize, LeftOut> {
    if record.reward.is_some() {
        return Err(LeftOut::RewardedAttempt);
    }
    if record.messages.iter().any(|m| !m.images.is_empty()) {
        return Err(LeftOut::Images);
    }
    let supervised = record.messages.iter().filter(|m| m.train);
    if supervised.clone().any(|m| m.role != "assistant") {
        return Err(LeftOut::SupervisedContext);
    }
    match supervised.count() {
        0 => Err(LeftOut::NoSupervisedTurn),
        n => Ok(n),
    }
}

fn has_tools(record: &ChatRecord) -> bool {
    !record.tools.is_empty()
        || record
            .messages
            .iter()
            .any(|m| m.role == "tool" || !m.tool_calls.is_empty())
}

/// OpenAI's chat lines: the tools and tool calls as that format writes them
/// and, when some assistant turn is context, a weight on every assistant
/// turn that says which are trained.
fn messages_line(record: &ChatRecord) -> Value {
    let weighted = record
        .messages
        .iter()
        .any(|m| m.role == "assistant" && !m.train);
    let messages: Vec<Value> = record
        .messages
        .iter()
        .map(|m| {
            let mut out = json!({ "role": m.role, "content": m.content });
            if !m.tool_calls.is_empty() {
                out["tool_calls"] = json!(m.tool_calls);
            }
            if let Some(id) = &m.tool_call_id {
                out["tool_call_id"] = json!(id);
            }
            if weighted && m.role == "assistant" {
                out["weight"] = json!(u8::from(m.train));
            }
            out
        })
        .collect();
    let mut line = json!({ "messages": messages });
    if !record.tools.is_empty() {
        line["tools"] = json!(record.tools);
    }
    line
}

/// The instruction a user turn is, the output the one supervised turn is,
/// and the opening system turn when there is one.
fn alpaca_line(record: &ChatRecord, supervised: usize) -> Result<Value, LeftOut> {
    if has_tools(record) {
        return Err(LeftOut::Tools);
    }
    if supervised > 1 {
        return Err(LeftOut::SeveralSupervisedTurns);
    }
    let at = record
        .messages
        .iter()
        .position(|m| m.train)
        .ok_or(LeftOut::NoSupervisedTurn)?;
    if at + 1 != record.messages.len() {
        return Err(LeftOut::ExtraTurns);
    }
    let before = &record.messages[..at];
    let (system, request) = match before {
        [first, rest @ ..] if first.role == "system" => (Some(first), rest),
        all => (None, all),
    };
    let [request] = request else {
        return Err(if request.iter().any(|m| m.role == "user") {
            LeftOut::ExtraTurns
        } else {
            LeftOut::NoUserTurn
        });
    };
    if request.role != "user" {
        return Err(LeftOut::NoUserTurn);
    }
    let mut line = json!({
        "instruction": request.content,
        "input": "",
        "output": record.messages[at].content,
    });
    if let Some(system) = system {
        line["system"] = json!(system.content);
    }
    Ok(line)
}

/// ShareGPT's conversations: no tools, no mask, so every assistant turn is
/// one the record supervises.
fn sharegpt_line(record: &ChatRecord) -> Result<Value, LeftOut> {
    if has_tools(record) {
        return Err(LeftOut::Tools);
    }
    if record
        .messages
        .iter()
        .any(|m| m.role == "assistant" && !m.train)
    {
        return Err(LeftOut::UnsupervisedAssistantTurn);
    }
    if !record.messages.iter().any(|m| m.role == "user") {
        return Err(LeftOut::NoUserTurn);
    }
    let conversations: Vec<Value> = record
        .messages
        .iter()
        .map(|m| {
            let from = match m.role.as_str() {
                "user" => "human",
                "assistant" => "gpt",
                other => other,
            };
            json!({ "from": from, "value": m.content })
        })
        .collect();
    Ok(json!({ "conversations": conversations }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(messages: Value, extra: Value) -> ChatRecord {
        let mut record = json!({ "messages": messages });
        for (key, value) in extra.as_object().into_iter().flatten() {
            record[key] = value.clone();
        }
        ChatRecord::parse(&record.to_string()).unwrap()
    }

    fn turn(role: &str, content: &str, train: bool) -> Value {
        json!({ "role": role, "content": content, "train": train })
    }

    /// One request, one supervised answer, under a system turn.
    fn answered() -> ChatRecord {
        line(
            json!([
                turn("system", "You help.", false),
                turn("user", "At what speed does the pump run?", false),
                turn("assistant", "1450 rpm", true),
            ]),
            json!({}),
        )
    }

    fn parsed(record: &ChatRecord, format: ExportFormat) -> Value {
        serde_json::from_str(&export_line(record, format).unwrap()).unwrap()
    }

    /// Each format writes the turns of the record: the same roles and words.
    #[test]
    fn each_line_parses_back_to_the_turns_of_its_record() {
        let record = answered();
        let messages = parsed(&record, ExportFormat::MessagesJsonl);
        let turns: Vec<(&str, &str)> = messages["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
            .collect();
        assert_eq!(
            turns,
            [
                ("system", "You help."),
                ("user", "At what speed does the pump run?"),
                ("assistant", "1450 rpm")
            ]
        );
        assert!(messages["messages"][2].get("weight").is_none());

        let alpaca = parsed(&record, ExportFormat::Alpaca);
        assert_eq!(
            alpaca,
            json!({
                "instruction": "At what speed does the pump run?", "input": "",
                "output": "1450 rpm", "system": "You help."
            })
        );

        let sharegpt = parsed(&record, ExportFormat::Sharegpt);
        assert_eq!(
            sharegpt,
            json!({ "conversations": [
                { "from": "system", "value": "You help." },
                { "from": "human", "value": "At what speed does the pump run?" },
                { "from": "gpt", "value": "1450 rpm" },
            ]})
        );
    }

    /// An unsupervised assistant turn stays context: weighted zero where the
    /// format has a weight, and a record the format cannot mask is left out.
    #[test]
    fn only_supervised_assistant_turns_are_outputs() {
        let record = line(
            json!([
                turn("user", "Hello?", false),
                turn("assistant", "Hi, what do you need?", false),
                turn("user", "The pump speed.", false),
                turn("assistant", "1450 rpm", true),
            ]),
            json!({}),
        );
        let messages = parsed(&record, ExportFormat::MessagesJsonl);
        assert_eq!(messages["messages"][1]["weight"], 0);
        assert_eq!(messages["messages"][3]["weight"], 1);
        assert_eq!(
            export_line(&record, ExportFormat::Alpaca),
            Err(LeftOut::ExtraTurns)
        );
        assert_eq!(
            export_line(&record, ExportFormat::Sharegpt),
            Err(LeftOut::UnsupervisedAssistantTurn)
        );
    }

    #[test]
    fn several_supervised_turns_are_held_by_the_formats_that_can() {
        let record = line(
            json!([
                turn("user", "Hello?", false),
                turn("assistant", "Hi.", true),
                turn("user", "The pump speed.", false),
                turn("assistant", "1450 rpm", true),
            ]),
            json!({}),
        );
        assert!(export_line(&record, ExportFormat::MessagesJsonl).is_ok());
        assert!(export_line(&record, ExportFormat::Sharegpt).is_ok());
        assert_eq!(
            export_line(&record, ExportFormat::Alpaca),
            Err(LeftOut::SeveralSupervisedTurns)
        );
    }

    #[test]
    fn tools_are_written_where_the_format_has_them_and_left_out_elsewhere() {
        let tool = json!({ "type": "function", "function": { "name": "read", "parameters": {} } });
        let record = line(
            json!([
                turn("user", "Read it.", false),
                {
                    "role": "assistant", "content": "", "train": true,
                    "tool_calls": [{ "id": "c1", "type": "function",
                        "function": { "name": "read", "arguments": "{}" } }]
                },
                { "role": "tool", "content": "text", "train": false, "tool_call_id": "c1" },
                turn("assistant", "It says text.", true),
            ]),
            json!({ "tools": [tool] }),
        );
        let messages = parsed(&record, ExportFormat::MessagesJsonl);
        assert_eq!(messages["tools"][0]["function"]["name"], "read");
        assert_eq!(messages["messages"][1]["tool_calls"][0]["id"], "c1");
        assert_eq!(messages["messages"][2]["tool_call_id"], "c1");
        for format in [ExportFormat::Alpaca, ExportFormat::Sharegpt] {
            assert_eq!(export_line(&record, format), Err(LeftOut::Tools));
        }
    }

    /// A continued-pretraining record has no request: only the format that
    /// needs none holds it.
    #[test]
    fn a_text_with_no_request_is_held_by_messages_alone() {
        let record = line(json!([turn("assistant", "A whole text.", true)]), json!({}));
        assert!(export_line(&record, ExportFormat::MessagesJsonl).is_ok());
        for format in [ExportFormat::Alpaca, ExportFormat::Sharegpt] {
            assert_eq!(export_line(&record, format), Err(LeftOut::NoUserTurn));
        }
    }

    #[test]
    fn what_is_not_a_demonstration_is_left_out_with_its_reason() {
        let pair = r#"{"prompt":[{"role":"user","content":"hi"}],"chosen":{"role":"assistant","content":"a"},"rejected":{"role":"assistant","content":"b"}}"#;
        assert_eq!(
            ChatRecord::parse(pair).unwrap_err(),
            LeftOut::NotAConversation
        );
        let rewarded = line(
            json!([turn("user", "q", false), turn("assistant", "a", true)]),
            json!({ "reward": 0.0 }),
        );
        let unsupervised = line(
            json!([turn("user", "q", false), turn("assistant", "a", false)]),
            json!({}),
        );
        let trained_on_user = line(
            json!([turn("user", "q", true), turn("assistant", "a", true)]),
            json!({}),
        );
        for format in ExportFormat::CONVERSATIONS {
            assert_eq!(
                export_line(&rewarded, format),
                Err(LeftOut::RewardedAttempt)
            );
            assert_eq!(
                export_line(&unsupervised, format),
                Err(LeftOut::NoSupervisedTurn)
            );
            assert_eq!(
                export_line(&trained_on_user, format),
                Err(LeftOut::SupervisedContext)
            );
        }
    }

    /// What only a teacher was shown, and everything a line carries beside
    /// its conversation, is never read, so never written.
    #[test]
    fn no_line_carries_what_only_a_teacher_was_shown() {
        let record = line(
            json!([
                turn("user", "Pump speed?", false),
                turn("assistant", "1450 rpm", true)
            ]),
            json!({
                "teacher_context": { "at": 1, "messages": [{ "role": "user", "content": "SECRET EVIDENCE" }] },
                "metadata": { "note": "SECRET METADATA" },
                "tokenizer_digest": "SECRET DIGEST",
            }),
        );
        for format in ExportFormat::CONVERSATIONS {
            let written = export_line(&record, format).unwrap();
            assert!(!written.contains("SECRET"), "{format:?}: {written}");
        }
    }

    /// A raw text is held by `text-jsonl` alone, as its text and nothing
    /// else; the conversation formats leave it out, and the text format
    /// leaves a conversation out, each counted under its reason.
    #[test]
    fn a_raw_text_is_held_by_the_text_format_alone() {
        let text = json!({ "text": "The pump runs at 1450 rpm.", "metadata": { "note": "SECRET METADATA" } })
            .to_string();
        let written = export_dataset_line(&text, ExportFormat::TextJsonl).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&written).unwrap(),
            json!({ "text": "The pump runs at 1450 rpm." })
        );
        for format in ExportFormat::CONVERSATIONS {
            assert_eq!(
                export_dataset_line(&text, format),
                Err(LeftOut::NotAConversation),
                "{format:?}"
            );
        }
        let conversation =
            json!({ "messages": [turn("user", "q", false), turn("assistant", "a", true)] })
                .to_string();
        assert_eq!(
            export_dataset_line(&conversation, ExportFormat::TextJsonl),
            Err(LeftOut::NotRawText)
        );
        for format in ExportFormat::CONVERSATIONS {
            assert!(
                export_dataset_line(&conversation, format).is_ok(),
                "{format:?}"
            );
        }
    }
}
