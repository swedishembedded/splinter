// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in teaching models what your documents say and
// proving that they learned it, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The scripted services of the smoke run: one OpenAI-compatible endpoint
//! that plays the teacher, the judge and the student by the model name a
//! request names.
//!
//! - `scripted/teacher` proposes one recall task for each statement of the
//!   corpus (`facts.json`) that a request shows, and answers a task shown the
//!   passage it rests on with the reference;
//! - `scripted/judge` passes an answer that holds the reference and fails
//!   any other;
//! - `scripted/student` knows every third statement, is right every other
//!   time it is asked about the next, and says it cannot answer the rest (so
//!   some tasks are passed on some attempts and failed on others, as a
//!   preference dataset needs).
//!
//! Nothing here learns anything: the point is that the one workflow, run
//! against services that answer as a person would script them, makes every
//! dataset and export of the sample's corpus.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use splinter_sdk::model::scripted::endpoint::{Card, ScriptedEndpoint, Seen};

/// The model names the endpoint lists, one for each role.
pub const TEACHER: &str = "scripted/teacher";
pub const JUDGE: &str = "scripted/judge";
pub const STUDENT: &str = "scripted/student";

/// What a request to the teacher that asks for tasks says.
const PROPOSE: &str = "each asking for one fact the sections state";
/// What shows a request that it is open-book.
const EVIDENCE: &str = "Reference material:";
/// What a model that does not know says.
const NO_ANSWER: &str = "Nobody can say.";

/// One statement of the corpus, as `facts.json` lists it.
#[derive(Debug, Deserialize, Serialize)]
pub struct Fact {
    /// The document file that states it.
    pub document: String,
    /// The passage that states it.
    pub quote: String,
    /// The question it answers.
    pub question: String,
    /// What it is about.
    pub subject: String,
    /// The answer.
    pub reference: String,
}

/// The facts of `path`.
pub fn read_facts(path: &Path) -> Result<Vec<Fact>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    serde_json::from_str(&text).with_context(|| format!("{}: not a list of facts", path.display()))
}

/// The text between `after` and the next blank line of `shown`.
fn section<'a>(shown: &'a str, after: &str) -> &'a str {
    shown
        .split_once(after)
        .map_or("", |(_, rest)| {
            rest.split("\n\n").next().unwrap_or_default()
        })
        .trim()
}

/// How each role answers, from the statements of the corpus.
struct Script {
    facts: Vec<Fact>,
    /// How often the student was asked each statement.
    asked: Mutex<BTreeMap<usize, usize>>,
}

impl Script {
    fn fact_asked(&self, shown: &str) -> Option<(usize, &Fact)> {
        self.facts
            .iter()
            .enumerate()
            .find(|(_, fact)| shown.contains(&fact.question))
    }

    /// One task for each statement `shown` holds, citing the section of the
    /// request it is in.
    fn propose(&self, shown: &str) -> String {
        let tasks: Vec<_> = self
            .facts
            .iter()
            .filter_map(|fact| {
                let at = shown.find(&fact.quote)?;
                let position = shown[..at]
                    .matches("\"position\":")
                    .count()
                    .checked_sub(1)?;
                Some(json!({
                    "instruction": fact.question,
                    "subject": fact.subject,
                    "reference": fact.reference,
                    "evidence": [{ "section": position, "quote": fact.quote }],
                }))
            })
            .collect();
        json!({ "tasks": tasks }).to_string()
    }

    fn reply(&self, request: &Seen) -> String {
        let shown = request.last_user.as_str();
        match request.model.as_str() {
            TEACHER if shown.contains(EVIDENCE) => self
                .fact_asked(shown)
                .map_or(NO_ANSWER, |(_, fact)| fact.reference.as_str())
                .to_owned(),
            TEACHER if shown.contains(PROPOSE) => self.propose(shown),
            TEACHER => json!({ "tasks": [] }).to_string(),
            JUDGE => {
                if section(shown, "ANSWER:").contains(section(shown, "REFERENCE:")) {
                    "PASS it says what the reference says".into()
                } else {
                    "FAIL it does not".into()
                }
            }
            _ => {
                let Some((at, fact)) = self.fact_asked(shown) else {
                    return NO_ANSWER.into();
                };
                let mut asked = self.asked.lock().unwrap_or_else(|e| e.into_inner());
                let times = asked.entry(at).or_default();
                *times += 1;
                let knows = at.is_multiple_of(3) || (at % 3 == 1 && times.is_multiple_of(2));
                if knows {
                    fact.reference.clone()
                } else {
                    NO_ANSWER.into()
                }
            }
        }
    }
}

/// The endpoint, listening on a free loopback port and answering as the
/// script of `facts` says; it stops when dropped.
pub fn endpoint(facts: Vec<Fact>) -> ScriptedEndpoint {
    let script = Script {
        facts,
        asked: Mutex::default(),
    };
    ScriptedEndpoint::start(vec![
        Card::base(TEACHER),
        Card::base(JUDGE),
        Card::base(STUDENT),
    ])
    // The smoke run's connection names no credential, as a local one does not.
    .without_key()
    .with_reply(move |request| script.reply(request))
}
