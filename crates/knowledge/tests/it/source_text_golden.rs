// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements source intake whose every reading of a
// document is reproducible byte for byte, for its clients. If your team needs
// expertise in training-data provenance, you can procure our services by
// sending an email to info@swedishembedded.com.

//! What every reader of a stored source part makes of the same sources,
//! pinned: each text part as the generator is shown it (its identity, label,
//! sections and sentences), the skill graph's section index, the survey, the
//! retrieval passages, the concepts and evidence sections of tasks whose
//! spans fall before, inside and after sections, and the material a teacher
//! is shown of them. A change to how a part is read as text, which parts are
//! text, or which section a span falls in shows here as one.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use serde_json::{json, Value};
use splinter_core::clock::FixedClock;
use splinter_core::experience::{Environment, Span, Task};
use splinter_core::source::{CapturedSource, Origin, PartContent, PartRef, SourceId};
use splinter_knowledge::concepts::ConceptResolver;
use splinter_knowledge::material::teacher_material;
use splinter_knowledge::retrieve::passages;
use splinter_knowledge::skills::section_index;
use splinter_knowledge::source_text::SourceText;
use splinter_knowledge::survey::survey;
use splinter_store::sources::SourceStore;
use splinter_store::StateRoot;

const GOLDEN: &str = include_str!("../fixtures/source_text.golden.json");

const AT: &str = "2026-10-01T00:00:00.000Z";

const NOTES: &str = "The pump starts when the tank is below 20 percent.\n\n\
    It stops at 95 percent. A float switch decides both.\n\n\n\
    Service it every 6 months, or after 400 hours of running, whichever comes first.\n";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn corpus() -> Vec<(String, String)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/material/corpus");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    files
        .into_iter()
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read_to_string(&path).unwrap())
        })
        .collect()
}

fn part(name: &str, media_type: &str, bytes: &[u8]) -> PartContent {
    PartContent {
        name: name.into(),
        media_type: media_type.into(),
        bytes: bytes.to_vec(),
    }
}

/// A repository of the fixture corpus with a plain text and a picture, a
/// document, and a command's output: three origins, three media types.
fn sources(store: &SourceStore) -> Vec<SourceId> {
    let clock = FixedClock::new(AT);
    let mut tree: Vec<PartContent> = corpus()
        .iter()
        .map(|(name, text)| part(&format!("corpus/{name}"), "text/markdown", text.as_bytes()))
        .collect();
    tree.push(part("notes.txt", "text/plain", NOTES.as_bytes()));
    tree.push(part(
        "logo.png",
        "image/png",
        &[0x89, b'P', b'N', b'G', 0, 1, 2],
    ));
    tree.sort_by(|a, b| a.name.cmp(&b.name));
    let captured = [
        CapturedSource::new(
            Origin::Repository {
                path: "/fixtures/plant".into(),
                revision: None,
                skipped: Vec::new(),
            },
            tree,
            &clock,
        ),
        CapturedSource::new(
            Origin::Document {
                path: "/manuals/notes.md".into(),
            },
            vec![part("notes.md", "text/markdown", NOTES.as_bytes())],
            &clock,
        ),
        CapturedSource::new(
            Origin::Command {
                argv: vec!["pumpctl".into(), "--help".into()],
                cwd: "/".into(),
                exit_code: Some(0),
                timed_out: false,
                stdout_truncated: false,
                stderr_truncated: false,
            },
            vec![part("stdout", "text/plain", NOTES.as_bytes())],
            &clock,
        ),
    ];
    captured
        .into_iter()
        .map(|c| store.put_source(&c.unwrap()).unwrap())
        .collect()
}

/// Tasks whose single span starts at `offsets` of each text part: before
/// the first section, at and inside sections, and past the last.
fn tasks(store: &SourceStore, ids: &[SourceId]) -> Vec<Task> {
    let mut out = Vec::new();
    for id in ids {
        let source = store.get_source(id).unwrap();
        for found in &source.parts {
            let len = found.bytes;
            for start in [0, 3, len / 3, len / 2, len.saturating_sub(2)] {
                let span = Span::in_part(
                    PartRef {
                        source: id.clone(),
                        name: found.name.clone(),
                    },
                    found.content.clone(),
                    start,
                    (start + 12).min(len),
                )
                .unwrap();
                out.push(
                    Task::new(
                        "recall",
                        vec![span],
                        Environment::new(Environment::CLOSED_BOOK, json!({})),
                        format!("About {} at {start}?", found.name),
                        Vec::new(),
                    )
                    .unwrap(),
                );
            }
        }
    }
    out
}

fn observed() -> Value {
    let scratch = Scratch(std::env::temp_dir().join(format!(
        "splinter-source-text-golden-{}",
        std::process::id()
    )));
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        &scratch.0,
    )));
    let ids = sources(&store);

    let mut texts = Vec::new();
    for id in &ids {
        for found in store.get_source(id).unwrap().parts {
            let entry = match SourceText::load(&store, id, &found.name) {
                Ok(text) => json!({
                    "part": found.name,
                    "identity": serde_json::to_value(text.identity()).unwrap(),
                    "label": text.identity().label(),
                    "sections": text.sections().iter().map(|s| [s.range.start, s.range.end]).collect::<Vec<_>>(),
                    "sentences": text.sentences(),
                }),
                Err(e) => json!({ "part": found.name, "refused": e.to_string() }),
            };
            texts.push(entry);
        }
    }

    let index: Vec<Value> = section_index(&store, &ids)
        .unwrap()
        .into_iter()
        .map(|(at, body)| json!([at.part, at.section, body.len()]))
        .collect();

    let surveyed = survey(&store, &ids).unwrap();
    let surveyed = json!({
        "parts": surveyed.parts,
        "text_bytes": surveyed.text_bytes,
        "sections": surveyed.sections,
        "advice_sections": surveyed.advice_sections,
        "judgment_sections": surveyed.judgment_sections,
        "names": surveyed.names,
        "excerpts": surveyed.excerpts,
    });

    let found: Vec<Value> = passages(&store, &ids)
        .unwrap()
        .into_iter()
        .map(|p| json!([p.part, p.section, p.range.start, p.range.end]))
        .collect();

    let mut resolver = ConceptResolver::new(store.clone());
    let grounded: Vec<Value> = tasks(&store, &ids)
        .iter()
        .map(|task| {
            json!({
                "instruction": task.instruction,
                "concepts": resolver.concepts(task).unwrap().iter().map(ToString::to_string).collect::<Vec<_>>(),
                "evidence_sections": resolver.evidence_sections(task).unwrap().iter().map(|s| json!([s.part, s.section])).collect::<Vec<_>>(),
                "material": teacher_material(&store, task).unwrap(),
            })
        })
        .collect();

    json!({
        "texts": texts,
        "section_index": index,
        "survey": surveyed,
        "passages": found,
        "tasks": grounded,
    })
}

#[test]
fn every_reader_of_a_stored_part_reads_the_same_sources_as_pinned() {
    let observed = observed();
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    if observed != golden {
        let actual = std::env::temp_dir().join("source_text.golden.actual.json");
        std::fs::write(
            &actual,
            serde_json::to_string_pretty(&observed).unwrap() + "\n",
        )
        .unwrap();
        panic!(
            "what a stored part reads as changed; what it is now is in {}",
            actual.display()
        );
    }
}
