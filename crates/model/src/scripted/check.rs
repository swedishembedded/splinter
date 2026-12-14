// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose training runs as a
// job on a shared model service, for its clients. If your team needs
// expertise in testing training clients against a scripted service, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a scripted `check_dataset` job reports: each record's length, the
//! records it refuses and, with `render`, each record rendered as runs of
//! one loss-mask value (a message's text, its characters as its tokens),
//! a page closing before it carries more than the script's rendering bytes.

use serde_json::{json, Value};

use crate::scripted::jobs::JobScript;

/// The record lengths `check_dataset` reports for the dataset of `params`.
pub(crate) fn check(script: &JobScript, params: &Value) -> Value {
    let hex = params["dataset_digest"].as_str().unwrap_or_default();
    let text = std::fs::read_to_string(script.store.join(hex)).unwrap_or_default();
    let kind = params["kind"].as_str().unwrap_or("chat");
    let max_block = params["max_block"].as_u64().unwrap_or(8192) as usize;
    let chars = |m: &Value| m["content"].as_str().map_or(0, |c| c.chars().count());
    let (mut lengths, mut invalid, mut over) = (Vec::new(), Vec::new(), Vec::new());
    let mut renderings = Vec::new();
    let mut records = 0usize;
    for (index, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        records += 1;
        let line_no = index + 1;
        let record: Value = serde_json::from_str(line).unwrap_or_default();
        if kind == "chat"
            && script
                .refuse_records_containing
                .as_deref()
                .is_some_and(|marker| line.contains(marker))
        {
            invalid.push(json!({"line": line_no, "error": "the scripted trainer refuses this record", "rule": "scripted", "field": null}));
            continue;
        }
        let measured = match kind {
            // The text and the separator the trainer ends it with, all trained.
            "text" => record["text"]
                .as_str()
                .filter(|_| record.get("messages").is_none())
                .map(|text| (0, text.chars().count() + 1, 1usize)),
            "chat" => record["messages"].as_array().map(|messages| {
                let trained: usize = messages
                    .iter()
                    .filter(|m| m["train"] == true)
                    .map(chars)
                    .sum();
                let prompt: usize = messages
                    .iter()
                    .filter(|m| m["train"] != true)
                    .map(chars)
                    .sum();
                (prompt, trained, 1usize)
            }),
            "preference" => (record.get("chosen").is_some() && record.get("rejected").is_some())
                .then(|| (line.chars().count(), 0, 2)),
            "feedback" => (record.get("completion").is_some() && record["desirable"].is_boolean())
                .then(|| (line.chars().count(), 0, 1)),
            _ => record.get("subject").map(|_| (0, 0, 1)),
        };
        match measured {
            Some((prompt, trained, examples)) => {
                if prompt + trained > max_block {
                    over.push(line_no);
                }
                lengths.push((line_no, prompt + trained, prompt, trained, examples));
                renderings.push(segments(&record));
            }
            None => invalid.push(json!({"line": line_no, "error": format!("not a {kind} record"), "rule": null, "field": null})),
        }
    }
    let spread = |values: Vec<usize>| {
        let mut values = values;
        values.sort_unstable();
        let total: usize = values.iter().sum();
        let at = |q: f64| {
            values
                .get(((q * values.len() as f64).ceil() as usize).clamp(1, values.len().max(1)) - 1)
                .copied()
                .unwrap_or(0)
        };
        json!({"total": total, "min": values.first().copied().unwrap_or(0),
               "mean": if values.is_empty() { 0.0 } else { total as f64 / values.len() as f64 },
               "p50": at(0.5), "p90": at(0.9), "p99": at(0.99), "max": values.last().copied().unwrap_or(0)})
    };
    let examples: usize = lengths.iter().map(|l| l.4).sum();
    let mut report = json!({
        "kind": kind, "records": records, "valid_records": lengths.len(), "examples": examples,
        "tokens": spread(lengths.iter().map(|l| l.1).collect()),
        "supervised_tokens": spread(lengths.iter().map(|l| l.3).collect()),
        "examples_without_supervision": lengths.iter().filter(|l| kind == "chat" && l.3 == 0).count(),
        "max_block": max_block, "over_max_block": over.len(), "over_max_block_lines": over,
        "invalid_total": invalid.len(), "invalid": invalid.clone(), "listed_at_most": 20,
    });
    if params["per_record"] == true {
        let offset = params["offset"].as_u64().unwrap_or(0) as usize;
        let limit = params["limit"].as_u64().unwrap_or(50_000) as usize;
        let render = params["render"] == true;
        let cap = script.render_bytes_at_most.unwrap_or(4 << 20);
        let (mut page, mut rendered, mut bytes) = (Vec::new(), Vec::new(), 0usize);
        for (l, segments) in lengths.iter().zip(&renderings).skip(offset).take(limit) {
            if render {
                let size: usize = segments
                    .iter()
                    .map(|s| s["text"].as_str().map_or(0, str::len) + 48)
                    .sum();
                if !page.is_empty() && bytes + size > cap {
                    break;
                }
                bytes += size;
                rendered.push(if size > cap {
                    json!({"line": l.0, "examples": [], "omitted_bytes": size})
                } else {
                    json!({"line": l.0, "examples": [{"segments": segments}]})
                });
            }
            page.push(json!([l.0, l.1, l.2, l.3, l.4]));
            // A record larger than the cap fills its page alone.
            if render && bytes > cap {
                break;
            }
        }
        let next = (offset + page.len() < lengths.len()).then_some(offset + page.len());
        report["per_record"] = json!(page);
        // The refusals are listed once, on the first page.
        report["per_record_refused"] = if offset == 0 {
            json!(invalid)
        } else {
            json!([])
        };
        report["per_record_next"] = json!(next);
        if render {
            report["per_record_rendered"] = json!(rendered);
            report["render_bytes_at_most"] = json!(cap);
        }
    }
    report
}

/// A chat record's messages as runs of one loss-mask value: each run's text,
/// its characters as its tokens, and whether they are supervised.
fn segments(record: &Value) -> Vec<Value> {
    let mut runs: Vec<Value> = Vec::new();
    for message in record["messages"].as_array().into_iter().flatten() {
        let text = message["content"].as_str().unwrap_or_default();
        let trained = message["train"] == true;
        match runs.last_mut() {
            Some(run) if run["trained"] == trained => {
                let joined = format!("{}{text}", run["text"].as_str().unwrap_or_default());
                run["tokens"] = json!(joined.chars().count());
                run["text"] = json!(joined);
            }
            _ => {
                runs.push(json!({"text": text, "tokens": text.chars().count(), "trained": trained}))
            }
        }
    }
    runs
}
