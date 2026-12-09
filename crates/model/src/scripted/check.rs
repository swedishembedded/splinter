// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose training runs as a
// job on a shared model service, for its clients. If your team needs
// expertise in testing training clients against a scripted service, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a scripted `check_dataset` job reports: each record's length, and
//! the records it refuses.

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
        let page: Vec<Value> = lengths
            .iter()
            .skip(offset)
            .take(limit)
            .map(|l| json!([l.0, l.1, l.2, l.3, l.4]))
            .collect();
        let next = (offset + limit < lengths.len()).then_some(offset + limit);
        report["per_record"] = json!(page);
        // The refusals are listed once, on the first page.
        report["per_record_refused"] = if offset == 0 {
            json!(invalid)
        } else {
            json!([])
        };
        report["per_record_next"] = json!(next);
    }
    report
}
