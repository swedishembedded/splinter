// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose questions are
// kept as named, reviewable queries, for its clients. If your team needs
// expertise in reproducible machine-learning analysis, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The trials filter and sort in force as a saved view keeps them
//! (`splinter.view/v1`, in the trial filter grammar of `splinter query
//! trials`), and a saved view's listing and rows as the lines the
//! workbench shows.

use splinter_sdk::query::views::{ViewEntry, ViewResult};

use crate::sanitize::clean_line;

/// What a term with no saved form is refused with.
const KEPT: &str = "a saved view filters by passed, status, task, model, duration and tokens";

/// The workbench filter `text` in the trial filter grammar.
///
/// # Errors
/// A term has no form a saved view keeps (a bare word, a reward, a quoted
/// value, ...), named in the message.
pub fn filter(text: &str) -> Result<String, String> {
    let mut out = Vec::new();
    for token in text.split_whitespace() {
        out.push(term(token).ok_or_else(|| format!("`{token}` has no saved form: {KEPT}"))?);
    }
    Ok(out.join(" "))
}

fn term(token: &str) -> Option<String> {
    if token.contains('"') {
        return None;
    }
    let (negate, token) = match token.strip_prefix('!') {
        Some(rest) => (true, rest),
        None => (false, token),
    };
    let ops = [">=", "<=", "!=", ":", "=", ">", "<"];
    let (at, op) = token.char_indices().find_map(|(i, _)| {
        ops.iter()
            .find(|o| token[i..].starts_with(**o))
            .map(|o| (i, *o))
    })?;
    let (field, value) = (&token[..at], &token[at + op.len()..]);
    if value.is_empty() {
        return None;
    }
    // A negated equality is an inequality; a negated order has no form.
    let equal = match (op, negate) {
        (":" | "=", false) | ("!=", true) => Some(true),
        (":" | "=", true) | ("!=", false) => Some(false),
        _ => None,
    };
    let eq = |yes: bool| if yes { "=" } else { "!=" };
    match field {
        "status" => Some(format!("status{}{value}", eq(equal?))),
        "task" | "model" => Some(match (op, equal?) {
            (":", true) => format!("{field}~{value}"),
            (_, yes) => format!("{field}{}{value}", eq(yes)),
        }),
        "passed" => {
            let passed = match value.to_lowercase().as_str() {
                "yes" | "y" | "true" | "1" => true,
                "no" | "n" | "false" | "0" => false,
                _ => return None,
            };
            Some(format!(
                "grade{}{}",
                eq(equal?),
                if passed { "passed" } else { "failed" }
            ))
        }
        "duration" | "tokens" if !negate => {
            let value = if field == "tokens" {
                count(value)?
            } else if value.ends_with("ms") {
                return None;
            } else {
                value.to_owned()
            };
            Some(format!(
                "{field}{}{value}",
                if op == ":" { "=" } else { op }
            ))
        }
        _ => None,
    }
}

/// A count written with `k` or `M`, as a whole number.
fn count(value: &str) -> Option<String> {
    let (digits, scale) = match value.chars().last()? {
        'k' | 'K' => (&value[..value.len() - 1], 1e3),
        'M' => (&value[..value.len() - 1], 1e6),
        _ => (value, 1.0),
    };
    let n: f64 = digits.parse().ok()?;
    (n.is_finite() && n >= 0.0).then(|| format!("{}", (n * scale).round() as u64))
}

/// The trials sort in force (its column, and whether largest first) as a
/// saved view's sort columns; a column a view cannot sort by leaves none.
#[must_use]
pub fn sort(sort: Option<(&str, bool)>) -> Vec<String> {
    let Some((column, descending)) = sort else {
        return Vec::new();
    };
    let column = match column {
        "task" | "status" | "model" | "tokens" | "slot" => column,
        "passed" => "grade",
        "time" => "duration",
        _ => return Vec::new(),
    };
    vec![if descending {
        format!("-{column}")
    } else {
        column.to_owned()
    }]
}

/// The project's views, one line each.
#[must_use]
pub fn listing(entries: &[ViewEntry]) -> Vec<String> {
    if entries.is_empty() {
        return vec!["the project has no saved view (:save NAME saves the trials filter)".into()];
    }
    entries
        .iter()
        .map(|entry| match &entry.view {
            Ok(view) => {
                let kind = format!("{:?}", view.kind).to_lowercase();
                let mut line = format!("{}  {kind}", entry.name);
                if !view.runs.is_empty() {
                    line.push_str(&format!("  runs {}", view.runs.join(", ")));
                }
                for (label, value) in [("stage", &view.stage), ("filter", &view.filter)] {
                    if let Some(value) = value {
                        line.push_str(&format!("  {label} {value}"));
                    }
                }
                if !view.sort.is_empty() {
                    line.push_str(&format!("  sort {}", view.sort.join(",")));
                }
                clean_line(&line)
            }
            Err(why) => clean_line(&format!("{}  does not load: {why}", entry.name)),
        })
        .collect()
}

/// A view's rows: its columns, then one line per row, each run first.
#[must_use]
pub fn rows(result: &ViewResult) -> Vec<String> {
    let mut out = vec![clean_line(&result.columns.join("  "))];
    for row in &result.rows.items {
        let cells: Vec<String> = row
            .cells
            .iter()
            .map(|c| match c {
                serde_json::Value::Null => "n/m".to_owned(),
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect();
        out.push(clean_line(&cells.join("  ")));
    }
    if result.rows.next.is_some() {
        out.push(format!(
            "{} of {} rows shown; splinter query view run {} --page N reads the rest",
            result.rows.items.len(),
            result.rows.total,
            result.view.name
        ));
    }
    out
}
