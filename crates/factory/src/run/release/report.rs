// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose every refusal says why,
// for its clients. If your team needs expertise in release gates a reader can
// audit, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The release decision written for a person: what was promoted, and for each
//! candidate every gate with its decision and the reason, read from
//! `release.json` so that the report says what the record says.

use serde_json::Value;

/// A table cell: the text with the characters that would end the cell or the
/// row written out.
fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

/// The report of the release record `release`.
pub(super) fn report(release: &Value) -> String {
    let mut out = String::from("# Release\n\n");
    let promoted = release["promoted"].as_str();
    out.push_str(&match (promoted, release["promote"].as_bool()) {
        (Some(name), _) => format!("Promoted: {name}.\n"),
        (None, Some(false)) => {
            "Nothing was promoted: the run was asked for an experiment (`promote: false`).\n"
                .to_owned()
        }
        (None, _) => "Nothing was promoted: no candidate met every gate it needs.\n".to_owned(),
    });
    let mut named: Vec<&str> = Vec::new();
    for candidate in release["candidates"].as_array().into_iter().flatten() {
        let Some(name) = candidate["candidate"].as_str() else {
            continue;
        };
        // Every evaluation of a candidate lists the candidate's gates; one table is enough.
        if named.contains(&name) {
            continue;
        }
        named.push(name);
        out.push_str(&format!("\n## {name}\n\n"));
        out.push_str(&format!(
            "Eligible: {}.\n",
            if candidate["eligible"].as_bool() == Some(true) {
                "yes"
            } else {
                "no"
            }
        ));
        if let Some(alarm) = candidate["divergence"].as_str().filter(|a| *a != "steady") {
            out.push_str(&format!("Divergence alarm: {alarm}.\n"));
        }
        out.push_str("\n| gate | decision | reason |\n|---|---|---|\n");
        for (purpose, decision) in candidate["gates"].as_object().into_iter().flatten() {
            let reason = candidate["gate_reasons"][purpose.as_str()]
                .as_str()
                .unwrap_or_default();
            out.push_str(&format!(
                "| {purpose} | {} | {} |\n",
                cell(decision.as_str().unwrap_or_default()),
                cell(reason)
            ));
        }
        if let (Some(capability), Some(judged)) = (
            candidate["capability"].as_str(),
            candidate["requirements"].as_array(),
        ) {
            out.push_str(&format!(
                "\nCapability {capability}:\n\n| requirement | state | reason |\n|---|---|---|\n"
            ));
            for requirement in judged {
                out.push_str(&format!(
                    "| {} | {} | {} |\n",
                    cell(requirement["requirement"].as_str().unwrap_or_default()),
                    cell(requirement["state"].as_str().unwrap_or_default()),
                    cell(requirement["why"].as_str().unwrap_or_default())
                ));
            }
        }
    }
    out
}
