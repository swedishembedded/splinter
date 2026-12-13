// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements command-line tools whose every report a
// script can read as data, for its clients. If your team needs expertise in
// machine-readable interfaces for learning systems, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The forms a report is printed in: text, JSON or YAML.

use serde::Serialize;

/// How a command prints what it reports: as text for a person, or as the
/// report itself in a machine-readable form. JSON and YAML carry the same
/// value with the same field names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    /// Text for a person.
    #[default]
    Text,
    /// One JSON document (`--json`).
    Json,
    /// One YAML document (`--yaml`).
    Yaml,
}

impl Format {
    /// The format the global flags ask for; clap refuses both at once.
    pub fn from_flags(json: bool, yaml: bool) -> Self {
        match (json, yaml) {
            (true, _) => Self::Json,
            (false, true) => Self::Yaml,
            (false, false) => Self::Text,
        }
    }

    /// Whether the report is printed as data rather than as text.
    pub fn machine(self) -> bool {
        self != Self::Text
    }

    /// `value` as one document of this format (pretty JSON for text, which
    /// only reports that print their data verbatim ask for).
    pub fn document(self, value: &impl Serialize) -> Result<String, String> {
        match self {
            Self::Yaml => serde_yaml::to_string(value).map_err(|e| e.to_string()),
            Self::Json | Self::Text => serde_json::to_string_pretty(value)
                .map(|text| text + "\n")
                .map_err(|e| e.to_string()),
        }
    }

    /// `value` as one record of a stream: a compact JSON line, or a YAML
    /// document opened by `---` so a stream of them parses as documents.
    pub fn record(self, value: &impl Serialize) -> Result<String, String> {
        match self {
            Self::Yaml => serde_yaml::to_string(value)
                .map(|text| format!("---\n{text}"))
                .map_err(|e| e.to_string()),
            Self::Json | Self::Text => serde_json::to_string(value)
                .map(|line| line + "\n")
                .map_err(|e| e.to_string()),
        }
    }

    /// The flag that asks for this format, for messages.
    fn noun(self) -> &'static str {
        match self {
            Self::Yaml => "YAML",
            Self::Json | Self::Text => "JSON",
        }
    }

    /// Prints `value` as one document of this format on stdout.
    pub fn print(self, value: &impl Serialize) {
        match self.document(value) {
            Ok(text) => print!("{text}"),
            // Every report is plain data; one that cannot be serialized is
            // a bug worth seeing rather than hiding.
            Err(e) => eprintln!(
                "splinter: the report could not be written as {}: {e}",
                self.noun()
            ),
        }
    }

    /// Prints `value` as one record of a stream on stdout.
    pub fn print_record(self, value: &impl Serialize) {
        match self.record(value) {
            Ok(text) => print!("{text}"),
            Err(e) => eprintln!(
                "splinter: the report could not be written as {}: {e}",
                self.noun()
            ),
        }
    }
}
