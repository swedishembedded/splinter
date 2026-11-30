// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements catalogues of verifiable task kinds that
// turn any body of documents into training tasks, for its clients. If your
// team needs expertise in synthetic task design for a document domain, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A task catalogue as a file (`splinter.task-catalogue/v1`).
//!
//! ```yaml
//! schema: splinter.task-catalogue/v1
//! name: manuals
//! include: [recall, explain]      # built-in kinds, by name
//! kinds:                          # kinds of the file's own
//!   - name: setpoint
//!     brief: "Write up to {count} questions, each asking for one setpoint ..."
//!     answer: text
//!     verifiers: [stated]
//! ```
//!
//! [`parse`] makes the file a [`Catalogue`] and reports every problem of it
//! at once: a kind that does not parse or is not consistent
//! ([`TaskKind::validate`]), a name used twice, an included name that is no
//! built-in kind. The JSON Schema of the file is generated from
//! [`CatalogueFile`].

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::kind::{Catalogue, TaskKind};

/// The schema every catalogue file names.
pub const CATALOGUE_SCHEMA: &str = "splinter.task-catalogue/v1";

/// A catalogue file as written.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogueFile {
    /// Always [`CATALOGUE_SCHEMA`].
    pub schema: String,
    /// The catalogue's name.
    pub name: String,
    /// Built-in kinds the catalogue holds, by name.
    #[serde(default)]
    pub include: Vec<String>,
    /// The kinds the file defines; each is checked on its own, so every
    /// problem of the file is reported.
    #[serde(default)]
    #[schemars(with = "Vec<TaskKind>")]
    pub kinds: Vec<serde_yaml::Value>,
}

/// The JSON Schema of a catalogue file, generated from [`CatalogueFile`].
#[must_use]
pub fn schema() -> schemars::Schema {
    schemars::schema_for!(CatalogueFile)
}

/// The file the schema is kept in under `schemas/factory/`.
pub const SCHEMA_FILE: &str = "splinter.task-catalogue.v1.schema.json";

/// Every problem of a catalogue file.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("{}", .0.join("; "))]
pub struct CatalogueError(pub Vec<String>);

/// The catalogue `text` states.
///
/// # Errors
/// Every problem of the file, in the order of the file.
pub fn parse(text: &str) -> Result<Catalogue, CatalogueError> {
    let file: CatalogueFile =
        serde_yaml::from_str(text).map_err(|e| CatalogueError(vec![e.to_string()]))?;
    let mut problems = Vec::new();
    if file.schema != CATALOGUE_SCHEMA {
        problems.push(format!(
            "schema is {:?}, not {CATALOGUE_SCHEMA}",
            file.schema
        ));
    }
    if file.name.trim().is_empty() {
        problems.push("the catalogue has no name".into());
    }
    if file.include.is_empty() && file.kinds.is_empty() {
        problems.push("the catalogue holds no kind: name some in `include` or `kinds`".into());
    }
    let builtin = Catalogue::builtin();
    let mut catalogue = Catalogue::empty();
    let mut named = BTreeSet::new();
    for name in &file.include {
        match builtin.get(name) {
            None => problems.push(format!("include: no built-in kind {name:?}")),
            Some(_) if !named.insert(name.clone()) => {
                problems.push(format!("include: {name:?} is listed twice"));
            }
            Some(kind) => insert(&mut catalogue, kind.clone(), &mut problems),
        }
    }
    for (at, value) in file.kinds.into_iter().enumerate() {
        let label = value
            .get("name")
            .and_then(serde_yaml::Value::as_str)
            .map_or_else(|| format!("kinds[{at}]"), |name| format!("kind {name:?}"));
        match serde_yaml::from_value::<TaskKind>(value) {
            Err(e) => problems.push(format!("{label}: {e}")),
            Ok(kind) if !named.insert(kind.name.clone()) => problems.push(format!(
                "{label}: the name is already used by another kind of the catalogue"
            )),
            Ok(kind) => insert(&mut catalogue, kind, &mut problems),
        }
    }
    if problems.is_empty() {
        Ok(catalogue)
    } else {
        Err(CatalogueError(problems))
    }
}

fn insert(catalogue: &mut Catalogue, kind: TaskKind, problems: &mut Vec<String>) {
    if let Err(e) = catalogue.insert(kind) {
        problems.push(e.to_string());
    }
}

#[cfg(test)]
mod spec {
    use super::*;

    const GOOD: &str = "schema: splinter.task-catalogue/v1
name: plant
include: [recall]
kinds:
  - name: setpoint
    brief: \"Write up to {count} questions about one setpoint.\"
    answer: text
    verifiers: [stated]
";

    /// The schema committed for tools that do not link Splinter is the one
    /// the type generates.
    #[test]
    fn the_committed_schema_is_the_generated_one() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../schemas/factory")
            .join(SCHEMA_FILE);
        let committed = std::fs::read_to_string(&path).unwrap_or_default();
        let generated = format!("{}\n", serde_json::to_string_pretty(&schema()).unwrap());
        assert!(
            committed == generated,
            "{} differs from the generated schema; regenerate it with `make schemas/generate`",
            path.display()
        );
    }

    #[test]
    fn a_catalogue_holds_the_included_kinds_and_its_own() {
        let catalogue = parse(GOOD).unwrap();
        let names: Vec<&str> = catalogue.kinds().map(|k| k.name.as_str()).collect();
        assert_eq!(names, ["recall", "setpoint"]);
    }

    #[test]
    fn every_problem_of_a_file_is_reported_at_once() {
        let text = GOOD
            .replace("v1", "v2")
            .replace("[recall]", "[recall, nonesuch]")
            + "  - { name: ungraded, brief: \"Ask.\", answer: text, verifiers: [] }
  - { name: setpoint, brief: \"Ask.\", answer: text, verifiers: [stated] }
  - { name: shapeless, answer: text }
";
        let CatalogueError(problems) = parse(&text).unwrap_err();
        let said = problems.join("\n");
        for named in ["v2", "nonesuch", "ungraded", "already used", "shapeless"] {
            assert!(said.contains(named), "{named} is not in {said}");
        }
        assert_eq!(problems.len(), 5, "{said}");
    }
}
