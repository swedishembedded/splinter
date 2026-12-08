// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories whose recipes plan the
// same way release after release, for its clients. If your team needs
// expertise in reproducible machine-learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What every committed recipe plans into, and every built-in operation's
//! contract, pinned: the stages of each template's recipes and of the
//! reference recipe (operation, revision, inputs, parameters, fan-out and
//! the work `splinter plan` shows), and each operation's descriptor. A change
//! to any of them is a change of what a recipe means and shows here as one.

use std::path::Path;

use serde_json::{json, Value};
use splinter_factory::resolve::resolve;
use splinter_factory::templates::{init, TEMPLATES};

use crate::repo::{connections, Repo, RECIPE};

const GOLDEN: &str = include_str!("fixtures/plans.golden.json");

/// The plan of the recipe `text` of `repository`, with the repository's own
/// commit (which `init` makes anew each time) written as `REVISION`.
fn planned(repository: &Path, text: &str) -> Value {
    let resolved = resolve(repository, text, connections())
        .unwrap_or_else(|e| panic!("{}: the recipe resolves: {e:?}", repository.display()));
    let plan = serde_json::to_string(&resolved.plan).unwrap();
    let head = std::process::Command::new("git")
        .arg("-C")
        .arg(repository)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
    let plan = match head {
        Some(commit) if !commit.is_empty() => plan.replace(&commit, "REVISION"),
        _ => plan,
    };
    serde_json::from_str(&plan).unwrap()
}

/// Every committed recipe's plan and every operation's contract.
fn observed() -> Value {
    let mut plans = serde_json::Map::new();
    for template in TEMPLATES {
        let dir = tempfile::tempdir().unwrap();
        init(template.name, dir.path()).unwrap();
        let mut recipes: Vec<_> = std::fs::read_dir(dir.path().join("recipes"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        recipes.sort();
        for recipe in recipes {
            let text = std::fs::read_to_string(&recipe).unwrap();
            let name = format!(
                "{}/{}",
                template.name,
                recipe.file_name().unwrap().to_string_lossy()
            );
            plans.insert(name, planned(dir.path(), &text));
        }
    }
    let repo = Repo::new();
    plans.insert("reference".into(), planned(&repo.root, RECIPE));
    let registry = splinter_factory::ops::registry();
    let operations: serde_json::Map<String, Value> = registry
        .names()
        .into_iter()
        .map(|name| {
            let spec = registry.get(name).unwrap();
            let descriptor = serde_json::to_value(spec.descriptor()).unwrap();
            let traits = json!({
                "may_halt": spec.may_halt(),
                "sends_document_text": spec.sends_document_text(),
                "computes": spec.executor().map(|e| e.implementation()),
            });
            (
                name.to_owned(),
                json!({ "descriptor": descriptor, "traits": traits }),
            )
        })
        .collect();
    json!({ "plans": plans, "operations": operations })
}

/// Every committed recipe plans, and every operation is described, as the
/// golden file holds.
#[test]
fn every_committed_recipe_plans_and_every_operation_is_described_as_pinned() {
    let observed = observed();
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    if observed != golden {
        let actual = std::env::temp_dir().join("plans.golden.actual.json");
        std::fs::write(
            &actual,
            serde_json::to_string_pretty(&observed).unwrap() + "\n",
        )
        .unwrap();
        panic!(
            "the plans or contracts changed; what they are now is in {}",
            actual.display()
        );
    }
}
