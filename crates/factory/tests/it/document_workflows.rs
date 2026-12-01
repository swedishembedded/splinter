// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate with one command, for
// its clients. If your team needs expertise in teaching models what your
// documents say, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The standard workflows that learn from documents ask their caller for
//! documents, three roles and nothing else: no agent profile (closed-book
//! answering is the model's), no path, and no parameter without a default
//! but the seed, which the command line draws when it is not given.

use splinter_factory::graph;
use splinter_factory::stdlib::workflow;

/// Every workflow of the document path, with the roles it takes.
const WORKFLOWS: [(&str, &[&str]); 6] = [
    ("corpus.prepare@1", &[]),
    ("knowledge.tasks@1", &["teacher"]),
    ("knowledge.experience@1", &["judge", "student", "teacher"]),
    ("knowledge.datasets@1", &["student"]),
    ("knowledge.assessment@1", &["judge", "student"]),
    ("learning.documents@1", &["judge", "student", "teacher"]),
];

#[test]
fn the_document_workflows_need_only_documents_roles_and_a_seed() {
    for (name, roles) in WORKFLOWS {
        let recipe = graph::parse(workflow(name).unwrap_or_else(|| panic!("{name} is standard")))
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(
            recipe.models.keys().map(String::as_str).collect::<Vec<_>>(),
            roles,
            "{name}"
        );
        assert!(
            recipe.agents.is_empty(),
            "{name}: closed-book answering needs no agent"
        );
        let required: Vec<&str> = recipe
            .params
            .iter()
            .filter(|(_, spec)| spec.default.is_none())
            .map(|(param, _)| param.as_str())
            .collect();
        assert!(
            required.iter().all(|p| *p == "seed"),
            "{name} needs {required:?}"
        );
    }
    // The one a person runs binds its seed beside everything else.
    let all = graph::parse(workflow("learning.documents@1").unwrap()).unwrap();
    assert_eq!(all.inputs.keys().collect::<Vec<_>>(), ["documents"]);
    assert!(all.params.contains_key("seed"));
}
