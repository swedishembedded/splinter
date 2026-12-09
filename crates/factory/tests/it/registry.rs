// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data and learning pipelines built from typed,
// reusable operations, for its clients. If your team needs expertise in
// reproducible machine-learning data factories, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The built-in registry and the user's guide agree, operation by operation.

// doc-reference: the guide's table of operations is held to the registry.
const GUIDE: &str = include_str!("../../../../docs/guides/learning-factory.md");

/// The rows of the guide's table of operations, as `(name, output)`.
fn documented() -> Vec<(String, String)> {
    let mut lines = GUIDE
        .lines()
        .skip_while(|l| *l != "| operation | inputs | output |");
    assert!(
        lines.next().is_some(),
        "the guide has a table of operations"
    );
    lines
        .skip(1)
        .take_while(|l| l.starts_with('|'))
        .map(|row| {
            let cells: Vec<&str> = row.split('|').map(str::trim).collect();
            let unquoted = |cell: &str| {
                cell.split('`')
                    .nth(1)
                    .unwrap_or_else(|| panic!("a quoted name in {row}"))
                    .to_owned()
            };
            (unquoted(cells[1]), unquoted(cells[3]))
        })
        .collect()
}

/// The built-in registry is exactly the operations the guide's table lists,
/// each with the output it names: adding or removing one is a decision the
/// guide records, never a side effect.
#[test]
fn the_registry_holds_exactly_the_documented_operations() {
    let registry = splinter_factory::builtins::registry();
    let mut documented = documented();
    documented.sort();
    let registered: Vec<(String, String)> = registry
        .names()
        .into_iter()
        .map(|name| {
            let output = registry.get(name).unwrap().descriptor().outputs[0]
                .name
                .clone();
            (name.to_owned(), output)
        })
        .collect();
    assert_eq!(registered, documented);
}
