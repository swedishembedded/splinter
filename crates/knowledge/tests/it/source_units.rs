// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that turns a source into
// verifiable training tasks, for its clients. If your team needs expertise
// in synthetic task generation or verifier design, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: how many things a window of a source has to ask about (sentences of
//! prose, and a line of a list or a table each), and that a section longer
//! than a window is cut to the window, not shown whole.

#![allow(clippy::unwrap_used)]

use splinter_core::clock::FixedClock;
use splinter_core::source::{CapturedSource, Origin, PartContent};
use splinter_knowledge::source_text::SourceText;
use splinter_knowledge::tasks::{Catalogue, GenerationPolicy, ModelTaskGenerator};
use splinter_store::sources::SourceStore;
use splinter_store::StateRoot;

fn loaded(test: &str, text: &str) -> (SourceStore, SourceText) {
    let dir = std::env::temp_dir().join(format!("splinter-units-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        dir,
    )));
    let captured = CapturedSource::new(
        Origin::Repository {
            path: "/units".into(),
            revision: None,
            skipped: Vec::new(),
        },
        vec![PartContent {
            name: "units.txt".into(),
            media_type: "text/plain".into(),
            bytes: text.as_bytes().to_vec(),
        }],
        &FixedClock::new("2026-10-01T00:00:00.000Z"),
    )
    .unwrap();
    let id = store.put_source(&captured).unwrap();
    let source = SourceText::load(&store, &id, "units.txt").unwrap();
    (store, source)
}

/// A decimal point is not a sentence end, and a line of a list or a table is
/// something to ask about though no full stop ends it.
#[test]
fn a_sentence_ends_at_a_full_stop_before_white_space_and_a_list_or_table_line_counts_alone() {
    let (_, one) = loaded("decimal", "Set the level to 3.3 V on pin 4.\n");
    assert_eq!(one.sentences(), 1);
    let text = "Set the level to 3.3 V on pin 4.\n\n- idle draw is 40 mA\n- full load draws 900 mA\n- sleep draws 3 mA\n\n| pin | signal |\n|---|---|\n| 1 | TX line out |\n| 2 | RX line in |\n";
    let (_, mixed) = loaded("mixed", text);
    assert_eq!(mixed.sentences(), 1 + 3 + 2);
}

/// A section longer than a window is shown in pieces of at most the window,
/// as it is when the model's context is smaller than the window.
#[test]
fn a_section_longer_than_a_window_is_cut_to_the_window() {
    let sentence = "The pump at the station runs at a steady speed under full load. ";
    let (store, source) = loaded("long", &sentence.repeat(120));
    let policy = GenerationPolicy {
        window_bytes: 1000,
        ..GenerationPolicy::default()
    };
    let catalogue = Catalogue::builtin();
    let kinds = vec![catalogue.get("recall").unwrap()];
    let generator = ModelTaskGenerator::new(std::sync::Arc::new(Silent), store).with_policy(policy);
    for context in [None, Some(100_000)] {
        let windows = generator
            .shown_windows(&source, &kinds, usize::MAX, None, context)
            .unwrap();
        assert!(windows.len() > 1, "{context:?}: cut into windows");
        for window in &windows {
            for position in 0..window.sections().len() {
                let shown = window.section_text(position).unwrap().len();
                assert!(
                    shown <= 1000,
                    "{context:?}: {shown} bytes in a window of 1000"
                );
            }
        }
    }
}

/// A model that is never asked.
struct Silent;

#[async_trait::async_trait]
impl splinter_knowledge::tasks::propose::TaskProposer for Silent {
    fn identity(&self) -> &str {
        "silent"
    }

    async fn propose(
        &self,
        _: &splinter_knowledge::tasks::propose::ProposalRequest<'_>,
    ) -> Result<
        splinter_knowledge::tasks::propose::Proposed,
        splinter_knowledge::tasks::propose::ProposeError,
    > {
        unreachable!("no request is made")
    }
}
