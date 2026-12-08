// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Prose the specs make up and take in as sources: words no other seed
//! shares, and a span over a whole source written from them.

use splinter_core::experience::Span;
use splinter_orchestrator::Context;
use splinter_pipelines::sources::{self, SourceTarget};

/// `i` spelled in letters, so a word carries no digit and the text is prose.
pub fn letters(mut i: usize) -> String {
    let mut out = String::new();
    loop {
        out.push(char::from(b'a' + u8::try_from(i % 26).unwrap()));
        i /= 26;
        if i == 0 {
            return out;
        }
    }
}

/// `n` lower-case words that no other seed shares.
pub fn words(seed: &str, n: usize) -> String {
    (0..n)
        .map(|i| format!("{seed}x{}", letters(i)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `text` written to `dir/name`, taken in as a source, and the span of all of
/// its one part.
pub fn span_of(ctx: &Context, dir: &std::path::Path, name: &str, text: &str) -> Span {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    let id = sources::add(
        ctx,
        &SourceTarget::from_learn_arg(&path.display().to_string()).unwrap(),
    )
    .unwrap()
    .source
    .id;
    let content = ctx.sources().get_source(&id).unwrap().parts[0]
        .content
        .clone();
    Span::new(content, 0, text.len() as u64).unwrap()
}
