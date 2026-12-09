// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements source intake that grounds every learned
// fact in exact, traceable bytes, for its clients. If your team needs
// expertise in knowledge acquisition or training-data provenance, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A stored source part read as text: the one reader every stage that
//! shows, indexes, surveys or cites a part's text goes through.
//!
//! [`SourceText`] is a part's content read verified from the source store,
//! decoded as UTF-8 and split by [`sections`] at its media type, with the
//! [`SourceIdentity`] it is shown under. [`SourceText::load`] refuses a part
//! that is not UTF-8; [`SourceText::find`] and [`SourceText::read`] give
//! `None` for one, for the readers that pass over it.

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::source::{Origin, Part, PartRef, Source, SourceId};
use splinter_store::error::StoreError;
use splinter_store::sources::SourceStore;

use crate::sections::{section_at, sections, title, Section};

/// What a source is, as far as it records it: the names a task's subject
/// may come from when the sections do not name one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceIdentity {
    /// `document`, `repository` or `command`.
    pub kind: &'static str,
    /// A document's file name, a repository's directory name, or the
    /// command line that was run.
    pub name: String,
    /// The part the sections are from: a file's path in the source, or an
    /// output stream.
    pub part: String,
    /// The part's title: its first Markdown heading, when it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The version the source records: a repository's commit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Who wrote the source, when the generation is told: a person whose
    /// letters never say who signed them. A question about the author names
    /// a subject the source gives.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
}

impl SourceIdentity {
    /// `origin`'s identity for its part `part`, whose text is `text` of
    /// media type `media_type`.
    ///
    /// The name is the origin's [`Origin::locator`], except that a path is
    /// cut to its last component: a model is shown what the source is
    /// called, never where it lies on the machine that captured it, and a
    /// file name says the first without the second.
    #[must_use]
    pub fn of(origin: &Origin, part: &str, text: &str, media_type: &str) -> Self {
        let located = origin.locator();
        let (name, version) = match origin {
            Origin::Document { .. } => (file_name(&located), None),
            Origin::Repository { revision, .. } => (
                file_name(&located),
                revision.as_ref().and_then(|r| r.commit.clone()),
            ),
            Origin::Command { .. } | Origin::Session { .. } => (located, None),
        };
        Self {
            kind: origin.kind(),
            name,
            part: part.to_string(),
            title: title(text, media_type),
            version,
            author: None,
        }
    }

    /// The identity in one line: the name, the part when it is not the
    /// name, and the version (`manual.md`, `` `tool --help` stdout ``,
    /// `quark-q1 guide/manual.md at 3f2a9c1`).
    #[must_use]
    pub fn label(&self) -> String {
        let mut label = match self.kind {
            "command" => format!("`{}`", self.name),
            _ => self.name.clone(),
        };
        if self.part != self.name {
            label.push(' ');
            label.push_str(&self.part);
        }
        if let Some(version) = &self.version {
            label.push_str(" at ");
            label.push_str(version);
        }
        label
    }

    /// Every name the identity holds: the author's among them.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        [Some(self.name.as_str()), Some(self.part.as_str())]
            .into_iter()
            .chain([
                self.title.as_deref(),
                self.version.as_deref(),
                self.author.as_deref(),
            ])
            .flatten()
    }
}

/// The last component of `path`; `path` itself when it has none.
fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or_else(|| path.to_string(), |n| n.to_string_lossy().into_owned())
}

/// Why a part could not be read as text.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
    /// The source store failed, or holds no such source or part.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The part is not UTF-8 text.
    #[error("part {part:?} of {source_id} is not UTF-8 text")]
    NotText {
        /// The source.
        source_id: SourceId,
        /// The part.
        part: String,
    },
}

/// One text part of a stored source, split into its sections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceText {
    pub(crate) part: PartRef,
    pub(crate) identity: SourceIdentity,
    pub(crate) content: Digest,
    pub(crate) text: String,
    pub(crate) sections: Vec<Section>,
}

impl SourceText {
    /// Part `part` of source `source`, read verified from `store` and split
    /// by [`sections`] at its media type; refused when it is not UTF-8.
    pub fn load(store: &SourceStore, source: &SourceId, part: &str) -> Result<Self, TextError> {
        Self::find(store, source, part)?.ok_or_else(|| TextError::NotText {
            source_id: source.clone(),
            part: part.to_string(),
        })
    }

    /// Part `part` of source `source`, as [`SourceText::load`] reads it;
    /// `None` when it is not UTF-8. A source or part the store does not hold
    /// is an error.
    pub fn find(
        store: &SourceStore,
        source: &SourceId,
        part: &str,
    ) -> Result<Option<Self>, StoreError> {
        let stored = store.get_source(source)?;
        let found = stored.part(part).ok_or_else(|| StoreError::UnknownPart {
            source_id: source.clone(),
            part: part.to_string(),
        })?;
        Self::read(store, &stored, found)
    }

    /// `part` of `source`, read verified from `store`; `None` when it is not
    /// UTF-8.
    pub fn read(
        store: &SourceStore,
        source: &Source,
        part: &Part,
    ) -> Result<Option<Self>, StoreError> {
        let Ok(text) = String::from_utf8(store.read_blob(&part.content)?) else {
            return Ok(None);
        };
        Ok(Some(Self {
            part: PartRef {
                source: source.id.clone(),
                name: part.name.clone(),
            },
            identity: SourceIdentity::of(&source.origin, &part.name, &text, &part.media_type),
            content: part.content.clone(),
            sections: sections(&text, &part.media_type),
            text,
        }))
    }

    /// The same text, known to be written by `author`: the generator is told,
    /// and a task may name the author as its subject.
    #[must_use]
    pub fn by(mut self, author: &str) -> Self {
        let author = author.trim();
        self.identity.author = (!author.is_empty()).then(|| author.to_string());
        self
    }

    /// The same text under the title its document states, over the first
    /// heading it may have.
    #[must_use]
    pub fn titled(mut self, title: &str) -> Self {
        let title = title.trim();
        if !title.is_empty() {
            self.identity.title = Some(title.to_string());
        }
        self
    }

    /// The whole text of the part.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The part the text is.
    #[must_use]
    pub fn part(&self) -> &PartRef {
        &self.part
    }

    /// What the source is, as the generator model is shown it.
    #[must_use]
    pub fn identity(&self) -> &SourceIdentity {
        &self.identity
    }

    /// The sections the model is shown, by position.
    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// The text of the section at `position`.
    pub fn section_text(&self, position: usize) -> Option<&str> {
        self.sections.get(position)?.text(&self.text)
    }

    /// The position of the section the byte at `offset` falls in
    /// ([`section_at`]).
    #[must_use]
    pub fn section_at(&self, offset: usize) -> Option<usize> {
        section_at(&self.sections, offset)
    }
}
