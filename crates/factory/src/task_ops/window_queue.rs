// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that turn any body of documents
// into verified closed-book tasks, at the scale of a whole archive, for its
// clients. If your team needs expertise in task synthesis you can trust, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The windows of one document `task.generate` asks, and what the request
//! limit leaves of them: the queue that holds `max_requests` by construction,
//! the parts of a refused window no narrower window shows again, and the
//! record of a window left unasked.

use std::collections::VecDeque;
use std::ops::Range;

use serde_json::{json, Value};
use splinter_knowledge::source_text::SourceText;
use splinter_knowledge::tasks::TaskKind;

/// A window of a document, and what is still to be asked of it.
pub(super) struct Window<'k> {
    /// The sections it shows.
    pub(super) shown: SourceText,
    /// The context it is sized to.
    pub(super) context: u32,
    /// How many times it was shown again over less room.
    pub(super) rewindowed: usize,
    /// The kinds still to be asked over it.
    pub(super) kinds: Vec<&'k TaskKind>,
}

/// The windows of one document still to be asked, and how many were asked.
///
/// `max_requests` is held by construction: windows enter only through
/// [`Pending::within`] and [`Pending::split_front`], which take no more than
/// the room the limit leaves and hand the rest back, so the windows asked and
/// queued never outnumber the limit, a queued window can always be asked, and
/// no window is left out without the caller recording it.
pub(super) struct Pending<'k> {
    queued: VecDeque<Window<'k>>,
    asked: usize,
    most: Option<usize>,
}

impl<'k> Pending<'k> {
    /// A queue of the first of `windows` that `most` allows, and the others
    /// handed back; no limit takes them all.
    pub(super) fn within(
        most: Option<usize>,
        windows: impl IntoIterator<Item = Window<'k>>,
    ) -> (Self, Vec<Window<'k>>) {
        let mut pending = Self {
            queued: VecDeque::new(),
            asked: 0,
            most,
        };
        let dropped = pending.queue_front(windows);
        (pending, dropped)
    }

    /// How many more windows the limit leaves room to queue; none when there
    /// is no limit.
    pub(super) fn room(&self) -> Option<usize> {
        self.most.map(|most| most - self.asked - self.queued.len())
    }

    fn room_or_all(&self) -> usize {
        self.room().unwrap_or(usize::MAX)
    }

    /// The next window to ask; it counts as asked.
    pub(super) fn next_window(&mut self) -> Option<Window<'k>> {
        let window = self.queued.pop_front()?;
        self.asked += 1;
        Some(window)
    }

    /// `windows` queued ahead of the rest, in their order, as many as the
    /// limit leaves room for; the windows it leaves no room for are
    /// returned, for the caller to record as unasked.
    pub(super) fn split_front(
        &mut self,
        windows: impl IntoIterator<Item = Window<'k>>,
    ) -> Vec<Window<'k>> {
        self.queue_front(windows)
    }

    fn queue_front(&mut self, windows: impl IntoIterator<Item = Window<'k>>) -> Vec<Window<'k>> {
        let room = self.room_or_all();
        let mut windows = windows.into_iter();
        let taken: Vec<_> = windows.by_ref().take(room).collect();
        for window in taken.into_iter().rev() {
            self.queued.push_front(window);
        }
        windows.collect()
    }
}

/// Every kind of each of `dropped` windows, recorded among `rejected` as
/// unasked: the request limit left no request for it.
pub(super) fn record_unasked(rejected: &mut Vec<Value>, document: &str, dropped: &[Window<'_>]) {
    for window in dropped {
        let ranges = window.shown.sections().iter().map(|s| s.range.clone());
        let (Some(start), Some(end)) = (
            ranges.clone().map(|r| r.start).min(),
            ranges.map(|r| r.end).max(),
        ) else {
            continue;
        };
        for kind in &window.kinds {
            rejected.push(json!({
                "document": document, "kind": kind.name, "reason": "Unasked",
                "detail": format!(
                    "bytes {start}..{end} of the document were queued and max_requests left no request to ask them"
                ),
            }));
        }
    }
}

/// The byte ranges of `shown`'s sections that no section of `narrower` covers,
/// trimmed of the white space beside them and without the ranges that are
/// only white space: what the windows over a refused window never show.
pub(super) fn unshown_parts(shown: &SourceText, narrower: &[SourceText]) -> Vec<Range<usize>> {
    let mut covered: Vec<Range<usize>> = narrower
        .iter()
        .flat_map(|window| window.sections().iter().map(|s| s.range.clone()))
        .collect();
    covered.sort_by_key(|r| r.start);
    let mut lost = Vec::new();
    for (position, section) in shown.sections().iter().enumerate() {
        let text = shown.section_text(position).unwrap_or_default();
        let mut gaps = Vec::new();
        let mut cursor = section.range.start;
        for range in covered
            .iter()
            .filter(|r| r.end > section.range.start && r.start < section.range.end)
        {
            if range.start > cursor {
                gaps.push(cursor..range.start);
            }
            cursor = cursor.max(range.end);
        }
        if cursor < section.range.end {
            gaps.push(cursor..section.range.end);
        }
        lost.extend(gaps.into_iter().filter_map(|gap| {
            let part = text.get(gap.start - section.range.start..gap.end - section.range.start)?;
            let lost = part.trim();
            // The bytes of the lost piece, not the white space beside it.
            let start = gap.start + (part.len() - part.trim_start().len());
            (!lost.is_empty()).then(|| start..start + lost.len())
        }));
    }
    lost
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use async_trait::async_trait;
    use splinter_core::clock::SystemClock;
    use splinter_core::source::{CapturedSource, Origin, PartContent};
    use splinter_knowledge::tasks::propose::{
        ProposalRequest, ProposeError, Proposed, TaskProposer,
    };
    use splinter_knowledge::tasks::{
        Catalogue, GenerationPolicy, ModelTaskGenerator, DEFAULT_WINDOW_BYTES,
    };
    use splinter_store::sources::SourceStore;

    use super::super::source_store;

    use super::*;

    const DOCUMENT: &str = "# One\nfirst section\n\n# Two\nsecond section\n\n\
                            # Three\nthird section\n\n# Four\nfourth section\n\n\
                            # Five\nfifth section\n";

    fn shown_document() -> SourceText {
        let state = tempfile::tempdir().unwrap();
        source_of(&source_store(state.path()), DOCUMENT)
    }

    fn source_of(store: &SourceStore, text: &str) -> SourceText {
        let captured = CapturedSource::new(
            Origin::Document {
                path: "corpus/document.md".into(),
            },
            vec![PartContent {
                name: "document.md".into(),
                media_type: "text/markdown".into(),
                bytes: text.as_bytes().to_vec(),
            }],
            &SystemClock,
        )
        .unwrap();
        let id = store.put_source(&captured).unwrap();
        SourceText::load(store, &id, "document.md").unwrap()
    }

    /// A proposer that is never asked: windows are only drawn, not sent.
    struct Unasked;

    #[async_trait]
    impl TaskProposer for Unasked {
        fn identity(&self) -> &str {
            "unasked"
        }

        async fn propose(&self, _: &ProposalRequest<'_>) -> Result<Proposed, ProposeError> {
            Err(ProposeError("a window was sent".into()))
        }
    }

    fn bytes(ranges: impl IntoIterator<Item = Range<usize>>) -> BTreeSet<usize> {
        ranges.into_iter().flatten().collect()
    }

    /// What the windows over a refused window never show is exactly the bytes
    /// of its sections the narrower windows leave out: no recorded range
    /// reaches into a section a narrower window shows, and none leaves out a
    /// byte nobody shows again.
    #[test]
    fn the_unshown_parts_are_exactly_the_bytes_no_narrower_window_shows() {
        let shown = shown_document();
        assert_eq!(shown.sections().len(), 5);
        let narrower: Vec<SourceText> = [vec![0, 1], vec![3]]
            .into_iter()
            .map(|positions| shown.clone().select(&positions).unwrap())
            .collect();
        let covered = bytes(
            narrower
                .iter()
                .flat_map(|window| window.sections().iter().map(|s| s.range.clone())),
        );
        let lost = unshown_parts(&shown, &narrower);
        assert_eq!(lost.len(), 2, "sections two and four of five: {lost:?}");
        for range in &lost {
            assert!(
                bytes([range.clone()]).is_disjoint(&covered),
                "{range:?} reaches into a section a narrower window shows"
            );
        }
        let unshown = bytes(shown.sections().iter().map(|s| s.range.clone()))
            .difference(&covered)
            .copied()
            .collect();
        assert_eq!(bytes(lost), unshown);
    }

    /// A window over one long paragraph, cut again over half the room and
    /// sampled by a request limit, leaves its section partly shown: the
    /// range recorded as unshown is exactly the bytes of the section that no
    /// narrower piece covers, from the first non-blank byte after the shown
    /// piece to the last before the next.
    #[test]
    fn a_section_partly_shown_by_narrower_cut_windows_is_recorded_for_its_unshown_bytes() {
        let paragraph: String = (1..=900)
            .map(|k| format!("Station {k} logs its pump pressure every hour. "))
            .collect();
        let state = tempfile::tempdir().unwrap();
        let store = source_store(state.path());
        let source = source_of(&store, &paragraph);
        let catalogue = Catalogue::builtin();
        let kinds = [catalogue.get("recall").unwrap()];
        let generator = |context| {
            ModelTaskGenerator::new(Arc::new(Unasked), store.clone()).with_context(Some(context))
        };
        // A window of four times the default, which the smaller context
        // then holds in several pieces whatever the brief's length.
        let wide = generator(16_000).with_policy(GenerationPolicy {
            window_bytes: 4 * DEFAULT_WINDOW_BYTES,
            ..GenerationPolicy::default()
        });
        let (context, smaller) = (16_000, 4000);
        let shown = wide
            .shown_windows(&source, &kinds, 50, None, Some(context))
            .unwrap()
            .swap_remove(0);
        let all = generator(smaller)
            .shown_windows(&shown, &kinds, 50, None, Some(smaller))
            .unwrap();
        assert!(
            all.len() >= 3,
            "the window is cut into several: {}",
            all.len()
        );
        let piece = |window: &SourceText| window.sections()[0].range.clone();

        // The first narrower window only: everything after it is unshown.
        let first = generator(smaller)
            .shown_windows(&shown, &kinds, 50, Some(1), Some(smaller))
            .unwrap();
        assert_eq!(first.len(), 1);
        let tail = unshown_parts(&shown, &first);
        let section = shown.sections()[0].range.clone();
        let after = &paragraph[piece(&first[0]).end..section.end];
        let start = piece(&first[0]).end + (after.len() - after.trim_start().len());
        assert_eq!(tail.len(), 1, "{tail:?}");
        assert_eq!(tail[0], start..section.end);
        assert!(paragraph[tail[0].clone()].starts_with("Station "));

        // The first and the last: exactly what lies between them is unshown.
        let ends = generator(smaller)
            .shown_windows(&shown, &kinds, 50, Some(2), Some(smaller))
            .unwrap();
        assert_eq!(ends.len(), 2);
        let (head, last) = (piece(&ends[0]), piece(&ends[1]));
        let between = &paragraph[head.end..last.start];
        let start = head.end + (between.len() - between.trim_start().len());
        let middle = unshown_parts(&shown, &ends);
        assert_eq!(middle.len(), 1, "{middle:?}");
        assert_eq!(middle[0], start..start + between.trim().len());
    }

    fn windows(count: usize) -> Vec<Window<'static>> {
        let shown = shown_document();
        (0..count)
            .map(|_| Window {
                shown: shown.clone(),
                context: 1,
                rewindowed: 0,
                kinds: Vec::new(),
            })
            .collect()
    }

    /// However windows are offered, the windows asked never outnumber
    /// `max_requests`: the queue takes no more than the limit leaves room
    /// for, so nothing queued is ever left unasked and nothing needs a check
    /// at the point of asking.
    #[test]
    fn the_windows_asked_never_outnumber_the_request_limit() {
        let (pending, _) = Pending::within(Some(3), windows(5));
        assert_eq!(pending.room(), Some(0), "five offered, three taken");

        let (mut pending, _) = Pending::within(Some(4), windows(2));
        assert!(pending.next_window().is_some());
        assert_eq!(pending.room(), Some(2));
        let _ = pending.split_front(windows(5));
        assert_eq!((pending.queued.len(), pending.room()), (3, Some(0)));

        // Every window asked is refused and split in three: the limit ends it.
        let (mut pending, _) = Pending::within(Some(7), windows(1));
        while pending.next_window().is_some() {
            let _ = pending.split_front(windows(3));
            assert!(pending.asked + pending.queued.len() <= 7);
        }
        assert_eq!(pending.asked, 7);

        // Without a limit nothing is held back.
        let (mut pending, dropped) = Pending::within(None, windows(5));
        assert!(pending.split_front(windows(4)).is_empty() && dropped.is_empty());
        assert_eq!((pending.queued.len(), pending.room()), (9, None));
    }

    /// A window the limit leaves no room for is handed back, not dropped, and
    /// the caller records each of its kinds as unasked.
    #[test]
    fn the_windows_the_request_limit_leaves_no_room_for_are_handed_back_and_recorded() {
        let (mut pending, dropped) = Pending::within(Some(3), windows(5));
        assert_eq!(dropped.len(), 2);
        assert_eq!(pending.next_window().map(|_| ()), Some(()));
        let dropped = pending.split_front(windows(4));
        assert_eq!(dropped.len(), 4, "the limit's three are asked or queued");

        let catalogue = Catalogue::builtin();
        let kinds = vec![
            catalogue.get("recall").unwrap(),
            catalogue.get("format").unwrap(),
        ];
        let mut window = windows(1).remove(0);
        window.kinds = kinds;
        let mut rejected = Vec::new();
        record_unasked(&mut rejected, "pumps.txt", &[window]);
        assert_eq!(rejected.len(), 2, "one record for each kind");
        assert!(rejected.iter().all(|r| r["reason"] == "Unasked"));
        assert_eq!(rejected[0]["kind"], "recall");
        assert!(rejected[0]["detail"]
            .as_str()
            .unwrap()
            .contains("bytes 0.."));
    }
}
