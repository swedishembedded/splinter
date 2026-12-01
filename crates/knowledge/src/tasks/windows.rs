// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that covers
// long documents section by section, for its clients. If your team needs
// expertise in synthetic task generation at archive scale, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The windows a long source is shown through: a few sections to a request,
//! so a small model keeps its answers tied to what it was shown, and no more
//! than a request's room when that is known.

use std::ops::Range;

/// Sections one generation request shows the model by default: enough
/// context for tasks that combine sections, few enough that a small model
/// keeps its answers tied to what it was shown instead of to the reply
/// example.
pub const SECTIONS_PER_REQUEST: usize = 3;

/// `all` thinned to at most `cap` entries, evenly spaced from the first to
/// the last, so the end of a long source is represented as well as its
/// start. A cap of one keeps the first.
fn sampled<T: Clone>(all: Vec<T>, cap: Option<usize>) -> Vec<T> {
    match cap {
        Some(cap) if all.len() > cap => match cap {
            0 => Vec::new(),
            1 => all[..1].to_vec(),
            _ => (0..cap)
                .map(|i| all[i * (all.len() - 1) / (cap - 1)].clone())
                .collect(),
        },
        _ => all,
    }
}

/// `positions` in windows of `per_request` sections, at most `cap` of them
/// when a cap is given: a longer source is sampled at evenly spaced windows
/// from its first to its last. A cap of one asks the first window only.
#[must_use]
pub fn windows(positions: &[usize], per_request: usize, cap: Option<usize>) -> Vec<&[usize]> {
    sampled(positions.chunks(per_request.max(1)).collect(), cap)
}

/// The sections whose sizes are `sizes`, in consecutive windows of at most
/// `per_request` sections and at most `room` bytes together (a window holds
/// at least one section, so a section over `room` is the caller's to cut
/// first), sampled by `cap` as [`windows`] is. Each window is the range of
/// section positions it shows.
#[must_use]
pub fn windows_within(
    sizes: &[usize],
    per_request: usize,
    room: usize,
    cap: Option<usize>,
) -> Vec<Range<usize>> {
    let mut all = Vec::new();
    let mut start = 0;
    while start < sizes.len() {
        let mut end = start;
        let mut used = 0;
        while end < sizes.len() && end - start < per_request.max(1) && used + sizes[end] <= room {
            used += sizes[end];
            end += 1;
        }
        // A section alone over the room still goes out alone.
        end = end.max(start + 1);
        all.push(start..end);
        start = end;
    }
    sampled(all, cap)
}

#[cfg(test)]
mod spec {
    use super::*;

    #[test]
    fn a_capped_source_is_sampled_from_its_first_window_to_its_last() {
        let positions: Vec<usize> = (0..30).collect();
        let all = windows(&positions, 3, None);
        assert_eq!(all.len(), 10);
        let spread = windows(&positions, 3, Some(4));
        assert_eq!(spread.len(), 4);
        assert_eq!(spread[0], all[0]);
        assert_eq!(spread[3], all[9]);
        assert_eq!(windows(&positions, 3, Some(1)), [all[0]]);
        assert_eq!(windows(&positions, 3, Some(10)), all);
    }

    #[test]
    fn a_window_holds_as_many_sections_as_fit_up_to_the_limit_and_every_section_is_in_one() {
        let sizes = [40, 40, 40, 90, 10, 10, 10, 10];
        let all = windows_within(&sizes, 3, 100, None);
        assert_eq!(all, [0..2, 2..3, 3..5, 5..8]);
        let covered: Vec<usize> = all.iter().flat_map(Clone::clone).collect();
        assert_eq!(covered, (0..sizes.len()).collect::<Vec<_>>());
        assert_eq!(windows_within(&sizes, 3, 100, Some(2)), [0..2, 5..8]);
    }
}
