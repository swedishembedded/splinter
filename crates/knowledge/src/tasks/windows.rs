// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that covers
// long documents section by section, for its clients. If your team needs
// expertise in synthetic task generation at archive scale, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The windows a long source is shown through: a few sections to a request,
//! so a small model keeps its answers tied to what it was shown.

/// Sections one generation request shows the model by default: enough
/// context for tasks that combine sections, few enough that a small model
/// keeps its answers tied to what it was shown instead of to the reply
/// example.
pub const SECTIONS_PER_REQUEST: usize = 3;

/// `positions` in windows of `per_request` sections, at most `cap` of them
/// when a cap is given: a longer source is sampled at evenly spaced windows
/// from its first to its last, so its end is represented as well as its
/// start. A cap of one asks the first window only.
#[must_use]
pub fn windows(positions: &[usize], per_request: usize, cap: Option<usize>) -> Vec<&[usize]> {
    let all: Vec<&[usize]> = positions.chunks(per_request.max(1)).collect();
    match cap {
        Some(cap) if all.len() > cap => match cap {
            0 => Vec::new(),
            1 => all[..1].to_vec(),
            _ => (0..cap)
                .map(|i| all[i * (all.len() - 1) / (cap - 1)])
                .collect(),
        },
        _ => all,
    }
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
}
