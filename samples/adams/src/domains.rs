// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models on
// varied situations so a learned method does not collapse into a few settings
// for its clients. If your team needs expertise in building diverse,
// verifiable training scenarios then you can procure our services by sending
// an email to info@swedishembedded.com.

//! Where scenarios are set.
//!
//! Left to choose, the helper puts nearly every situation in the same three
//! fields, and a model trained on that learns "this field, this layout" and
//! not the method. So code assigns each scenario its field from a fixed list,
//! checks the draft is in it, and holds a few fields out of training entirely:
//! what the model does there is transfer to a setting it never saw.

/// A field a scenario may be set in.
#[derive(Debug, PartialEq, Eq)]
pub struct Domain {
    /// What the helper is told.
    pub name: &'static str,
    /// Words of the field: a draft in it uses at least one.
    pub keywords: &'static [&'static str],
    /// Whether the field is held out of training, for the out-of-domain slice
    /// of the benchmark.
    pub held_out: bool,
}

const fn domain(name: &'static str, keywords: &'static [&'static str], held_out: bool) -> Domain {
    Domain {
        name,
        keywords,
        held_out,
    }
}

/// The fields, in a fixed order: a scenario's field is the one its hash picks.
pub static DOMAINS: [Domain; 18] = [
    domain(
        "a city council",
        &["council", "mayor", "ordinance", "city"],
        false,
    ),
    domain(
        "a labor union local",
        &["union", "strike", "members", "contract"],
        false,
    ),
    domain(
        "a tenants' cooperative",
        &["tenants", "landlord", "rent", "cooperative"],
        false,
    ),
    domain(
        "a regional newsroom",
        &["newsroom", "editor", "reporters", "story"],
        false,
    ),
    domain(
        "a church congregation",
        &["congregation", "pastor", "parish", "church"],
        false,
    ),
    domain(
        "a community nonprofit",
        &["donors", "grant", "nonprofit", "volunteers"],
        false,
    ),
    domain(
        "a youth sports league",
        &["league", "coach", "parents", "season"],
        false,
    ),
    domain(
        "a university department",
        &["faculty", "dean", "students", "department"],
        false,
    ),
    domain(
        "a manufacturing plant",
        &["plant", "shift", "foreman", "production"],
        false,
    ),
    domain(
        "a farmers' cooperative",
        &["farmers", "harvest", "crop", "cooperative"],
        false,
    ),
    domain(
        "a public library board",
        &["library", "librarian", "trustees", "board"],
        false,
    ),
    domain(
        "a neighborhood association",
        &["neighborhood", "residents", "association", "block"],
        false,
    ),
    domain(
        "a family restaurant",
        &["restaurant", "chef", "kitchen", "owner"],
        false,
    ),
    domain(
        "a shipping company",
        &["ships", "captain", "port", "crew"],
        false,
    ),
    domain(
        "a legal aid clinic",
        &["clients", "attorneys", "court", "clinic"],
        false,
    ),
    domain(
        "a symphony orchestra",
        &["orchestra", "musicians", "conductor", "symphony"],
        true,
    ),
    domain(
        "a volunteer fire department",
        &["firefighters", "station", "chief", "fire"],
        true,
    ),
    domain(
        "an open-source project",
        &["maintainers", "contributors", "repository", "project"],
        true,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::{jobs, Case};

    #[test]
    fn the_fields_are_used_about_evenly_and_some_are_held_out() {
        let mut counts = [0usize; DOMAINS.len()];
        for n in 0..3600 {
            let id = format!("P-{n}");
            let job = jobs(&id, Case::Clear, 2)[1];
            let at = DOMAINS
                .iter()
                .position(|d| std::ptr::eq(d, job.domain.unwrap()))
                .unwrap();
            counts[at] += 1;
        }
        assert!(counts.iter().all(|&c| c > 100 && c < 320), "{counts:?}");
        let held_out = DOMAINS.iter().filter(|d| d.held_out).count();
        assert!((2..=4).contains(&held_out), "{held_out} fields held out");
        assert!(DOMAINS.iter().all(|d| d.keywords.len() >= 3));
    }
}
