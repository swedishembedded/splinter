// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: any text typed into the filter prompt either parses or names a
//! position inside it; a comparison keeps exactly the rows whose value
//! satisfies it, and a row without the value is kept by none.

use proptest::prelude::*;
use splinter_app::filter::parse;
use splinter_app::ids::Pane;
use splinter_app::project::fields;
use splinter_app::value::Reading;

use crate::fixture::trial;

proptest! {
    #[test]
    fn any_text_parses_or_says_where_it_is_wrong(text in "[a-z:=<>!\" .0-9]{0,40}") {
        if let Err(e) = parse(&text, fields(Pane::Trials)) {
            prop_assert!(e.at <= text.chars().count(), "{e:?} for {text:?}");
            prop_assert!(!e.message.is_empty());
        }
    }

    #[test]
    fn a_comparison_keeps_exactly_the_rows_it_holds_for(
        rewards in prop::collection::vec(prop::option::of(0.0f64..1.0), 0..20),
        threshold in 0.0f64..1.0,
        op in prop::sample::select(vec![">", ">=", "<", "<="]),
    ) {
        let filter = parse(&format!("reward{op}{threshold}"), fields(Pane::Trials)).unwrap();
        for (i, reward) in rewards.iter().enumerate() {
            let mut row = trial("t", i as u32, Some(1.0));
            row.score = Reading::from_option(*reward);
            let want = reward.is_some_and(|r| match op {
                ">" => r > threshold,
                ">=" => r >= threshold,
                "<" => r < threshold,
                _ => r <= threshold,
            });
            prop_assert_eq!(filter.matches(&row), want, "{:?} {} {}", reward, op, threshold);
        }
    }
}

#[test]
fn units_scale_a_duration_and_a_count() {
    let mut row = trial("t", 0, Some(1.0));
    row.seconds = Reading::Measured(90.0);
    row.tokens = Reading::Measured(1500);
    let keeps = |text: &str| parse(text, fields(Pane::Trials)).unwrap().matches(&row);
    assert!(keeps("duration>1m") && !keeps("duration>2m") && keeps("duration<=90s"));
    assert!(keeps("tokens>1.2k") && !keeps("tokens>1.6k"));
    assert!(parse("duration>2parsecs", fields(Pane::Trials)).is_err());
}
