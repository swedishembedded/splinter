// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pre-registered evaluation protocols whose
// success criteria are frozen before any model is trained, for its clients.
// If your team needs expertise in rigorous model evaluation, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The pre-registered success criteria, frozen with the partition before
//! any model is trained, and the amendments made after the freeze.
//!
//! The criteria are data ([`preregistered`]); `freeze` pins their JSON, so a
//! criterion changed after results exist is a different file with a
//! different digest, never an edit. The report holds the locked-test results
//! to them ([`requirements`]).

use serde::Serialize;
use splinter_sdk::measure::metric_gate::Requirement;

/// The criteria, as frozen.
#[derive(Serialize)]
pub struct Criteria {
    version: u32,
    primary_metric: &'static str,
    candidate: &'static str,
    baseline: &'static str,
    comparators: [&'static str; 2],
    improvement: &'static str,
    calibration_slope_range: (f64, f64),
    calibration_intercept: &'static str,
    d_calibration_alpha: f64,
    subgroups: [&'static str; 4],
    pub(crate) subgroup_bound: f64,
    permutation: &'static str,
    bootstrap: &'static str,
    cross_validation: &'static str,
    amendments: [&'static str; 2],
}

/// The pre-registered criteria.
pub fn preregistered() -> Criteria {
    Criteria {
        version: 1,
        primary_metric: "integrated Brier score of all-cause death over 1..=15 years, survey-weighted (pooled MEC weight), on the cycles whose every survivor was followed at least 15 years",
        candidate: "horizon",
        baseline: "standard",
        comparators: ["age-sex", "additive"],
        // perf-number: a confidence level of an interval, not a measurement
        improvement: "on the locked test, the 95% cluster-bootstrap interval of the survey-weighted mean per-subject difference in the integrated Brier term (candidate minus baseline) lies entirely below zero",
        calibration_slope_range: (0.9, 1.1),
        // perf-number: a confidence level of an interval, not a measurement
        calibration_intercept: "the 95% cluster-bootstrap interval of the 10-year IPCW logistic recalibration intercept covers zero",
        d_calibration_alpha: 0.05,
        subgroups: ["sex", "age band at examination (18-39, 40-59, 60-79, 80+)", "race and ethnicity", "survey cycle"],
        subgroup_bound: 0.002,
        permutation: "the candidate trained on outcomes shuffled across training subjects has a cross-validated mean integrated Brier score no better (no lower) than the age-sex arm's",
        bootstrap: "2000 replicates resampling clusters (cycle x masked variance stratum x masked PSU) with replacement, seed 20261005, percentile interval",
        cross_validation: "5 repeats of 5 grouped stratified folds over the non-locked subjects; arms compared on identical folds with the corrected resampled t-test (Nadeau-Bengio, test/train = 1/(K-1)); concordance is reported but never decides",
        amendments: [
            "2026-10-05, before any model was trained: the gradient-boosted survival baseline named in the plan is replaced by the additive model on all inputs (a piecewise-exponential GAM) as the equal-information non-deep comparator, because no gradient-boosted survival trainer exists in this stack; a gradient-boosted baseline remains open work",
            "2026-10-05, before any model was trained: each horizon is measured on the cycles whose every survivor was followed that long (administrative end of follow-up 2019-12-31), rather than by weighting long-horizon outcomes up from cycles with no follow-up that long",
        ],
    }
}

/// A change to the criteria made after they were frozen: its own file,
/// pinned in the ledger beside the untouched criteria (`amend`), applied by
/// the report only when pinned.
#[derive(Serialize)]
pub struct Amendment {
    /// Continues the numbering of the amendments inside the criteria.
    pub number: u32,
    pub(crate) when: &'static str,
    pub(crate) change: &'static str,
    pub(crate) reason: &'static str,
}

/// Every amendment made after the freeze.
pub fn amendments() -> Vec<Amendment> {
    vec![Amendment {
        number: 3,
        when: "2026-10-05, after cross-validation of the candidate had begun and before the locked test was scored by any arm",
        change: "D-calibration is reported but no longer decides the claim: the requirement that its p-value is not below the frozen alpha is removed",
        reason: "under the heavy censoring of these data (most subjects are alive at the end of follow-up) the chi-square null of D-calibration does not hold: censored subjects spread their mass almost evenly over the bins, the statistic collapses, and simulation under the true model at this censoring never rejects, so the requirement could not fail for anything short of a grossly wrong model. Removing it makes no criterion easier for any arm to pass; the calibration slope and intercept requirements remain",
    }]
}

/// The criteria as the gate's requirements on the evidence `report` names,
/// with the amendments numbered in `pinned` applied.
pub fn requirements(c: &Criteria, pinned: &[u32]) -> Vec<Requirement> {
    let d_calibration_decides = !pinned.contains(&3);
    let mut v = vec![
        Requirement::Improves {
            interval: "ibs_0_15_diff".into(),
            lower_is_better: true,
        },
        Requirement::Within {
            value: "calibration_slope_10".into(),
            lo: c.calibration_slope_range.0,
            hi: c.calibration_slope_range.1,
        },
        Requirement::Covers {
            interval: "calibration_intercept_10".into(),
            target: 0.0,
        },
        Requirement::NotWorseBy {
            prefix: "subgroup:".into(),
            bound: c.subgroup_bound,
            lower_is_better: true,
        },
        // A model trained on shuffled outcomes scores no better (no lower) than age and sex.
        Requirement::Within {
            value: "permuted_minus_age_sex_ibs".into(),
            lo: 0.0,
            hi: f64::MAX,
        },
    ];
    if d_calibration_decides {
        v.push(Requirement::NotRejected {
            p_value: "d_calibration_p".into(),
            alpha: c.d_calibration_alpha,
        });
    }
    v
}
