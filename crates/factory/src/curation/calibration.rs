// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A decision model measured against a person on a labelled collection
//! that none of its examples come from.
//!
//! Each labelled trajectory has a person's [`Label`] and the model's
//! proposal about it. [`measure`] counts, each with its two-sided Wilson
//! score interval ([`Share::wilson`]):
//!
//! - false acceptance: of the trajectories the person rejected and the
//!   model decided, the share it approved;
//! - false rejection: of those the person approved and the model decided,
//!   the share it rejected;
//! - admission agreement: of every labelled trajectory, the share the model
//!   decided as the person did (a proposal without a decision disagrees);
//! - disposition agreement: of the messages either of them gave a
//!   disposition, in the trajectories both approved, the share they gave
//!   the same one. Messages are the units, so the interval is narrower
//!   than one over trajectories would be.
//!
//! A model's stated confidence counts for nothing: only these measures do.
//! [`shortfalls`] holds them to a policy's criteria, each at the
//! conservative end of its interval; an unmeasured share meets no
//! criterion. A calibration (`splinter.curation-calibration/v1`, appended
//! to `curation/calibrations.jsonl`) names the policy, the examples and the
//! model binding it measured; a proposal made under the same three is
//! routed to a person unless the latest such calibration met every
//! criterion.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;
use splinter_eval::pilot::Share;

use super::grading::PolicyRef;
use super::policy::CalibrationCriteria;
use super::proposal::{Admit, DecisionReply};
use crate::project_records::{self, RecordError};
use crate::refine::Disposition;

/// The schema of a calibration.
pub const CALIBRATION_SCHEMA: &str = "splinter.curation-calibration/v1";

/// A person's decision about a labelled trajectory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Label {
    /// The trace.
    pub trace: Digest,
    /// Admitted or not.
    pub admission: Admit,
    /// The dispositions the person set, by step.
    pub dispositions: BTreeMap<u64, Disposition>,
}

/// What a calibration measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    /// Labelled trajectories.
    pub labelled: usize,
    /// Of them, the ones whose proposal holds no decision.
    pub abstained: usize,
    /// Approvals of what the person rejected.
    pub false_acceptance: Option<Share>,
    /// Rejections of what the person approved.
    pub false_rejection: Option<Share>,
    /// Agreement on admission.
    pub admission_agreement: Option<Share>,
    /// Agreement on message dispositions.
    pub disposition_agreement: Option<Share>,
}

/// The measures of the model's `decisions` (by trace; `None` for a
/// proposal without a decision) against the person's `labels`.
///
/// # Errors
/// A labelled trace has no proposal.
pub fn measure(
    labels: &[Label],
    decisions: &BTreeMap<Digest, Option<DecisionReply>>,
) -> Result<Measured, String> {
    let (mut fa, mut rejected) = (0, 0);
    let (mut fr, mut approved) = (0, 0);
    let (mut agree, mut abstained) = (0, 0);
    let (mut same, mut units) = (0, 0);
    for label in labels {
        let decision = decisions
            .get(&label.trace)
            .ok_or_else(|| format!("the labelled trajectory {} has no proposal", label.trace))?;
        let Some(decision) = decision else {
            abstained += 1;
            continue;
        };
        let proposed = decision.admission.decision;
        if proposed == label.admission {
            agree += 1;
        }
        match label.admission {
            Admit::Reject => {
                rejected += 1;
                fa += usize::from(proposed == Admit::Approve);
            }
            Admit::Approve => {
                approved += 1;
                fr += usize::from(proposed == Admit::Reject);
                if proposed == Admit::Approve {
                    let model = decision.dispositions();
                    let steps: std::collections::BTreeSet<&u64> =
                        model.keys().chain(label.dispositions.keys()).collect();
                    for step in steps {
                        units += 1;
                        same += usize::from(model.get(step) == label.dispositions.get(step));
                    }
                }
            }
        }
    }
    Ok(Measured {
        labelled: labels.len(),
        abstained,
        false_acceptance: Share::wilson(fa, rejected),
        false_rejection: Share::wilson(fr, approved),
        admission_agreement: Share::wilson(agree, labels.len()),
        disposition_agreement: Share::wilson(same, units),
    })
}

/// Every criterion of `criteria` that `measured` does not meet, each said;
/// none when it meets them all.
#[must_use]
pub fn shortfalls(measured: &Measured, criteria: &CalibrationCriteria) -> Vec<String> {
    let mut out = Vec::new();
    if measured.labelled < criteria.min_labelled {
        out.push(format!(
            "{} labelled trajectories, and a calibration rests on at least {}",
            measured.labelled, criteria.min_labelled
        ));
    }
    let mut most = |name: &str, share: Option<Share>, bound: f64| match share {
        Some(s) if s.high <= bound => {}
        Some(s) => out.push(format!(
            "{name} may be as high as {:.3} (Wilson interval), above the {bound} allowed",
            s.high
        )),
        None => out.push(format!("{name} was not measured")),
    };
    most(
        "false acceptance",
        measured.false_acceptance,
        criteria.max_false_acceptance,
    );
    most(
        "false rejection",
        measured.false_rejection,
        criteria.max_false_rejection,
    );
    let mut least = |name: &str, share: Option<Share>, bound: f64| match share {
        Some(s) if s.low >= bound => {}
        Some(s) => out.push(format!(
            "{name} may be as low as {:.3} (Wilson interval), below the {bound} required",
            s.low
        )),
        None => out.push(format!("{name} was not measured")),
    };
    least(
        "admission agreement",
        measured.admission_agreement,
        criteria.min_admission_agreement,
    );
    if let Some(bound) = criteria.min_disposition_agreement {
        least(
            "disposition agreement",
            measured.disposition_agreement,
            bound,
        );
    }
    out
}

/// A decision model measured under a policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationRecord {
    /// Always [`CALIBRATION_SCHEMA`].
    pub schema: String,
    /// The policy.
    pub policy: PolicyRef,
    /// The digest of the examples the model was shown.
    pub examples: Digest,
    /// The model reference its role was bound to.
    pub binding: String,
    /// The labelled traces.
    pub labelled: Vec<Digest>,
    /// What was measured.
    pub measured: Measured,
    /// The criteria held against it.
    pub criteria: CalibrationCriteria,
    /// The criteria it fell short of; none when it met them all.
    pub shortfalls: Vec<String>,
    /// When, in Unix seconds.
    pub at: u64,
}

impl CalibrationRecord {
    /// Whether it met every criterion.
    #[must_use]
    pub fn meets(&self) -> bool {
        self.shortfalls.is_empty()
    }
}

/// Appends `record` to the calibration file `file`.
///
/// # Errors
/// The file cannot be written.
pub fn append(file: &Path, record: &CalibrationRecord) -> Result<(), RecordError> {
    project_records::append_to(file, record)
}

/// Every calibration of the calibration file `file`, in the order written.
///
/// # Errors
/// The file cannot be read, or a line is not a calibration.
pub fn read(file: &Path) -> Result<Vec<CalibrationRecord>, RecordError> {
    project_records::read_from(file)
}

/// The latest calibration of the policy digest `policy` with the examples
/// `examples` and the binding `binding`.
#[must_use]
pub fn latest<'a>(
    records: &'a [CalibrationRecord],
    policy: &Digest,
    examples: &Digest,
    binding: &str,
) -> Option<&'a CalibrationRecord> {
    records
        .iter()
        .rev()
        .find(|r| &r.policy.digest == policy && &r.examples == examples && r.binding == binding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curation::proposal::{AdmissionDecision, MessageDecision};
    use crate::refine::MessageId;

    fn decision(admit: Admit, steps: &[(u64, Disposition)]) -> DecisionReply {
        let trace = Digest::of(b"x");
        DecisionReply {
            admission: AdmissionDecision {
                decision: admit,
                objectives: Vec::new(),
            },
            messages: steps
                .iter()
                .map(|(s, d)| MessageDecision {
                    message: MessageId::new(trace.clone(), *s),
                    disposition: *d,
                    reason: "r".into(),
                })
                .collect(),
            reason: "r".into(),
            needs_person: false,
        }
    }

    #[test]
    fn false_acceptance_and_rejection_are_counted_apart_and_an_abstention_disagrees() {
        let t = |i: u8| Digest::of(&[i]);
        let label = |i, admit, d: &[(u64, Disposition)]| Label {
            trace: t(i),
            admission: admit,
            dispositions: d.iter().copied().collect(),
        };
        let labels = vec![
            label(1, Admit::Reject, &[]),
            label(2, Admit::Reject, &[]),
            label(3, Admit::Approve, &[(2, Disposition::ContextOnly)]),
            label(4, Admit::Approve, &[]),
            label(5, Admit::Approve, &[]),
        ];
        let decisions = BTreeMap::from([
            (t(1), Some(decision(Admit::Approve, &[]))),
            (t(2), Some(decision(Admit::Reject, &[]))),
            (
                t(3),
                Some(decision(
                    Admit::Approve,
                    &[(2, Disposition::ContextOnly), (3, Disposition::Omit)],
                )),
            ),
            (t(4), Some(decision(Admit::Reject, &[]))),
            (t(5), None),
        ]);
        let m = measure(&labels, &decisions).unwrap();
        assert_eq!(m.abstained, 1);
        let fa = m.false_acceptance.unwrap();
        assert_eq!((fa.successes, fa.total), (1, 2));
        let fr = m.false_rejection.unwrap();
        assert_eq!(
            (fr.successes, fr.total),
            (1, 2),
            "the abstention is in neither"
        );
        let agree = m.admission_agreement.unwrap();
        assert_eq!((agree.successes, agree.total), (2, 5));
        let d = m.disposition_agreement.unwrap();
        assert_eq!((d.successes, d.total), (1, 2));
        let criteria = CalibrationCriteria {
            min_labelled: 10,
            max_false_acceptance: 0.1,
            max_false_rejection: 1.0,
            min_admission_agreement: 0.0,
            min_disposition_agreement: Some(0.0),
        };
        let short = shortfalls(&m, &criteria);
        assert_eq!(short.len(), 2, "{short:?}");

        let mut missing = decisions.clone();
        missing.remove(&t(1));
        assert!(measure(&labels, &missing).is_err());
        let none = measure(&labels[..2], &decisions).unwrap();
        assert!(none.false_rejection.is_none(), "unmeasured is absent");
        assert!(shortfalls(&none, &criteria)
            .iter()
            .any(|s| s.contains("false rejection was not measured")));
    }
}
