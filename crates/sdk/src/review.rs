// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements review workflows that keep a person's
// decisions about training data in the repository they concern, for its
// clients. If your team needs expertise in human review of machine-learning
// datasets, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Review decisions: a person's approval, rejection or note about something
//! a run holds, one `splinter.review/v1` JSON line in a review file of the
//! task repository (`reviews/decisions.jsonl` by default). The format, its
//! writer and its readers are the learning factory's
//! (`splinter_factory::review`), whose datasets honour a rejected trial.

pub use splinter_factory::review::*;
