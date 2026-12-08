// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements curricula that spend a learner's solver and
// training budget where it still learns, for its clients. If your team needs
// expertise in curriculum design or continual learning, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The curriculum: solver and training budget spent where learning
//! happens.
//!
//! * [`frontier`] - the parameters of a pass@k measurement (k attempts per
//!   task, how the policy samples them) and the tally of a set's graded
//!   attempts per task.
//! * [`teacher`] - a task the student never solves closed-book is solved
//!   once more by a teacher, open-book, with the task's grounding material
//!   shown; a verified teacher's answer is how the policy learns what it
//!   does not know.
//! * [`corrections`] - the attempts that failed or got stuck are continued
//!   by a teacher from the state the student actually reached, verified with
//!   the task's own hidden checks, and kept as training material in which
//!   the student's prefix is context and the teacher's actions supervised.
//! * [`capability`] - competence per capability of the examiner's taxonomy
//!   (pass rates with intervals, failure classes) and the capabilities
//!   transfer exercises are requested for.
//! * [`mastery`] - each concept's rolling pass rate per release, from the
//!   student's closed-book solves; `status` shows the weakest.
//!
//! What a task exercises is [`splinter_knowledge::concepts`]' rule: the
//! concepts it declares, else the (source, section) pairs its evidence
//! falls in, else its kind.

pub mod capability;
pub mod corrections;
pub mod frontier;
pub mod mastery;
pub mod teacher;
