// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that start, stop and
// review long training runs without ever holding one in their own process,
// for its clients. If your team needs expertise in operating learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Runs and what is decided about them: a run started, forked, replicated or
//! resumed as a detached job, a trial reviewed or excluded, and what a loop,
//! a study or a probe left behind.

use splinter_sdk::factory::{derive, resolve_run};
use splinter_sdk::project::{self, Detached};
use splinter_sdk::query;
use splinter_sdk::review::{self, Review, PROJECT_REVIEWS};

use super::{report_lines, SdkControl};
use crate::control::{derived, CampaignRead, Launch, Outcome};
use crate::model::{RunId, TrialKey};
use crate::sanitize::clean_line;

impl SdkControl {
    pub(super) fn launched(
        &self,
        detached: &Detached,
        drawn: &[(String, u64)],
        saved: Option<&str>,
    ) -> Outcome {
        let run = self.named(&detached.run);
        let mut notice = if detached.launched {
            format!(
                "run {} launched as job {}",
                run.0,
                clean_line(detached.job.spec.as_str())
            )
        } else {
            format!(
                "run {}: its controller job is {} already",
                run.0,
                clean_line(detached.job.state.as_str())
            )
        };
        for (name, seed) in drawn {
            notice.push_str(&format!("; drew {} = {seed}", clean_line(name)));
        }
        if let Some(saved) = saved {
            notice.push_str(&format!("; bindings written to {}", clean_line(saved)));
        }
        Outcome::Started { run, notice }
    }

    pub(super) fn start(&self, launch: &Launch) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let (resolution, out) = self.prepared(launch)?;
        let jobs = self.splinter.jobs();
        let detached = project::detach(
            self.config(),
            &jobs,
            controller,
            &resolution.resolved,
            &out,
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(self.launched(&detached, &resolution.drawn_seeds, launch.save.as_deref()))
    }

    pub(super) fn fork(&self, from: &RunId, launch: &Launch) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let (resolution, out) = self.prepared(launch)?;
        let source = self.dir(from);
        let jobs = self.splinter.jobs();
        let forked = project::fork(
            self.config(),
            &jobs,
            controller,
            &resolution.resolved,
            &[source.as_path()],
            &out,
        )
        .map_err(|e| e.to_string())?;
        Ok(self.launched(
            &forked.detached,
            &resolution.drawn_seeds,
            launch.save.as_deref(),
        ))
    }

    pub(super) fn replicate(&self, from: &RunId, out: &str) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let out = self.inside(out)?;
        let jobs = self.splinter.jobs();
        let forked = project::replicate(self.config(), &jobs, controller, &self.dir(from), &out)
            .map_err(|e| e.to_string())?;
        Ok(self.launched(&forked.detached, &forked.drawn, None))
    }

    pub(super) fn resume(&self, run: &RunId) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let dir = self.dir(run);
        let resolved = resolve_run(self.config(), &dir).map_err(|e| e.to_string())?;
        let jobs = self.splinter.jobs();
        let detached = project::detach(self.config(), &jobs, controller, &resolved, &dir, None)
            .map_err(|e| e.to_string())?;
        Ok(match self.launched(&detached, &[], None) {
            Outcome::Started { notice, .. } => Outcome::Done(notice),
            other => other,
        })
    }

    pub(super) fn review(
        &self,
        run: &RunId,
        target: &str,
        decision: review::Decision,
        note: &str,
    ) -> Result<Outcome, String> {
        let file = self.root().join(PROJECT_REVIEWS);
        let decided = Review {
            run: self
                .dir(run)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned()),
            target: target.to_owned(),
            decision,
            note: note.to_owned(),
            reviewer: self.config().jobs.owner.clone(),
        };
        review::append(&file, &decided)?;
        Ok(Outcome::Done(format!(
            "{} {} in {PROJECT_REVIEWS}",
            decision.as_str(),
            clean_line(target)
        )))
    }

    /// Rejects `trial` naming its trace, so every later dataset that reads
    /// the project's review file leaves it out.
    pub(super) fn exclude(&self, trial: &TrialKey, reason: &str) -> Result<Outcome, String> {
        let dir = self.dir(&trial.run);
        let slot = derived::slot_of(&dir, trial)?;
        let excluded = derive::review_trial(
            self.root(),
            &dir,
            &trial.stage,
            &slot,
            review::Decision::Rejected,
            reason,
            &self.config().jobs.owner,
        )
        .map_err(|e| e.to_string())?;
        Ok(Outcome::Done(format!(
            "rejected {}; later datasets leave it out ({PROJECT_REVIEWS})",
            clean_line(&excluded.target)
        )))
    }

    /// What a loop, a study or a probe left behind, as a report.
    pub(super) fn campaign(&self, read: &CampaignRead) -> Result<Outcome, String> {
        let text = |e: query::QueryError| e.to_string();
        let report = match read {
            CampaignRead::Loop { dir } => splinter_sdk::report::loop_generations(
                self.seed,
                &query::campaign::loop_generations(&self.inside(dir)?, self.seed).map_err(text)?,
            ),
            CampaignRead::Study { study, out } => {
                let file = self.inside(study)?;
                let written = std::fs::read_to_string(&file)
                    .map_err(|e| format!("{}: {e}", file.display()))?;
                let parsed = splinter_sdk::factory::study::Study::parse(&written)
                    .map_err(|e| e.to_string())?;
                splinter_sdk::report::study_arms(
                    &parsed.name,
                    self.seed,
                    &query::campaign::study_arms(&self.inside(out)?, &parsed, self.seed)
                        .map_err(text)?,
                )
            }
            CampaignRead::Probe { run } => splinter_sdk::report::probe(
                &query::campaign::probe_result(&self.inside(run)?, self.seed).map_err(text)?,
            ),
        };
        let lines = report_lines(&report);
        Ok(Outcome::Report {
            title: format!(
                "{} (intervals drawn with seed {})",
                clean_line(&read.what()),
                self.seed
            ),
            lines,
            failed: false,
        })
    }
}
