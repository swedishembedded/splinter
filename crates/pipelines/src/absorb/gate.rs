// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning from the sessions a person holds
// with an agent, for its clients. If your team needs expertise in
// evaluation-gated fine-tuning, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The nightly gate and the release it opens.
//!
//! The candidate and the champion (the base, before any release) are asked
//! each live claim's stopping paraphrases closed-book, greedily, under the
//! prompt each is deployed with, and the anchor suite under the default
//! prompt; [`splinter_eval::claim_gate::decide`] rules on the counts. When a
//! stance pass ran, both are also put the situations held out of its pairs
//! and the three stance rates may not fall below the champion's. The gate
//! reads the claims' own stopping paraphrases, the anchor suite and the
//! held-out stance items and nothing else: a sealed probe is never among
//! them.

use std::collections::BTreeMap;

use splinter_agent::CancelToken;
use splinter_core::claim::ClaimId;
use splinter_core::release::ReleaseId;
use splinter_core::terms::Distribution;
use splinter_eval::claim_gate::{decide, AnchorTally, ClaimGate, ClaimTally, Tally};
use splinter_eval::gate::{Check, GateConfig};
use splinter_knowledge::tasks::dedup::Seen;
use splinter_orchestrator::generation::GenerationMark;
use splinter_orchestrator::releases::{ReleaseGate, StoredRelease};

use super::kit::{ClaimKit, Live};
use super::stance::{self, Held};
use crate::graded::Probe;
use crate::release::probe::Suite;
use crate::release::serve::{self, ServeCheck};
use crate::release::{anchor, grade_arm, leakage, manifest, release_terms, Asked, Graded};
use crate::train::Candidate;
use splinter_model::local::{load_source, resolve_base};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_orchestrator::model_ref::arm_on;
use std::time::Duration;

/// Passes out of measured among the answers of one suite; none when the
/// suite could not be graded.
fn tally(graded: &Graded) -> Tally {
    let probes = graded.as_deref().unwrap_or_default();
    Tally {
        passed: probes.iter().filter(|p| p.verdict == Some(true)).count(),
        measured: probes.iter().filter(|p| p.verdict.is_some()).count(),
    }
}

/// The stopping paraphrases of each of `claims` as a suite, without the ones
/// a record `trained` on contains.
pub(super) fn claim_suites(
    ctx: &Context,
    claims: &[Live],
    kits: &BTreeMap<ClaimId, ClaimKit>,
    trained: &Seen,
) -> Result<Vec<(ClaimId, Suite)>, OrchestratorError> {
    let mut suites = Vec::new();
    for (id, _) in claims {
        let Some(kit) = kits.get(id) else { continue };
        let tasks = kit
            .stopping
            .iter()
            .map(|t| ctx.tasks().get(t))
            .collect::<Result<Vec<_>, _>>()?;
        let mut suite = Suite::of_tasks(format!("claim {id}"), tasks);
        leakage::exclude_leaked(&mut suite, trained);
        suites.push((id.clone(), suite));
    }
    Ok(suites)
}

/// The counts of the two arms on the claims' suites (the first answers of
/// each arm's grading, in suite order) and on the anchor suite, which follows
/// them when one is frozen.
pub(super) fn tallies(
    suites: &[(ClaimId, Suite)],
    anchor_frozen: bool,
    theirs: &[Graded],
    ours: &[Graded],
) -> (Vec<ClaimTally>, Option<AnchorTally>) {
    let claims = suites
        .iter()
        .enumerate()
        .map(|(n, (id, _))| ClaimTally {
            claim: id.to_string(),
            candidate: tally(&theirs[n]),
            champion: ours[n].as_ref().ok().map(|_| tally(&ours[n])),
        })
        .collect();
    let anchor = anchor_frozen
        .then(|| {
            let n = suites.len();
            let measured = |g: &Graded| g.as_ref().ok().map(|_| tally(g));
            Some(AnchorTally {
                candidate: measured(&theirs[n])?,
                champion: measured(&ours[n])?,
            })
        })
        .flatten();
    (claims, anchor)
}

/// The sample of stopping paraphrases the serve check re-asks through the
/// server, with the answers the model gave them in-process; none when no
/// paraphrase was graded in-process to compare with.
pub(super) fn served_sample(
    suites: &[(ClaimId, Suite)],
    graded: &[Graded],
    wanted: usize,
) -> Option<(Suite, Vec<Probe>)> {
    let mut tasks = Vec::new();
    let mut probes: Vec<Probe> = Vec::new();
    for ((_, suite), outcome) in suites.iter().zip(graded) {
        if let Ok(answers) = outcome {
            tasks.extend(suite.tasks.iter().cloned());
            probes.extend(answers.iter().cloned());
        }
    }
    let take = wanted.min(tasks.len());
    (take > 0).then(|| {
        (
            Suite::of_tasks(
                "stopping paraphrases (served sample)",
                tasks[..take].to_vec(),
            ),
            probes[..take].to_vec(),
        )
    })
}

/// What a night's candidate is decided on.
pub struct ClaimsDecision<'a> {
    /// The candidate.
    pub candidate: &'a Candidate,
    /// The release in use; the base before any.
    pub champion: Option<&'a StoredRelease>,
    /// The claims the candidate was trained on.
    pub live: &'a [Live],
    /// Their kits.
    pub kits: &'a BTreeMap<ClaimId, ClaimKit>,
    /// The items held out of the stance pairs, when a stance pass ran.
    pub held: Option<&'a Held>,
    /// The serve check's bounds.
    pub config: &'a GateConfig,
    /// Stops the gate.
    pub cancel: &'a CancelToken,
}

/// Decides the candidate against the champion on the live claims, and on the
/// stance items held out of the pairs when there are any.
pub fn decide_claims(
    ctx: &Context,
    decision: &ClaimsDecision<'_>,
) -> Result<ClaimGate, OrchestratorError> {
    let ClaimsDecision {
        candidate,
        champion,
        live,
        kits,
        held,
        config,
        cancel,
    } = *decision;
    let trained = leakage::trained_prompts(ctx, candidate)?;
    let suites = claim_suites(ctx, live, kits, &trained)?;
    let anchor_suite = anchor::current(ctx)?.map(|frozen| frozen.probe_suite());
    let mut all: Vec<(&Suite, Asked)> = suites.iter().map(|(_, s)| (s, Asked::Deployed)).collect();
    all.extend(anchor_suite.iter().map(|s| (s, Asked::Default)));

    let candidate_prompt = ctx.system_prompt_of(&candidate.datasets)?;
    let champion_prompt = match champion {
        Some(c) => ctx.system_prompt_of(&c.manifest.datasets)?,
        None => None,
    };
    // A consolidated checkpoint is the base itself: it has no adapter.
    let champion_adapter = champion
        .filter(|c| !c.is_consolidation())
        .map(StoredRelease::adapter)
        .transpose()?;
    let theirs = grade_arm(
        ctx,
        &arm_on(ctx.config(), &candidate.base, Some(&candidate.adapter)),
        candidate_prompt.as_deref(),
        &all,
        cancel,
    )?;
    let ours = grade_arm(
        ctx,
        &arm_on(ctx.config(), &candidate.base, champion_adapter),
        champion_prompt.as_deref(),
        &all,
        cancel,
    )?;
    let (claims, anchor) = tallies(&suites, anchor_suite.is_some(), &theirs, &ours);
    let serve = serve_check(
        ctx,
        candidate,
        &suites,
        &theirs,
        candidate_prompt.as_deref(),
        config,
        cancel,
    )?;
    let gate = decide(claims, anchor, serve);
    let Some(held) = held.filter(|h| !h.is_empty()) else {
        return Ok(gate);
    };
    let theirs = stance::measure(
        ctx,
        &arm_on(ctx.config(), &candidate.base, Some(&candidate.adapter)),
        candidate_prompt.as_deref(),
        held,
        cancel,
    )?;
    let ours = stance::measure(
        ctx,
        &arm_on(ctx.config(), &candidate.base, champion_adapter),
        champion_prompt.as_deref(),
        held,
        cancel,
    )?;
    Ok(gate.with_stance(stance::compare(theirs, ours)))
}

/// Plain brain serves the candidate and answers a sample of the stopping
/// paraphrases as the candidate does in-process.
fn serve_check(
    ctx: &Context,
    candidate: &Candidate,
    suites: &[(ClaimId, Suite)],
    graded: &[Graded],
    system: Option<&str>,
    config: &GateConfig,
    cancel: &CancelToken,
) -> Result<Check<splinter_eval::gate::Serve>, OrchestratorError> {
    let Some((sample, probes)) = served_sample(suites, graded, config.serve_sample) else {
        return Ok(Check::unmeasured(
            "no stopping paraphrase was graded in-process to compare with",
        ));
    };
    let base = load_source(
        &resolve_base(&candidate.base)
            .map_err(|e| OrchestratorError::Refused(format!("the policy base: {e}")))?,
    );
    serve::check(
        ctx,
        &ServeCheck {
            binary: ctx.config().brain_binary.as_deref(),
            base: &base,
            adapter: Some(&candidate.adapter),
            adapter_digest: &candidate.adapter_digest,
            system,
            sample: &sample,
            in_process: &probes,
            startup: Duration::from_secs(config.serve_startup_secs),
        },
        cancel,
    )
}

/// Writes the release `gate` opened and moves `alias` to it from the
/// champion. The candidate was trained from the base, so the release's
/// parent is the champion it replaces: the lineage retention and rollback
/// walk.
pub fn publish(
    ctx: &Context,
    alias: &str,
    candidate: &Candidate,
    champion: Option<&StoredRelease>,
    gate: ClaimGate,
) -> Result<ReleaseId, OrchestratorError> {
    let terms = release_terms(candidate, champion);
    let mut made = manifest(
        ctx,
        candidate,
        ReleaseGate::Claims {
            report: Box::new(gate),
        },
        terms,
        Distribution::Restricted,
    )?;
    let champion_id = champion.map(|c| c.id.clone());
    made.parent = champion_id.clone();
    // The adapter sits on the base of the generation the champion is in.
    made.generation = Some(GenerationMark {
        epoch: champion.map_or(0, StoredRelease::epoch),
        base: champion.and_then(StoredRelease::base_release),
        consolidation: None,
    });
    let store = ctx.releases();
    let stored = store.put(&made)?;
    store.move_alias(
        alias,
        champion_id.as_ref(),
        &stored.id,
        &ctx.clock().utc_now(),
    )?;
    ctx.repin_policy(alias);
    Ok(stored.id)
}
