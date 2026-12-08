// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-set curation that projects
// verified agent experience into supervised datasets, for its clients. If
// your team needs expertise in dataset curation for fine-tuning, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: what every view of a dataset build writes, and which options it
//! takes.
//!
//! * Each view, under representative options, projects one fixed set of
//!   graded benchmark trials and answered conversations grounded in a
//!   source into the same records, byte for byte, and the
//!   same report (records, exclusions, curation, split, groups) as the
//!   golden files under `tests/fixtures/dataset_views/` hold. A view that
//!   cannot be built from the trials refuses the build with the same reason.
//! * Which options each view accepts is pinned: an option a view does not
//!   take is refused, naming it.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use crate::common;

use common::bench::{context, export, Trial, NO_OPTIONS};
use serde_json::json;
use splinter_core::annotation::{Annotation, AnnotationBody, Outcome, Producer, Strength};
use splinter_core::experience::{
    Environment, Experience, ExperienceId, PrivilegedKind, Provenance, Span, Task,
};
use splinter_core::source::{CapturedSource, Origin, PartContent, PartRef, SourceId};
use splinter_data::curation::PassCuration;
use splinter_orchestrator::Context;
use splinter_pipelines::bench::ingest_bench_trials;
use splinter_pipelines::datasets::{
    build, AdvantageKind, BuildRequest, Control, HistoryCuration, RewardPreset, RlBuild, Strip,
    TransitionBuild, ViewName, VoiceBuild,
};
use splinter_store::experiences::{ExperienceSet, SetId};

/// The trials every golden is projected from: three attempts at one task
/// (a pass, two fails that went another way), a pass that reads the
/// repository's history, and a traced pass and a fail of a second task.
fn trials() -> Vec<Trial> {
    let books = |name, pass, command| {
        Trial::new(name, "org/books", Some("train"), pass)
            .at_commit("c0ffee")
            .command(command)
            .scored()
    };
    let tools = |name, pass, command| {
        Trial::new(name, "org/tools", Some("train"), pass)
            .at_commit("beef")
            .command(command)
            .scored()
    };
    vec![
        books("p1", true, "make test"),
        books("f1", false, "ls"),
        books("f2", false, "cat main.c"),
        books("h1", true, "git log --oneline -5"),
        tools("p2", true, "make").traced(),
        tools("f3", false, "pwd"),
    ]
}

/// Three letters, captured as one source under a fixed origin (a path the
/// letters were never read from: a scratch directory's would change the
/// source's identity every run). Each is long enough for a passage the voice
/// view keeps.
fn letters(ctx: &Context) -> SourceId {
    let parts = ["orchard", "catalogue", "millrace"]
        .iter()
        .enumerate()
        .map(|(n, topic)| {
            let words: Vec<String> = (0..90).map(|i| format!("{topic}{i}")).collect();
            PartContent {
                name: format!("letter-{n}.txt"),
                media_type: "text/plain".into(),
                bytes: format!("To a friend\nMonticello, 180{n}\n\n{}.\n", words.join(" "))
                    .into_bytes(),
            }
        })
        .collect();
    let captured = CapturedSource::new(
        Origin::Document {
            path: "/letters".into(),
        },
        parts,
        ctx.clock(),
    )
    .unwrap();
    ctx.sources().put_source(&captured).unwrap()
}

/// A conversation grounded in letter `n` of `source`, answered without a run
/// and decided `outcome` by a formal check.
fn conversation(ctx: &Context, source: &SourceId, n: usize, outcome: Outcome) -> ExperienceId {
    let name = format!("letter-{n}.txt");
    let found = ctx.sources().get_source(source).unwrap();
    let part = found.part(&name).unwrap();
    let span = Span::in_part(
        PartRef {
            source: source.clone(),
            name,
        },
        part.content.clone(),
        0,
        part.bytes,
    )
    .unwrap();
    let task = Task::new(
        "converse",
        vec![span],
        Environment::closed_book(),
        format!("What does letter {n} ask for?"),
        vec![],
    )
    .unwrap();
    let experience = Experience::answered_without_a_run(
        task,
        &format!("Letter {n} asks for help on the farm."),
        Provenance::new("scripted/teacher", ctx.clock()),
    )
    .unwrap();
    let store = ctx.experiences();
    let id = store.put(&experience).unwrap();
    store
        .annotate(&Annotation {
            experience: id.clone(),
            producer: Producer {
                name: "scripted/checker".into(),
                version: "1".into(),
            },
            body: AnnotationBody::Verdict {
                outcome,
                strength: Strength::Formal,
                evidence: serde_json::Value::Null,
            },
        })
        .unwrap();
    id
}

/// The fixture's experience sets.
struct Sets {
    /// The ingested benchmark trials.
    trials: SetId,
    /// Three conversations grounded in a source: two passed, one failed.
    conversations: SetId,
}

impl Sets {
    /// The sets `view` is built from: an agent run's actions come from the
    /// trials alone (a conversation answered without a run states no system
    /// prompt they could share), a source's text from the conversations,
    /// and a final answer or verdict from both.
    fn of(&self, view: ViewName) -> Vec<SetId> {
        match view {
            ViewName::SftStep
            | ViewName::Preference
            | ViewName::Feedback
            | ViewName::PolicyGradient
            | ViewName::SelfDistill
            | ViewName::Transition => vec![self.trials.clone()],
            ViewName::Retrieval | ViewName::Denoise | ViewName::Cpt | ViewName::Voice => {
                vec![self.conversations.clone()]
            }
            _ => vec![self.trials.clone(), self.conversations.clone()],
        }
    }
}

/// A context over the fixture, and its sets.
fn fixture(test: &str) -> (common::Scratch, Context, Sets) {
    let (scratch, ctx) = context(test);
    let dir = export(&scratch.0.join("export"), &trials());
    let done = ingest_bench_trials(&ctx, &[dir], NO_OPTIONS).unwrap();
    assert!(done.refused.is_empty(), "{:?}", done.refused);
    let source = letters(&ctx);
    let members = [(0, Outcome::Pass), (1, Outcome::Pass), (2, Outcome::Fail)]
        .into_iter()
        .map(|(n, outcome)| conversation(&ctx, &source, n, outcome))
        .collect();
    let conversations = ctx
        .experiences()
        .put_set(&ExperienceSet {
            name: "conversations".into(),
            members,
        })
        .unwrap();
    let sets = Sets {
        trials: done.train_set.unwrap(),
        conversations,
    };
    (scratch, ctx, sets)
}

/// A build of the fixture through `view` with every other option at its
/// default.
fn request(sets: &Sets, view: ViewName) -> BuildRequest {
    BuildRequest {
        sets: sets.of(view),
        view,
        strip: None,
        min_strength: None,
        system_prompt: None,
        export_only: false,
        limit: None,
        voice: VoiceBuild::default(),
        max_block: None,
        split_over_block: false,
        pack: false,
        control: Control::Verified,
        serialise_calls: false,
        only_actions: None,
        roles: None,
        images: false,
        rl: RlBuild::default(),
        transition: TransitionBuild::default(),
        practice: Vec::new(),
        history: HistoryCuration::default(),
        pass_curation: PassCuration::default(),
        split_seed: None,
        base: None,
    }
}

/// The golden cases: a name and the request it builds.
fn cases(sets: &Sets) -> Vec<(&'static str, BuildRequest)> {
    let r = |view| request(sets, view);
    vec![
        ("sft-final", r(ViewName::SftFinal)),
        ("sft-step", r(ViewName::SftStep)),
        (
            "sft-step-packed",
            BuildRequest {
                pack: true,
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-history-keep",
            BuildRequest {
                history: HistoryCuration::Keep,
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-history-truncate",
            BuildRequest {
                history: HistoryCuration::Truncate,
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-only-actions",
            BuildRequest {
                only_actions: Some(vec!["shell".into()]),
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-roles",
            BuildRequest {
                roles: Some(vec!["main".into()]),
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-serialised",
            BuildRequest {
                serialise_calls: true,
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-unverified",
            BuildRequest {
                control: Control::Unverified,
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-shuffled",
            BuildRequest {
                // seed: a golden holds the records this seed draws
                control: Control::ShuffledInstructions { seed: 7 },
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-curated",
            BuildRequest {
                pass_curation: PassCuration {
                    final_answer: true,
                    distinct_calls: true,
                    per_task: Some(1),
                    ignore_call_arguments: Vec::new(),
                },
                ..r(ViewName::SftStep)
            },
        ),
        (
            "sft-step-shaped-output",
            BuildRequest {
                limit: Some(2),
                system_prompt: Some("You are the student.".into()),
                // seed: a golden holds the records this seed draws
                split_seed: Some(11),
                min_strength: Some(Strength::Executable),
                ..r(ViewName::SftStep)
            },
        ),
        ("critic", r(ViewName::Critic)),
        ("preference", r(ViewName::Preference)),
        (
            "preference-one-pair",
            BuildRequest {
                rl: RlBuild {
                    pairs_per_group: Some(1),
                    // seed: a golden holds the records this seed draws
                    pair_seed: Some(3),
                    ..RlBuild::default()
                },
                history: HistoryCuration::Keep,
                ..r(ViewName::Preference)
            },
        ),
        ("feedback", r(ViewName::Feedback)),
        (
            "feedback-history-keep",
            BuildRequest {
                history: HistoryCuration::Keep,
                serialise_calls: true,
                ..r(ViewName::Feedback)
            },
        ),
        ("verifier", r(ViewName::Verifier)),
        ("decision", r(ViewName::Decision)),
        (
            "retrieval",
            BuildRequest {
                export_only: true,
                ..r(ViewName::Retrieval)
            },
        ),
        (
            "outcome",
            BuildRequest {
                export_only: true,
                ..r(ViewName::Outcome)
            },
        ),
        ("denoise", r(ViewName::Denoise)),
        ("cpt", r(ViewName::Cpt)),
        ("voice", r(ViewName::Voice)),
        (
            "voice-writer",
            BuildRequest {
                voice: VoiceBuild {
                    writer: Some("The Writer".into()),
                    token_budget: Some(40),
                    max_family_share: Some(1.0),
                    describe: None,
                },
                ..r(ViewName::Voice)
            },
        ),
        (
            "cpt-limited",
            BuildRequest {
                limit: Some(2),
                ..r(ViewName::Cpt)
            },
        ),
        ("rehearsal", r(ViewName::Rehearsal)),
        ("policy-gradient", r(ViewName::PolicyGradient)),
        (
            "policy-gradient-shaped-packed",
            BuildRequest {
                pack: true,
                rl: RlBuild {
                    reward_metrics: vec![("build_success".into(), 1.0)],
                    fail_ceiling: Some(0.25),
                    advantage: AdvantageKind::MeanCentred,
                    ..RlBuild::default()
                },
                ..r(ViewName::PolicyGradient)
            },
        ),
        (
            "policy-gradient-cliff",
            BuildRequest {
                rl: RlBuild {
                    cliff_distill: true,
                    sampled_only: true,
                    ..RlBuild::default()
                },
                ..r(ViewName::PolicyGradient)
            },
        ),
        ("self-distill", r(ViewName::SelfDistill)),
        ("transition", r(ViewName::Transition)),
        (
            "transition-weighted",
            BuildRequest {
                transition: TransitionBuild {
                    loss_weight: Some(0.5),
                    per_transition_cap: Some(1),
                },
                only_actions: Some(vec!["shell".into()]),
                ..r(ViewName::Transition)
            },
        ),
        (
            "transition-shuffled",
            BuildRequest {
                // seed: a golden holds the records this seed draws
                control: Control::ShuffledInstructions { seed: 5 },
                ..r(ViewName::Transition)
            },
        ),
    ]
}

/// Where the golden files are.
fn goldens() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dataset_views")
}

/// What a build wrote, as the golden holds it: the records file, and the
/// report without the paths of the scratch state root; or the refusal.
fn outcome(ctx: &Context, request: &BuildRequest) -> (String, String) {
    match build(ctx, request) {
        Ok(built) => {
            let records = std::fs::read_to_string(&built.path).unwrap();
            let report = json!({
                "dataset": built.dataset,
                "view": built.view,
                "objective": built.objective,
                "format": built.format,
                "records": built.records,
                "excluded": built.excluded,
                "curation": built.curation,
                "split": built.split,
                "groups": built.groups,
                "tokens": built.tokens,
            });
            (
                records,
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
        }
        Err(refused) => (String::new(), format!("refused: {refused}\n")),
    }
}

#[test]
fn every_view_writes_the_golden_records_of_the_fixture_trials() {
    let (scratch, ctx, sets) = fixture("dataset-views-golden");
    let mut differ = Vec::new();
    for (name, request) in cases(&sets) {
        let (records, report) = outcome(&ctx, &request);
        for (file, actual) in [
            (format!("{name}.jsonl"), records),
            (format!("{name}.report"), report),
        ] {
            let golden = std::fs::read_to_string(goldens().join(&file)).unwrap_or_default();
            if golden != actual {
                let out = scratch.0.join("actual");
                std::fs::create_dir_all(&out).unwrap();
                std::fs::write(out.join(&file), &actual).unwrap();
                differ.push(file);
            }
        }
    }
    // The actual files are kept for the diff only when something differs.
    if !differ.is_empty() {
        let kept = scratch.0.with_extension("actual");
        let _ = std::fs::remove_dir_all(&kept);
        std::fs::rename(scratch.0.join("actual"), &kept).unwrap();
        panic!(
            "{} golden file(s) differ; the actual ones are in {}: {differ:?}",
            differ.len(),
            kept.display()
        );
    }
}

/// An option set to something other than its default, by the name a build
/// refuses it under.
type Setting = (&'static str, fn(&mut BuildRequest));

fn settings() -> Vec<Setting> {
    vec![
        ("--strip", |r| {
            r.strip = Some(Strip::Keep(vec![PrivilegedKind::Hint]))
        }),
        ("--min-strength", |r| {
            r.min_strength = Some(Strength::Judged)
        }),
        ("--pack", |r| r.pack = true),
        ("--control unverified", |r| r.control = Control::Unverified),
        ("--control shuffled", |r| {
            // seed: only whether the option is refused is compared; any value
            r.control = Control::ShuffledInstructions { seed: 1 }
        }),
        ("--serialise-calls", |r| r.serialise_calls = true),
        ("--only-actions", |r| {
            r.only_actions = Some(vec!["shell".into()])
        }),
        ("--roles", |r| r.roles = Some(vec!["main".into()])),
        ("--images", |r| r.images = true),
        ("--repository-history", |r| {
            r.history = HistoryCuration::Keep
        }),
        ("--distinct-calls", |r| {
            r.pass_curation.distinct_calls = true
        }),
        ("--reward", |r| r.rl.reward = RewardPreset::ShapedPartial),
        ("--advantage", |r| {
            r.rl.advantage = AdvantageKind::MeanCentred
        }),
        ("--cliff-distill", |r| r.rl.cliff_distill = true),
        ("--sampled-only", |r| r.rl.sampled_only = true),
        ("--pairs-per-group", |r| r.rl.pairs_per_group = Some(1)),
        ("--loss-weight", |r| r.transition.loss_weight = Some(0.5)),
        ("--per-transition-cap", |r| {
            r.transition.per_transition_cap = Some(1)
        }),
        ("--writer", |r| r.voice.writer = Some("W".into())),
        ("--token-budget", |r| r.voice.token_budget = Some(10)),
        ("--max-family-share", |r| {
            r.voice.max_family_share = Some(0.5)
        }),
        ("--split-over-block", |r| r.split_over_block = true),
        ("--system-prompt", |r| r.system_prompt = Some("S".into())),
        ("--limit", |r| r.limit = Some(1)),
        // seed: only whether the option is refused is compared; any value
        ("--split-seed", |r| r.split_seed = Some(1)),
    ]
}

/// For each view, each option's fate: `R` refused naming the option, `.`
/// accepted (built, or refused for a reason of the trials').
const ACCEPTED: &str = "\
view             strip min pack ctlU ctlS ser only role img hist cur rwd adv clif smp pair lw cap wri tok fam spl sys lim seed
sft-final        .     .   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
sft-step         .     .   .    .    .    .   .    .    .   .    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
critic           .     .   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
preference       .     .   R    R    R    .   .    .    R   .    .   R   R   R    R   .    R  R   .   .   .   .   .   .   .
feedback         .     .   R    R    R    .   .    .    R   .    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
verifier         .     .   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
decision         .     .   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
retrieval        .     .   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
outcome          .     .   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
denoise          .     R   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
cpt              R     R   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
voice            R     R   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
rehearsal        .     R   R    R    R    R   .    .    R   R    .   R   R   R    R   R    R  R   .   .   .   .   .   .   .
policy-gradient  .     .   .    R    R    .   .    .    .   R    .   .   .   .    .   R    R  R   .   .   .   .   .   .   .
self-distill     .     .   R    R    R    .   .    .    .   R    .   .   .   R    .   R    R  R   .   .   .   .   .   .   .
transition       .     R   R    R    .    .   .    .    R   R    .   R   R   R    R   R    .  .   .   .   .   .   .   .   .
";

#[test]
fn each_view_refuses_the_options_it_does_not_take() {
    let (_scratch, ctx, sets) = fixture("dataset-views-options");
    let mut table = String::from(ACCEPTED.lines().next().unwrap());
    table.push('\n');
    for view in ViewName::ALL {
        let mut row = format!("{:<17}", view.as_str());
        for (flag, set_option) in settings() {
            let mut asked = request(&sets, view);
            set_option(&mut asked);
            let option = flag.split(' ').next().unwrap();
            let cell = match build(&ctx, &asked) {
                Err(e) if e.to_string().contains(option) => "R",
                _ => ".",
            };
            row.push_str(cell);
            row.push(' ');
        }
        table.push_str(row.trim_end());
        table.push('\n');
    }
    let normalised = |t: &str| -> Vec<Vec<String>> {
        t.lines()
            .map(|l| l.split_whitespace().map(str::to_string).collect())
            .collect()
    };
    assert_eq!(
        normalised(&table),
        normalised(ACCEPTED),
        "the options each view takes changed:\n{table}"
    );
}
