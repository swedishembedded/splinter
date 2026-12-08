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
//! * A view is asked only for the options it reads, each view's options a
//!   type of their own; a combination of them it cannot honour is refused,
//!   naming what conflicts.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use crate::common;

use common::bench::{context, export, Trial, NO_OPTIONS};
use serde_json::json;
use splinter_core::annotation::{Annotation, AnnotationBody, Outcome, Producer, Strength};
use splinter_core::chat::LossWeight;
use splinter_core::experience::{Environment, Experience, ExperienceId, Provenance, Span, Task};
use splinter_core::source::{CapturedSource, Origin, PartContent, PartRef, SourceId};
use splinter_data::curation::PassCuration;
use splinter_orchestrator::Context;
use splinter_pipelines::bench::ingest_bench_trials;
use splinter_pipelines::datasets::{
    build, AdvantageKind, AttemptOptions, BuildRequest, Control, FeedbackOptions, GradedOptions,
    HistoryCuration, OutputOptions, PolicyGradientOptions, PreferenceOptions, RewardOptions,
    RewardPreset, RunFilters, SftStepOptions, TransitionOptions, ViewName, ViewOptions,
    VoiceOptions,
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

/// A build of the fixture through `view`, its records written as projected.
fn request(sets: &Sets, view: ViewOptions) -> BuildRequest {
    BuildRequest::new(sets.of(view.name()), view)
}

/// The golden cases: a name and the request it builds.
fn cases(sets: &Sets) -> Vec<(&'static str, BuildRequest)> {
    let r = |view: ViewName| request(sets, ViewOptions::default_of(view));
    let sft_step = |options: SftStepOptions| request(sets, ViewOptions::SftStep(options));
    let exported = |view: ViewName| BuildRequest {
        output: OutputOptions {
            export_only: true,
            ..OutputOptions::default()
        },
        ..r(view)
    };
    vec![
        ("sft-final", r(ViewName::SftFinal)),
        ("sft-step", r(ViewName::SftStep)),
        (
            "sft-step-packed",
            sft_step(SftStepOptions {
                pack: true,
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-history-keep",
            sft_step(SftStepOptions {
                history: HistoryCuration::Keep,
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-history-truncate",
            sft_step(SftStepOptions {
                history: HistoryCuration::Truncate,
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-only-actions",
            sft_step(SftStepOptions {
                filters: RunFilters {
                    only_actions: vec!["shell".into()],
                    ..RunFilters::default()
                },
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-roles",
            sft_step(SftStepOptions {
                filters: RunFilters {
                    roles: vec!["main".into()],
                    ..RunFilters::default()
                },
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-serialised",
            sft_step(SftStepOptions {
                serialise_calls: true,
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-unverified",
            sft_step(SftStepOptions {
                control: Control::Unverified,
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-shuffled",
            sft_step(SftStepOptions {
                // seed: a golden holds the records this seed draws
                control: Control::ShuffledInstructions { seed: 7 },
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-curated",
            sft_step(SftStepOptions {
                pass_curation: PassCuration {
                    final_answer: true,
                    distinct_calls: true,
                    per_task: Some(1),
                    ignore_call_arguments: Vec::new(),
                },
                ..SftStepOptions::default()
            }),
        ),
        (
            "sft-step-shaped-output",
            BuildRequest {
                output: OutputOptions {
                    limit: Some(2),
                    system_prompt: Some("You are the student.".into()),
                    // seed: a golden holds the records this seed draws
                    split_seed: Some(11),
                    ..OutputOptions::default()
                },
                ..sft_step(SftStepOptions {
                    graded: GradedOptions::at_least(Strength::Executable),
                    ..SftStepOptions::default()
                })
            },
        ),
        ("critic", r(ViewName::Critic)),
        ("preference", r(ViewName::Preference)),
        (
            "preference-one-pair",
            request(
                sets,
                ViewOptions::Preference(PreferenceOptions {
                    pairs_per_group: Some(1),
                    // seed: a golden holds the records this seed draws
                    pair_seed: Some(3),
                    history: HistoryCuration::Keep,
                    ..PreferenceOptions::default()
                }),
            ),
        ),
        ("feedback", r(ViewName::Feedback)),
        (
            "feedback-history-keep",
            request(
                sets,
                ViewOptions::Feedback(FeedbackOptions {
                    history: HistoryCuration::Keep,
                    serialise_calls: true,
                    ..FeedbackOptions::default()
                }),
            ),
        ),
        ("verifier", r(ViewName::Verifier)),
        ("decision", r(ViewName::Decision)),
        ("retrieval", exported(ViewName::Retrieval)),
        ("outcome", exported(ViewName::Outcome)),
        ("denoise", r(ViewName::Denoise)),
        ("cpt", r(ViewName::Cpt)),
        ("voice", r(ViewName::Voice)),
        (
            "voice-writer",
            request(
                sets,
                ViewOptions::Voice(VoiceOptions {
                    writer: Some("The Writer".into()),
                    token_budget: Some(40),
                    max_family_share: Some(1.0),
                    describe: None,
                }),
            ),
        ),
        (
            "cpt-limited",
            BuildRequest {
                output: OutputOptions {
                    limit: Some(2),
                    ..OutputOptions::default()
                },
                ..r(ViewName::Cpt)
            },
        ),
        ("rehearsal", r(ViewName::Rehearsal)),
        ("policy-gradient", r(ViewName::PolicyGradient)),
        (
            "policy-gradient-shaped-packed",
            request(
                sets,
                ViewOptions::PolicyGradient(PolicyGradientOptions {
                    pack: true,
                    attempts: rewarded(RewardOptions {
                        reward_metrics: vec![("build_success".into(), 1.0)],
                        fail_ceiling: Some(0.25),
                        advantage: AdvantageKind::MeanCentred,
                        ..RewardOptions::default()
                    }),
                    ..PolicyGradientOptions::default()
                }),
            ),
        ),
        (
            "policy-gradient-cliff",
            request(
                sets,
                ViewOptions::PolicyGradient(PolicyGradientOptions {
                    cliff_distill: true,
                    attempts: rewarded(RewardOptions {
                        sampled_only: true,
                        ..RewardOptions::default()
                    }),
                    ..PolicyGradientOptions::default()
                }),
            ),
        ),
        ("self-distill", r(ViewName::SelfDistill)),
        ("transition", r(ViewName::Transition)),
        (
            "transition-weighted",
            request(
                sets,
                ViewOptions::Transition(TransitionOptions {
                    loss_weight: LossWeight::new(0.5),
                    per_transition_cap: Some(1),
                    filters: RunFilters {
                        only_actions: vec!["shell".into()],
                        ..RunFilters::default()
                    },
                    ..TransitionOptions::default()
                }),
            ),
        ),
        (
            "transition-shuffled",
            request(
                sets,
                ViewOptions::Transition(TransitionOptions {
                    // seed: a golden holds the records this seed draws
                    shuffle_seed: Some(5),
                    ..TransitionOptions::default()
                }),
            ),
        ),
    ]
}

/// The attempts of the views that weigh them, rewarded by `rewards`.
fn rewarded(rewards: RewardOptions) -> AttemptOptions {
    AttemptOptions {
        rewards,
        ..AttemptOptions::default()
    }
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

/// A view cannot be asked for an option it would not read: each view's
/// options are a type of their own ([`ViewOptions`]). What is left to refuse
/// is a combination of options a view does read and cannot honour together,
/// and each is refused naming what conflicts.
#[test]
fn a_view_refuses_the_combinations_of_its_options_it_cannot_honour() {
    let (_scratch, ctx, sets) = fixture("dataset-views-options");
    let refusal = |request: BuildRequest| build(&ctx, &request).unwrap_err().to_string();
    let voice = |options: VoiceOptions, output: OutputOptions| BuildRequest {
        output,
        ..request(&sets, ViewOptions::Voice(options))
    };
    let writer = VoiceOptions {
        writer: Some("W".into()),
        ..VoiceOptions::default()
    };
    let prompted = OutputOptions {
        system_prompt: Some("S".into()),
        ..OutputOptions::default()
    };
    assert!(refusal(voice(writer, prompted)).contains("system prompt"));
    let unbounded_share = VoiceOptions {
        max_family_share: Some(0.0),
        ..VoiceOptions::default()
    };
    assert!(refusal(voice(unbounded_share, OutputOptions::default())).contains("family share"));
    let rewarded = |rewards| request(&sets, ViewOptions::SelfDistill(rewarded(rewards)));
    for (rewards, named) in [
        (
            RewardOptions {
                fail_ceiling: Some(0.5),
                ..RewardOptions::default()
            },
            "--fail-ceiling",
        ),
        (
            RewardOptions {
                reward: RewardPreset::ShapedPartial,
                reward_metrics: vec![("build_success".into(), 1.0)],
                ..RewardOptions::default()
            },
            "--reward-metric",
        ),
        (
            RewardOptions {
                overlong_buffer: Some(8),
                ..RewardOptions::default()
            },
            "--overlong-max-tokens",
        ),
    ] {
        let refused = refusal(rewarded(rewards));
        assert!(refused.contains(named), "{named}: {refused}");
    }
}
