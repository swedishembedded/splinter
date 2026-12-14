// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment comparisons that refuse to put
// incomparable numbers side by side, for its clients. If your team needs
// expertise in sound evaluation of learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Runs compared per evaluation: each side's measures as `query
//! evaluations` reads them, a pair paired per task where both runs measured
//! the same tasks under the same plan, seed, models and protocol, and every
//! difference that makes a pair incomparable listed instead of its numbers.

use splinter_factory::query::{self, compare::Aspect};

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, RECIPE};

fn passing() -> FakeBackend {
    FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Pass)
    }
}

#[test]
fn runs_are_paired_per_evaluation_only_where_nothing_makes_them_incomparable() {
    let repo = Repo::new();
    decisive(&repo);
    for (file, text) in [
        (
            "task.toml",
            "[task]\nname = \"org/eval/002-held\"\n[metadata]\nbench_family = \"course\"\n",
        ),
        ("instruction.md", "Do eval/002-held.\n"),
        ("tests/test.sh", "exit 0\n"),
    ] {
        repo.write(&format!("tasks/vim/eval/002-held/{file}"), text);
    }
    // seed: a plan states its seed; a second plan differs from the first in it alone.
    repo.write(
        "eval/other-seed.yaml",
        "schema: splinter.evalplan/v1\ncollection: collections/vim.yaml\nsplit: eval\n\
         environment: environments/vim.yaml\nattempts: 8\nseed: 6\ndecision: { alpha: 0.05 }\n",
    );
    let trainer = FakeTrainer::default();
    let (first, second, other) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    run(&resolved(&repo, RECIPE), first.path(), &passing(), &trainer).unwrap();
    run(
        &resolved(&repo, RECIPE),
        second.path(),
        &passing(),
        &trainer,
    )
    .unwrap();
    let changed = RECIPE
        .replace("plan: eval/dev.yaml", "plan: eval/other-seed.yaml")
        .replace("baseline: student", "baseline: teacher");
    run(
        &resolved(&repo, &changed),
        other.path(),
        &passing(),
        &trainer,
    )
    .unwrap();

    let runs = [
        first.path().to_path_buf(),
        second.path().to_path_buf(),
        other.path().to_path_buf(),
    ];
    // seed: the intervals' seed; every pair of a compatible run is won alike, so any seed gives the point.
    let compared = query::compare::runs(&runs, 7).unwrap();
    assert_eq!(compared.seed, 7);
    assert_eq!(compared.runs, runs);
    let stages: Vec<&str> = compared
        .evaluations
        .iter()
        .map(|e| e.stage.as_str())
        .collect();
    assert_eq!(stages, ["eval-lora-r8", "eval-lora-r16"]);

    for evaluation in &compared.evaluations {
        // Each side is the evaluation as `query evaluations` reads it.
        for (side, run) in evaluation.sides.iter().zip(&runs) {
            let read = query::evaluations(run, 7).unwrap();
            let expected = read.iter().find(|e| e.stage == evaluation.stage);
            assert_eq!(side.evaluation.as_ref(), expected, "{}", evaluation.stage);
            assert_eq!(&side.run, run);
        }
        assert_eq!(evaluation.pairs.len(), 3, "every pair of three runs");

        // The same recipe twice: comparable, paired per task.
        let same = &evaluation.pairs[0];
        assert_eq!((same.left, same.right), (0, 1));
        assert!(same.comparable, "{same:#?}");
        assert!(same.differences.is_empty());
        let paired = same.paired.as_ref().expect("a comparable pair is paired");
        assert_eq!(paired.tasks, 2, "the held-out tasks both measured");
        let interval = paired.interval.expect("an interval over two tasks");
        assert!(interval.low.abs() < 1e-12 && interval.high.abs() < 1e-12);
        assert_eq!(paired.left.unwrap().value, 1.0);

        // Another plan seed and another baseline: never side by side.
        for pair in &evaluation.pairs[1..] {
            assert!(!pair.comparable, "{pair:#?}");
            assert!(pair.paired.is_none(), "an incomparable pair has no numbers");
            let aspects: Vec<Aspect> = pair.differences.iter().map(|d| d.aspect).collect();
            for wanted in [Aspect::EvaluationPlan, Aspect::Seed, Aspect::Baseline] {
                assert!(aspects.contains(&wanted), "{wanted:?} in {aspects:?}");
            }
            assert!(
                !aspects.contains(&Aspect::TaskSet),
                "both plans draw the same tasks: {aspects:?}"
            );
            let seed = pair
                .differences
                .iter()
                .find(|d| d.aspect == Aspect::Seed)
                .unwrap();
            assert_eq!(
                (seed.left.clone(), seed.right.clone()),
                (5.into(), 6.into())
            );
        }
    }

    // An evaluation one run lacks is reported, not paired.
    let partial = RECIPE
        .replace(
            "  - id: eval-lora-r16\n    uses: evaluation\n    inputs: { candidate: $stages.lora-r16.model }\n    \
             with: { plan: eval/dev.yaml, agent: sven, baseline: student, comparisons: 2 }\n",
            "",
        )
        .replace(", $stages.eval-lora-r16.evaluation", "");
    let lacking = tempfile::tempdir().unwrap();
    run(
        &resolved(&repo, &partial),
        lacking.path(),
        &passing(),
        &trainer,
    )
    .unwrap();
    let compared = query::compare::runs(
        &[first.path().to_path_buf(), lacking.path().to_path_buf()],
        7,
    )
    .unwrap();
    let r16 = compared
        .evaluations
        .iter()
        .find(|e| e.stage == "eval-lora-r16")
        .unwrap();
    assert!(r16.sides[1].evaluation.is_none());
    assert!(!r16.pairs[0].comparable);
    assert_eq!(r16.pairs[0].differences[0].aspect, Aspect::Evaluation);

    assert!(
        query::compare::runs(&[first.path().to_path_buf()], 7).is_err(),
        "a comparison needs two runs"
    );
}
