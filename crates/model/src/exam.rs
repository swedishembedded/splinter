// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements frozen, resumable evaluations of language
// models against source material for its clients. If your team needs
// expertise in measuring what a fine-tune changed, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Running a frozen exam against one model and grading every answer by code.
//!
//! Results are appended one line per question and the run resumes where it
//! stopped, so an interrupted run costs nothing already measured.

use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use splinter_core::concurrency::fan_out;
use splinter_eval::verifiers::answer::final_answer;

use crate::answer::{Answerer, Decoding, Reply};
use crate::endpoint::BrainEndpoints;
use crate::local::LocalWeights;

/// Context a model is asked with: room for a prompt, and for a reasoning
/// model to think before it answers.
const CONTEXT_TOKENS: u32 = 8192;

/// One question of an exam: what is asked, what it is compared with, and which
/// kind and side of the split it belongs to.
pub trait Question {
    /// A stable identifier: the same question has the same one in every run.
    fn id(&self) -> &str;
    /// What the question asks, as a short name: `year`, `attribution`.
    fn kind(&self) -> &str;
    /// `exam` (never trained on) or `seen` (trained on).
    fn split(&self) -> &str;
    /// What an answer is compared with.
    fn reference(&self) -> &str;
    /// What the model is asked.
    fn prompt(&self) -> &str;
}

/// One of several samples of a question: the same question, asked again under
/// an id that names which sample it is, so a model that is not deterministic is
/// measured by the share of its samples right, not by one draw.
pub struct Sample<'a, Q> {
    inner: &'a Q,
    id: String,
}

impl<Q> Sample<'_, Q> {
    /// The question being sampled.
    pub fn question(&self) -> &Q {
        self.inner
    }
}

impl<Q: Question> Question for Sample<'_, Q> {
    fn id(&self) -> &str {
        &self.id
    }
    fn kind(&self) -> &str {
        self.inner.kind()
    }
    fn split(&self) -> &str {
        self.inner.split()
    }
    fn reference(&self) -> &str {
        self.inner.reference()
    }
    fn prompt(&self) -> &str {
        self.inner.prompt()
    }
}

/// The separator between a question's id and which sample of it an answer is.
pub const SAMPLE_SEPARATOR: char = '@';

/// Every question `times` over, each under the id `question@n`
/// ([`SAMPLE_SEPARATOR`]); a run that stops resumes at the
/// sample it reached.
#[must_use]
pub fn samples<Q: Question>(questions: &[Q], times: usize) -> Vec<Sample<'_, Q>> {
    questions
        .iter()
        .flat_map(|q| {
            (0..times.max(1)).map(move |n| Sample {
                inner: q,
                id: format!("{}{SAMPLE_SEPARATOR}{n}", q.id()),
            })
        })
        .collect()
}

/// How an answer was graded: whether it is right, and the separate named
/// checks that verdict is made of, each true when the answer passes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    /// Whether the answer is right.
    pub correct: bool,
    /// Each named check and whether the answer passed it.
    pub checks: Vec<(String, bool)>,
}

impl From<bool> for Verdict {
    /// A grade with no checks beyond the verdict.
    fn from(correct: bool) -> Self {
        Self {
            correct,
            checks: Vec::new(),
        }
    }
}

/// One graded answer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Graded {
    /// The question it answers.
    pub id: String,
    /// What the question asked.
    pub kind: String,
    /// `exam` or `seen`.
    pub split: String,
    /// The reference the answer was compared with.
    pub reference: String,
    /// The answer in full, so a result can be graded again by a stricter
    /// check without asking the model again; `None` when it gave none.
    pub answer: Option<String>,
    /// Whether the answer is right.
    pub correct: bool,
    /// Tokens generated.
    pub tokens: u32,
    /// Whether the budget ran out.
    pub truncated: bool,
    /// Seconds the answer took.
    pub seconds: f64,
    /// What the question's own named checks said of the answer, so a result
    /// can be read by more than pass or fail. Empty for a question that names
    /// none.
    #[serde(default)]
    pub checks: BTreeMap<String, bool>,
}

/// The graded answers already in `path`; none when there is no file yet.
///
/// # Errors
/// The file cannot be read or a line is not a graded answer.
pub fn read_results(path: &Path) -> anyhow::Result<Vec<Graded>> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(Vec::new());
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| anyhow::anyhow!("{}: {e}", path.display())))
        .collect()
}

/// The questions not yet answered in `out`, at most `limit` of them.
///
/// # Errors
/// `out` exists and cannot be read.
pub fn pending<'a, Q: Question>(
    questions: &'a [Q],
    out: &Path,
    limit: Option<usize>,
) -> anyhow::Result<Vec<&'a Q>> {
    let done: HashSet<String> = read_results(out)?.into_iter().map(|g| g.id).collect();
    let todo: Vec<&Q> = questions
        .iter()
        .filter(|q| !done.contains(q.id()))
        .collect();
    let take = limit.map_or(todo.len(), |n| n.min(todo.len()));
    Ok(todo.into_iter().take(take).collect())
}

/// Ask every pending question and append its graded answer to `out`, one line
/// at a time, flushed, so a stop loses at most the questions in flight.
///
/// This asks one question at a time, for a caller whose `ask` is not
/// concurrent; [`run_batched`] keeps a server's decode slots full.
///
/// # Errors
/// `out` cannot be written or `ask` fails.
pub fn run_with<Q: Question>(
    questions: &[Q],
    out: &Path,
    limit: Option<usize>,
    ask: &mut dyn FnMut(&Q) -> anyhow::Result<Reply>,
    grade: &dyn Fn(&Q, &str) -> Verdict,
) -> anyhow::Result<usize> {
    futures::executor::block_on(run_batched(
        questions,
        out,
        limit,
        1,
        |q| std::future::ready(ask(q)),
        grade,
    ))
}

/// [`run_with`] asking `slots` questions at once, as many as a batching
/// server decodes together, so its decode slots stay full.
///
/// Each answer is graded and appended as it arrives, so the order of the
/// lines in `out` is the order answers came in; the run resumes by question
/// id, and an answer is never written twice. After the first failure no
/// question is begun; those already in flight finish and are kept.
///
/// # Errors
/// `out` cannot be written or `ask` fails; the first failure in question
/// order is returned.
pub async fn run_batched<'q, Q, F, Fut>(
    questions: &'q [Q],
    out: &Path,
    limit: Option<usize>,
    slots: usize,
    mut ask: F,
    grade: &dyn Fn(&Q, &str) -> Verdict,
) -> anyhow::Result<usize>
where
    Q: Question,
    F: FnMut(&'q Q) -> Fut,
    Fut: Future<Output = anyhow::Result<Reply>>,
{
    let todo = pending(questions, out, limit)?;
    let file = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out)?,
    );
    let (failed, finished) = (AtomicBool::new(false), AtomicUsize::new(0));
    let total = todo.len();
    let outcomes = fan_out(todo, slots, |question| {
        let asked = ask(question);
        let (file, failed, finished) = (&file, &failed, &finished);
        async move {
            if failed.load(Ordering::SeqCst) {
                return Ok(());
            }
            let recorded = async {
                let reply = asked.await?;
                let graded = graded(question, &reply, grade);
                let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
                writeln!(file, "{}", serde_json::to_string(&graded)?)?;
                file.flush()?;
                let n = finished.fetch_add(1, Ordering::SeqCst) + 1;
                eprintln!(
                    "[{n}/{total}] {} {} correct={} thinking={} chars, visible={} chars",
                    graded.kind,
                    graded.split,
                    graded.correct,
                    reply.thinking.chars().count(),
                    reply.text.chars().count()
                );
                anyhow::Ok(())
            }
            .await;
            if recorded.is_err() {
                failed.store(true, Ordering::SeqCst);
            }
            recorded
        }
    })
    .await;
    outcomes.into_iter().collect::<anyhow::Result<()>>()?;
    Ok(total)
}

/// `reply` to `question`, graded by `grade` when it holds a final answer.
fn graded<Q: Question>(question: &Q, reply: &Reply, grade: &dyn Fn(&Q, &str) -> Verdict) -> Graded {
    let answer = final_answer(&reply.thinking, &reply.text, reply.truncated);
    let verdict = answer.as_deref().map(|a| grade(question, a));
    Graded {
        id: question.id().to_string(),
        kind: question.kind().to_string(),
        split: question.split().to_string(),
        reference: question.reference().to_string(),
        checks: verdict
            .as_ref()
            .map(|v| v.checks.iter().cloned().collect())
            .unwrap_or_default(),
        correct: verdict.is_some_and(|v| v.correct),
        answer,
        tokens: reply.tokens,
        truncated: reply.truncated,
        seconds: reply.seconds,
    }
}

/// How a model is asked: which weights, under which system message, and how
/// long it may answer.
pub struct Model<'a> {
    /// The base checkpoint.
    pub base: &'a Path,
    /// The adapter, for a trained arm.
    pub adapter: Option<&'a Path>,
    /// The system message every question is asked under.
    pub system: &'a str,
    /// Tokens a reply may run.
    pub max_tokens: u32,
    /// The name the model's records carry.
    pub label: &'a str,
    /// How it decodes: greedily with its reasoning off unless told otherwise.
    pub decoding: Decoding,
}

/// The exam against a model a brain server serves: every pending question is
/// a request, as many in flight as the endpoints are asked at once
/// ([`BrainEndpoints::attempt_concurrency`]), so the server's continuous
/// batching decodes them together. The model is requested only when something
/// is pending, so a finished exam costs nothing to resume.
///
/// # Errors
/// No endpoint serves the model, a generation fails or `out` cannot be written.
pub fn run<Q: Question>(
    endpoints: &BrainEndpoints,
    questions: &[Q],
    out: &Path,
    limit: Option<usize>,
    model: &Model<'_>,
    grade: &dyn Fn(&Q, &str) -> Verdict,
) -> anyhow::Result<usize> {
    if pending(questions, out, limit)?.is_empty() {
        return Ok(0);
    }
    let weights = LocalWeights {
        base: model.base.to_path_buf(),
        adapter: model.adapter.map(Path::to_path_buf),
        context_tokens: Some(CONTEXT_TOKENS),
    };
    let answerer = Answerer::request(endpoints, &weights, model.decoding)?;
    let runtime = tokio::runtime::Runtime::new()?;
    runtime.block_on(run_batched(
        questions,
        out,
        limit,
        endpoints.attempt_concurrency(),
        |q| answerer.ask(model.system, q.prompt(), model.max_tokens),
        grade,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Q {
        id: String,
        reference: String,
    }

    impl Question for Q {
        fn id(&self) -> &str {
            &self.id
        }
        fn kind(&self) -> &str {
            "year"
        }
        fn split(&self) -> &str {
            "exam"
        }
        fn reference(&self) -> &str {
            &self.reference
        }
        fn prompt(&self) -> &str {
            "when?"
        }
    }

    fn questions(n: usize) -> Vec<Q> {
        (0..n)
            .map(|i| Q {
                id: format!("q{i}"),
                reference: "1770".into(),
            })
            .collect()
    }

    fn replying(text: &'static str) -> impl FnMut(&Q) -> anyhow::Result<Reply> {
        move |_| {
            Ok(Reply {
                text: text.into(),
                tokens: 5,
                seconds: 0.5,
                ..Reply::default()
            })
        }
    }

    fn dir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn every_question_is_graded_against_its_reference_and_recorded() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let n = run_with(&questions(3), &out, None, &mut replying("1770"), &|q, a| {
            a.contains(&q.reference).into()
        })
        .unwrap();
        assert_eq!(n, 3);
        let results = read_results(&out).unwrap();
        assert_eq!(results.len(), 3);
        assert!(results
            .iter()
            .all(|g| g.correct && g.kind == "year" && g.split == "exam" && g.tokens == 5));
    }

    #[test]
    fn a_question_that_names_checks_has_each_recorded_with_its_answer() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        run_with(
            &questions(1),
            &out,
            None,
            &mut replying("1770, I think, in Boston"),
            &|_, a| Verdict {
                correct: true,
                checks: vec![
                    ("names_the_year".into(), a.contains("1770")),
                    ("brief".into(), a.len() < 10),
                ],
            },
        )
        .unwrap();
        let graded = &read_results(&out).unwrap()[0];
        assert_eq!(graded.checks.get("names_the_year"), Some(&true));
        assert_eq!(graded.checks.get("brief"), Some(&false));
        let none = d.path().join("none.jsonl");
        run_with(
            &questions(1),
            &none,
            None,
            &mut |_: &Q| Ok(Reply::default()),
            &|_, _| false.into(),
        )
        .unwrap();
        assert!(
            read_results(&none).unwrap()[0].checks.is_empty(),
            "no answer, nothing to check"
        );
    }

    #[test]
    fn a_run_resumes_where_it_stopped_and_asks_nothing_twice() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let qs = questions(5);
        run_with(&qs, &out, Some(2), &mut replying("1770"), &|_, _| {
            true.into()
        })
        .unwrap();
        assert_eq!(read_results(&out).unwrap().len(), 2);
        let mut asked = Vec::new();
        let mut recording = |q: &Q| {
            asked.push(q.id.clone());
            Ok(Reply {
                text: "x".into(),
                ..Reply::default()
            })
        };
        let n = run_with(&qs, &out, None, &mut recording, &|_, _| true.into()).unwrap();
        assert_eq!(n, 3);
        assert_eq!(asked, ["q2", "q3", "q4"]);
        assert_eq!(read_results(&out).unwrap().len(), 5);
    }

    #[test]
    fn a_question_the_model_did_not_answer_is_recorded_as_unanswered_not_wrong_by_guess() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let mut silent = |_: &Q| {
            Ok(Reply {
                truncated: true,
                thinking: "still weighing 1770 or 1771".into(),
                ..Reply::default()
            })
        };
        run_with(&questions(1), &out, None, &mut silent, &|_, _| true.into()).unwrap();
        let g = &read_results(&out).unwrap()[0];
        assert!(g.answer.is_none() && !g.correct && g.truncated);
    }

    #[test]
    fn a_long_answer_is_recorded_in_full_so_it_can_be_graded_again() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let mut long = |_: &Q| {
            Ok(Reply {
                text: "x".repeat(2000),
                ..Reply::default()
            })
        };
        run_with(&questions(1), &out, None, &mut long, &|_, _| false.into()).unwrap();
        assert_eq!(
            read_results(&out).unwrap()[0]
                .answer
                .as_deref()
                .unwrap()
                .chars()
                .count(),
            2000
        );
    }

    #[test]
    fn a_failed_generation_stops_the_run_and_keeps_what_was_measured() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let mut calls = 0;
        let mut flaky = |_: &Q| {
            calls += 1;
            if calls == 3 {
                anyhow::bail!("device lost");
            }
            Ok(Reply {
                text: "1770".into(),
                ..Reply::default()
            })
        };
        assert!(run_with(&questions(5), &out, None, &mut flaky, &|_, _| true.into()).is_err());
        assert_eq!(read_results(&out).unwrap().len(), 2);
    }

    #[test]
    fn a_missing_results_file_is_an_empty_one() {
        assert!(read_results(Path::new("/nonexistent/results.jsonl"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_sampled_question_is_asked_once_per_sample_under_its_own_id_and_resumes() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let qs = questions(2);
        let all = samples(&qs, 3);
        assert_eq!(all.len(), 6);
        let ids: Vec<&str> = all.iter().map(|s| s.id()).collect();
        assert_eq!(ids, ["q0@0", "q0@1", "q0@2", "q1@0", "q1@1", "q1@2"]);
        assert_eq!(all[4].prompt(), "when?");
        assert_eq!(all[4].question().id, "q1");
        let mut ask = |_: &Sample<'_, Q>| {
            Ok(Reply {
                text: "1770".into(),
                ..Reply::default()
            })
        };
        run_with(&all, &out, Some(4), &mut ask, &|_, _| true.into()).unwrap();
        assert_eq!(
            run_with(&all, &out, None, &mut ask, &|_, _| true.into()).unwrap(),
            2
        );
        assert_eq!(samples(&qs, 0).len(), 2, "there is always one sample");
    }

    /// A model that takes a while to answer and counts the questions waiting
    /// on it at once. Earlier questions take longer, so answers come back in
    /// the reverse of the order they were asked.
    #[derive(Default)]
    struct Busy {
        waiting: AtomicUsize,
        most: AtomicUsize,
    }

    impl Busy {
        async fn ask(&self, q: &Q) -> anyhow::Result<Reply> {
            let now = self.waiting.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            let n: u64 = q.id[1..].parse()?;
            tokio::time::sleep(std::time::Duration::from_millis((10 - n) * 8)).await;
            self.waiting.fetch_sub(1, Ordering::SeqCst);
            if n == 5 {
                anyhow::bail!("device lost");
            }
            Ok(Reply {
                text: "1770".into(),
                ..Reply::default()
            })
        }
    }

    fn timed() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
    }

    #[test]
    fn a_batching_model_is_asked_as_many_questions_at_once_as_it_has_slots_and_each_is_kept_once() {
        let d = dir();
        for slots in [1, 4] {
            let out = d.path().join(format!("slots-{slots}.jsonl"));
            let busy = Busy::default();
            let qs = questions(4)
                .into_iter()
                .chain((6..10).map(|i| Q {
                    id: format!("q{i}"),
                    reference: "1770".into(),
                }))
                .collect::<Vec<_>>();
            let n = timed()
                .block_on(run_batched(
                    &qs,
                    &out,
                    None,
                    slots,
                    |q| busy.ask(q),
                    &|_, _| true.into(),
                ))
                .unwrap();
            assert_eq!(n, 8);
            assert_eq!(busy.most.load(Ordering::SeqCst), slots);
            let mut ids: Vec<_> = read_results(&out)
                .unwrap()
                .into_iter()
                .map(|g| g.id)
                .collect();
            ids.sort();
            let mut asked: Vec<_> = qs.iter().map(|q| q.id.clone()).collect();
            asked.sort();
            assert_eq!(ids, asked, "every answer written once");
        }
    }

    #[test]
    fn a_failure_among_batched_questions_keeps_what_finished_and_a_rerun_asks_only_the_rest() {
        let d = dir();
        let out = d.path().join("r.jsonl");
        let qs = questions(8);
        let busy = Busy::default();
        let failed = timed().block_on(run_batched(&qs, &out, None, 3, |q| busy.ask(q), &|_, _| {
            true.into()
        }));
        assert!(failed.is_err());
        let kept: HashSet<String> = read_results(&out)
            .unwrap()
            .into_iter()
            .map(|g| g.id)
            .collect();
        assert!(!kept.contains("q5") && !kept.is_empty());
        let mut again = Vec::new();
        let mut ask = |q: &Q| {
            again.push(q.id.clone());
            Ok(Reply {
                text: "1770".into(),
                ..Reply::default()
            })
        };
        run_with(&qs, &out, None, &mut ask, &|_, _| true.into()).unwrap();
        assert!(
            again.iter().all(|id| !kept.contains(id)),
            "{again:?} vs {kept:?}"
        );
        assert_eq!(read_results(&out).unwrap().len(), 8, "each question once");
    }
}
