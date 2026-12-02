// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Admission: a generator model's proposals checked by code, in the order
//! the module documentation of [`super`] lists, cheapest first.

use std::collections::BTreeSet;

use splinter_core::annotation::Outcome;
use splinter_core::digest::Digest;
use splinter_core::experience::{Environment, Privileged, PrivilegedKind, Span, Task};
use splinter_core::kinds::{
    EXECUTABLE_CHECK, GENERATED_TEST, OUTPUT_CHECK, RELABELLED_FROM_EXECUTION,
};
use splinter_core::selfcontained::check_self_contained;
use splinter_eval::verifiers::executable::{
    program_text, ExecutableCheck, ExecutableVerifier, Expectation, ExpectedStdout,
};
use splinter_eval::verifiers::mutation::{validate_oracle, MutationPolicy};
use splinter_eval::verifiers::normalise::Normalisation;
use splinter_sandbox::{ResolvedEnvironment, RuntimeEnvironment};
use splinter_store::sources::SourceStore;

use crate::gates::unmarked;

use super::dedup::{contradicts, Asked, Repeat, Seen};
use super::generate_error::GenerateError;
use super::generator::SourceText;
use super::grounding::{computation, content_words, support, Computation};
use super::kind::{AnswerForm, Material, SolverEnvironment, TaskKind, VerifierKind};
use super::reply::{Candidate, Reply};
use super::shown::{computed, shown};
use super::verifiers::plain_verifier;
use super::{GeneratedTask, GenerationPolicy, GenerationReport, Rejection};

/// One request's outcome, waiting for admission.
pub(crate) struct Proposal {
    /// The kind asked for.
    pub(crate) kind: TaskKind,
    /// The offered runtime the kind's code runs in, when it runs any.
    pub(crate) runtime: Option<RuntimeEnvironment>,
    /// The digest of the prompt sent.
    pub(crate) prompt: Digest,
    /// The most tasks the request asked for.
    pub(crate) asked: usize,
    /// The tasks the model proposed, or why it proposed none.
    pub(crate) reply: Result<Reply, Refusal>,
}

/// What admission needs besides the proposals.
pub(crate) struct Admission {
    pub(crate) store: SourceStore,
    pub(crate) policy: GenerationPolicy,
    pub(crate) mutation: MutationPolicy,
    pub(crate) generator: String,
}

/// A rejection: why, and what exactly failed.
pub(crate) type Refusal = (Rejection, String);

/// A question as admission compares it with the others of its batch.
struct Question {
    instruction: String,
    subject: Option<String>,
    reference: String,
}

impl Question {
    fn asked(&self) -> Asked<'_> {
        Asked {
            instruction: &self.instruction,
            subject: self.subject.as_deref(),
            reference: &self.reference,
        }
    }
}

/// A candidate admitted: its task, and the question it asks.
struct Accepted {
    task: Task,
    question: Question,
}

/// A question admitted earlier in the batch, which a later one may
/// contradict.
struct Admitted {
    /// Its kind, and its position in that kind's reply.
    kind: String,
    index: usize,
    /// Its task's address.
    task: Digest,
    question: Question,
}

/// Why a candidate is not admitted.
enum Refused {
    /// One check failed.
    Because(Refusal),
    /// It contradicts the questions at these positions of the admitted
    /// ones, which are taken back with it.
    Contradicts(Question, Vec<usize>),
}

/// The subject `candidate` names, when its kind must name one; see the
/// module documentation of [`super`].
fn subject(context: &Context<'_>, candidate: &Candidate) -> Result<Option<String>, Refusal> {
    if !context.kind.names_subject() {
        return Ok(None);
    }
    let refuse = |detail: String| Err((Rejection::NoSubject, detail));
    let Some(subject) = candidate
        .subject
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return refuse("no subject is named: say what the question is about".into());
    };
    if content_words(subject).is_empty() {
        return refuse(format!("{subject:?} names nothing in particular"));
    }
    let wanted = unmarked(subject);
    if !unmarked(&candidate.instruction).contains(&wanted) {
        return refuse(format!(
            "the instruction does not name its subject {subject:?}"
        ));
    }
    let source = context.source;
    let named_by_source = source
        .identity
        .names()
        .any(|name| unmarked(name).contains(&wanted));
    let named_by_section = candidate
        .evidence
        .iter()
        .filter_map(|citation| source.section_text(citation.section))
        .any(|text| unmarked(text).contains(&wanted));
    if !named_by_source && !named_by_section {
        return refuse(format!(
            "{subject:?} is named neither by the source ({}) nor by a cited section",
            source.identity.names().collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(Some(subject.to_string()))
}

/// Everything a candidate's checks are judged in.
struct Context<'a> {
    source: &'a SourceText,
    kind: &'a TaskKind,
    runtime: Option<&'a RuntimeEnvironment>,
    /// The runtime's record, when the kind has one.
    runtime_record: Option<Environment>,
}

impl Admission {
    /// Every proposal's candidates admitted or rejected, in order; the
    /// duplicate rules span the whole batch. Blocks while checks run.
    pub(crate) fn admit(
        &self,
        source: &SourceText,
        proposals: Vec<Proposal>,
    ) -> Result<GenerationReport, GenerateError> {
        let mut report = GenerationReport::default();
        let mut seen = Seen::new(self.policy.shingle_words, self.policy.max_overlap);
        let mut asked: Vec<Admitted> = Vec::new();
        for proposal in proposals {
            let name = proposal.kind.name.as_str();
            let parsed = match proposal.reply {
                Ok(parsed) => parsed,
                Err((rejection, why)) => {
                    report.reject(name, 0, rejection, why);
                    continue;
                }
            };
            let runtime_record = proposal
                .runtime
                .as_ref()
                .map(|env| ResolvedEnvironment::Runtime(env.clone()).record())
                .transpose()
                .map_err(splinter_eval::verifiers::VerifyError::from)?;
            let context = Context {
                source,
                kind: &proposal.kind,
                runtime: proposal.runtime.as_ref(),
                runtime_record,
            };
            for (index, candidate) in parsed.tasks.into_iter().enumerate() {
                if index >= proposal.asked {
                    let detail = format!("{} tasks were asked for", proposal.asked);
                    report.reject(name, index, Rejection::OverCount, detail);
                    continue;
                }
                let proposed = candidate.instruction.clone();
                match self.candidate(&context, candidate, &seen, &asked)? {
                    Ok(Accepted { task, question }) => {
                        seen.admit(&task.instruction);
                        let generated = GeneratedTask {
                            subject: question.subject.clone(),
                            task,
                            generator: self.generator.clone(),
                            prompt: proposal.prompt.clone(),
                        };
                        if proposal.kind.exact_answer() {
                            asked.push(Admitted {
                                kind: name.to_string(),
                                index,
                                task: generated.task.task.id.clone(),
                                question,
                            });
                        }
                        report.admit(name, generated);
                    }
                    Err(Refused::Contradicts(question, contradicted)) => {
                        for earlier in contradicted.iter().map(|&at| &asked[at]) {
                            report.withdraw(
                                &earlier.kind,
                                earlier.index,
                                &earlier.task,
                                Rejection::Contradiction,
                                format!(
                                    "{:?} answers {:?} where a later task answers {:?}",
                                    earlier.question.instruction,
                                    earlier.question.reference,
                                    question.reference
                                ),
                            );
                        }
                        let detail = format!(
                            "{:?} answers {:?}, contradicting an admitted task of subject {:?}",
                            question.instruction,
                            question.reference,
                            question.subject.as_deref().unwrap_or_default()
                        );
                        report.reject(name, index, Rejection::Contradiction, detail);
                    }
                    Err(Refused::Because((reason, detail))) => {
                        report.reject(
                            name,
                            index,
                            reason,
                            format!("{detail} (proposed: {proposed:?})"),
                        );
                    }
                }
            }
        }
        Ok(report)
    }

    /// One candidate admitted as a task, or refused; an error only when a
    /// check could not be run at all. `asked` are the questions admitted so
    /// far that a later one may contradict.
    fn candidate(
        &self,
        context: &Context<'_>,
        candidate: Candidate,
        seen: &Seen,
        asked: &[Admitted],
    ) -> Result<Result<Accepted, Refused>, GenerateError> {
        let kind = context.kind;
        let refuse = |refusal: Refusal| Ok(Err(Refused::Because(refusal)));
        let candidate = match shown(kind, candidate) {
            Ok(candidate) => candidate,
            Err(refusal) => return refuse(refusal),
        };
        let candidate = match computed(kind, context.runtime, candidate)? {
            Ok(candidate) => candidate,
            Err(refusal) => return refuse(refusal),
        };
        let evidence = match evidence(context, &candidate) {
            Ok(evidence) => evidence,
            Err(refusal) => return refuse(refusal),
        };
        let mut texts = Vec::with_capacity(evidence.len());
        for span in &evidence {
            match self.store.read_span(span).map(String::from_utf8) {
                Ok(Ok(text)) => texts.push(text),
                Ok(Err(_)) => {
                    return refuse((Rejection::Unresolved, "a span is not UTF-8 text".into()))
                }
                Err(e) => return refuse((Rejection::Unresolved, e.to_string())),
            }
        }
        if kind.reference_verbatim && !is_passage_of(&candidate.reference, &texts) {
            return refuse((
                Rejection::NotQuoted,
                "the reference is not a passage of its evidence word for word".into(),
            ));
        }
        let mut privileged = match privileged(context, &candidate, &evidence) {
            Ok(privileged) => privileged,
            Err(refusal) => return refuse(refusal),
        };

        // The student sees the instruction alone: for a closed-book kind the
        // evidence is material it does not see, beside the dropped items.
        let hidden: Vec<Privileged> = if kind.shows_material {
            Vec::new()
        } else {
            evidence
                .iter()
                .zip(&texts)
                .map(|(span, text)| Privileged {
                    kind: PrivilegedKind::Passage,
                    content: text.clone(),
                    span: Some(span.clone()),
                })
                .collect()
        };
        let dropped: Vec<&Privileged> = hidden.iter().chain(&privileged).collect();
        if let Err(why) = check_self_contained(&candidate.instruction, &dropped) {
            return refuse((Rejection::NotSelfContained, why.to_string()));
        }

        // Added after the check above: the record repeats the model's wrong
        // claim, which the instruction need not avoid.
        if let Some(claimed) = &candidate.claimed {
            privileged.push(Privileged {
                kind: PrivilegedKind::Other(RELABELLED_FROM_EXECUTION.to_string()),
                content: serde_json::json!({
                    "claimed": claimed,
                    "executed": candidate.reference,
                })
                .to_string(),
                span: None,
            });
        }

        if kind.dialogue && !speaks_to_the_writer(&candidate.instruction) {
            return refuse((
                Rejection::WrongForm,
                "the opening of a conversation speaks as a person to the writer, in the first or \
                 second person, and this one asks about the writer"
                    .into(),
            ));
        }

        let subject = match subject(context, &candidate) {
            Ok(subject) => subject,
            Err(refusal) => return refuse(refusal),
        };
        let question = Question {
            instruction: candidate.instruction.clone(),
            subject,
            reference: candidate.reference.clone(),
        };
        let grounded_text = || {
            let found = support(&candidate.reference, &texts.join("\n"));
            if found.holds(self.policy.min_support) {
                Ok(())
            } else {
                Err((
                    Rejection::Ungrounded,
                    format!(
                        "content words supported: {:?} (at least {} needed); numbers \
                         traceable: {}",
                        found.share, self.policy.min_support, found.numbers_traceable
                    ),
                ))
            }
        };

        if let Some(repeat) = seen.repeats(&candidate.instruction) {
            // A repeat whose grounded answer disagrees is a contradiction,
            // not a harmless duplicate: the earlier task is wrong too.
            let contradicted: Vec<usize> = if kind.exact_answer() {
                asked
                    .iter()
                    .enumerate()
                    .filter(|(_, earlier)| {
                        contradicts(
                            &earlier.question.asked(),
                            &question.asked(),
                            self.policy.shingle_words,
                            self.policy.max_overlap,
                        )
                    })
                    .map(|(at, _)| at)
                    .collect()
            } else {
                Vec::new()
            };
            if !contradicted.is_empty() && grounded_text().is_ok() {
                return Ok(Err(Refused::Contradicts(question, contradicted)));
            }
            let reason = match repeat {
                Repeat::Exact => Rejection::Duplicate,
                Repeat::Near => Rejection::NearDuplicate,
            };
            return refuse((reason, candidate.instruction));
        }

        let environment = match kind.environment {
            SolverEnvironment::ClosedBook => Environment::closed_book(),
            SolverEnvironment::Runtime => match &context.runtime_record {
                Some(record) => record.clone(),
                // `generate` resolves the runtime of every kind that has one.
                None => unreachable!("a runtime kind's proposal carries its runtime"),
            },
            // `generate` refuses a kind a model may not propose.
            SolverEnvironment::Workspace => {
                unreachable!("a workspace kind is never proposed by a model")
            }
        };
        let task = match Task::new(
            kind.name.as_str(),
            evidence,
            environment,
            candidate.instruction.as_str(),
            privileged,
        ) {
            Ok(task) => task,
            Err(e) => return refuse((Rejection::Invalid, e.to_string())),
        };
        if let Err(why) = gradable_reference(kind, &task) {
            return refuse((
                Rejection::Ungradable,
                format!("{why}: {:?}", candidate.reference),
            ));
        }

        let grounded = match kind.answer {
            AnswerForm::Text if kind.verifiers.contains(&VerifierKind::FinalNumber) => {
                derived_number(&candidate.reference, &texts.join("\n"))
            }
            AnswerForm::Text => grounded_text(),
            AnswerForm::Program => self.program_passes(context, &task, &candidate)?,
            AnswerForm::Output => run_checks(context, &task, OUTPUT_CHECK, "")?,
            AnswerForm::Patch => unreachable!("a patch is never proposed by a model"),
        };
        Ok(match grounded {
            Ok(()) => Ok(Accepted { task, question }),
            Err(refusal) => Err(Refused::Because(refusal)),
        })
    }

    /// Whether a program reference passes its checks, and every generated
    /// test is admitted against it by mutation validation.
    fn program_passes(
        &self,
        context: &Context<'_>,
        task: &Task,
        candidate: &Candidate,
    ) -> Result<Result<(), Refusal>, GenerateError> {
        if !candidate.checks.is_empty() {
            if let Err(refusal) = run_checks(context, task, EXECUTABLE_CHECK, &candidate.reference)?
            {
                return Ok(Err(refusal));
            }
        }
        let Some(runtime) = context.runtime else {
            unreachable!("a program kind's proposal carries its runtime");
        };
        let reference = program_text(&candidate.reference);
        for (position, test) in candidate.tests.iter().enumerate() {
            let Some(test) = test.to_check(check_environment(context)) else {
                unreachable!("expectation-free tests are refused before grounding");
            };
            let validation = validate_oracle(reference, &test, runtime, &self.mutation)?;
            if !validation.admitted {
                return Ok(Err((
                    Rejection::TestNotAdmitted,
                    format!(
                        "test {position}: passes the reference: {}, mutants killed {}, survived \
                         {}, errored {}",
                        validation.passes_reference,
                        validation.killed,
                        validation.survived,
                        validation.errored
                    ),
                )));
            }
        }
        Ok(Ok(()))
    }
}

/// A final-number reference is held to be worked out: the result of
/// combining numbers the evidence states, and not one of them, which a
/// student would only look up. Evidence that no number of is stated cannot
/// support one.
fn derived_number(reference: &str, evidence: &str) -> Result<(), Refusal> {
    match computation(reference, evidence) {
        Some(Computation::Derived) => Ok(()),
        Some(Computation::Stated) => Err((
            Rejection::NotDerived,
            format!("{reference} is a number the cited sections state outright"),
        )),
        _ => Err((
            Rejection::NotDerived,
            format!(
                "{reference} is no sum, difference, product or quotient of numbers the cited \
                 sections state"
            ),
        )),
    }
}

/// Whether every code verifier of `kind` that reads the task alone could
/// grade `task`'s reference; the reason one could not otherwise. The
/// verifier says so itself, so admission and grading never disagree.
fn gradable_reference(kind: &TaskKind, task: &Task) -> Result<(), String> {
    kind.verifiers
        .iter()
        .filter_map(|verifier| plain_verifier(*verifier))
        .try_for_each(|verifier| verifier.grades_reference(task))
}

/// Whether `instruction` is a person speaking to someone: it uses the first or
/// second person ("I keep meaning to ...", "how do you ..."). A question about
/// a named writer in the third person does not.
fn speaks_to_the_writer(instruction: &str) -> bool {
    const PERSON: [&str; 10] = [
        "i", "i'm", "i've", "i'd", "my", "me", "we", "our", "you", "your",
    ];
    instruction
        .to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .any(|word| PERSON.contains(&word))
}

/// The task's checks of privileged kind `kind` run against `answer` in the
/// kind's runtime, through the executable verifier.
fn run_checks(
    context: &Context<'_>,
    task: &Task,
    kind: &str,
    answer: &str,
) -> Result<Result<(), Refusal>, GenerateError> {
    let Some(runtime) = context.runtime else {
        unreachable!("a computed kind's proposal carries its runtime");
    };
    let verifier = ExecutableVerifier::new(vec![runtime.clone()]);
    let finding = verifier.check(task, kind, Some(answer))?;
    Ok(match finding.outcome {
        Outcome::Pass => Ok(()),
        _ => Err((Rejection::ChecksFailed, finding.evidence.to_string())),
    })
}

/// Where a kind's checks run: the task's own environment when the student
/// works in the runtime, the runtime otherwise.
fn check_environment(context: &Context<'_>) -> Option<Environment> {
    match context.kind.environment {
        SolverEnvironment::Runtime | SolverEnvironment::Workspace => None,
        SolverEnvironment::ClosedBook => context.runtime_record.clone(),
    }
}

/// The candidate's evidence as spans of the source part.
fn evidence(context: &Context<'_>, candidate: &Candidate) -> Result<Vec<Span>, Refusal> {
    let source = context.source;
    if candidate.evidence.is_empty() {
        return Err((Rejection::UnknownSection, "no evidence is cited".into()));
    }
    let mut spans = Vec::with_capacity(candidate.evidence.len());
    let mut sections = BTreeSet::new();
    for citation in &candidate.evidence {
        let position = citation.section;
        let (Some(section), Some(text)) =
            (source.sections.get(position), source.section_text(position))
        else {
            return Err((
                Rejection::UnknownSection,
                format!("section {position} of {}", source.sections.len()),
            ));
        };
        let (start, end) = match citation.quote.as_deref().filter(|q| !q.trim().is_empty()) {
            // A kind whose reference is the writer's own passage has the
            // passage as its evidence: the generator writes it once, and the
            // section it cites is narrowed to where the passage lies.
            None if context.kind.reference_verbatim => {
                match locate_passage(&candidate.reference, text) {
                    Some(found) => (
                        section.range.start + found.start,
                        section.range.start + found.end,
                    ),
                    None => {
                        return Err((
                            Rejection::NotQuoted,
                            format!(
                            "the reference is not a passage of section {position} word for word"
                        ),
                        ))
                    }
                }
            }
            None => (section.range.start, section.range.end),
            Some(quote) => match text.find(quote) {
                Some(at) => (
                    section.range.start + at,
                    section.range.start + at + quote.len(),
                ),
                None => {
                    return Err((
                        Rejection::QuoteNotFound,
                        format!("{quote:?} is not in section {position}"),
                    ))
                }
            },
        };
        let span = Span::in_part(
            source.part.clone(),
            source.content.clone(),
            start as u64,
            end as u64,
        )
        .map_err(|e| (Rejection::Invalid, e.to_string()))?;
        sections.insert(position);
        spans.push(span);
    }
    if sections.len() < context.kind.min_sections {
        return Err((
            Rejection::TooFewSections,
            format!(
                "{} distinct section(s) cited; the kind needs {}",
                sections.len(),
                context.kind.min_sections
            ),
        ));
    }
    Ok(spans)
}

/// The words of `text`, lower-cased, each with the byte range it occupies.
fn placed_words(text: &str) -> Vec<(String, std::ops::Range<usize>)> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (at, c) in text.char_indices() {
        if c.is_alphanumeric() {
            start.get_or_insert(at);
        } else if let Some(from) = start.take() {
            words.push((text[from..at].to_lowercase(), from..at));
        }
    }
    if let Some(from) = start {
        words.push((text[from..].to_lowercase(), from..text.len()));
    }
    words
}

/// Where `reference` lies in `text` as a run of whole words, ignoring case,
/// punctuation and line breaks: the bytes from its first word to its last,
/// with the punctuation that closes the last word. `None` when it is not a
/// passage of `text`.
fn locate_passage(reference: &str, text: &str) -> Option<std::ops::Range<usize>> {
    let wanted: Vec<String> = placed_words(reference)
        .into_iter()
        .map(|(word, _)| word)
        .collect();
    if wanted.is_empty() {
        return None;
    }
    let placed = placed_words(text);
    placed
        .windows(wanted.len())
        .find(|run| {
            run.iter()
                .zip(&wanted)
                .all(|((word, _), want)| word == want)
        })
        .map(|run| {
            let last = run[run.len() - 1].1.end;
            let closing: usize = text[last..]
                .chars()
                .take_while(|c| !c.is_whitespace() && !c.is_alphanumeric())
                .map(char::len_utf8)
                .sum();
            run[0].1.start..last + closing
        })
}

/// Whether `reference` is a run of whole words of one of `texts`, ignoring
/// case, punctuation and line breaks: it was copied, not reworded.
fn is_passage_of(reference: &str, texts: &[String]) -> bool {
    texts
        .iter()
        .any(|text| locate_passage(reference, text).is_some())
}

/// Whether `task`'s reference is what its program printed, after the model
/// that wrote it claimed something else.
#[must_use]
pub fn relabelled_from_execution(task: &Task) -> bool {
    task.privileged
        .iter()
        .any(|p| p.kind == PrivilegedKind::Other(RELABELLED_FROM_EXECUTION.to_string()))
}

/// The candidate's privileged items: its reference, hints, checks and
/// tests, and for an output answer the check that establishes it; refused
/// when material the kind requires is missing or shown wrongly.
fn privileged(
    context: &Context<'_>,
    candidate: &Candidate,
    evidence: &[Span],
) -> Result<Vec<Privileged>, Refusal> {
    let kind = context.kind;
    let missing = |what: &str| Err((Rejection::MissingMaterial, what.to_string()));
    if candidate.reference.trim().is_empty() {
        return missing("the reference is empty");
    }
    let material = candidate
        .material
        .as_deref()
        .filter(|m| !m.trim().is_empty());
    match (kind.shows_material, material) {
        (true, None) => {
            return Err((Rejection::MaterialNotShown, "no material is given".into()));
        }
        (false, Some(_)) => {
            return Err((
                Rejection::MaterialNotShown,
                "a closed-book kind shows no material".into(),
            ));
        }
        _ => {}
    }
    let (checks, tests) = (!candidate.checks.is_empty(), !candidate.tests.is_empty());
    for required in &kind.requires {
        let present = match required {
            Material::Hints => !candidate.hints.is_empty(),
            Material::Checks => checks,
            Material::Tests => tests,
            Material::ChecksOrTests => checks || tests,
        };
        if !present {
            return missing(&format!("the kind requires {required:?}"));
        }
    }
    if (checks || tests) && kind.answer != AnswerForm::Program {
        return Err((
            Rejection::Invalid,
            "checks and tests grade program answers only".into(),
        ));
    }

    let reference_span = match evidence {
        [only] => Some(only.clone()),
        _ => None,
    };
    let mut items = vec![Privileged {
        kind: PrivilegedKind::Reference,
        content: candidate.reference.clone(),
        span: reference_span,
    }];
    items.extend(candidate.hints.iter().map(|hint| Privileged {
        kind: PrivilegedKind::Hint,
        content: hint.clone(),
        span: None,
    }));
    let environment = check_environment(context);
    let as_item = |check: ExecutableCheck, kind: &str| -> Result<Privileged, Refusal> {
        Ok(Privileged {
            kind: PrivilegedKind::Other(kind.to_string()),
            content: serde_json::to_string(&check)
                .map_err(|e| (Rejection::Invalid, e.to_string()))?,
            span: None,
        })
    };
    for (list, item_kind) in [
        (&candidate.checks, EXECUTABLE_CHECK),
        (&candidate.tests, GENERATED_TEST),
    ] {
        for check in list {
            let Some(check) = check.to_check(environment.clone()) else {
                return missing("a check or test expects neither an exit code nor output");
            };
            items.push(as_item(check, item_kind)?);
        }
    }
    if kind.answer == AnswerForm::Output {
        let Some(code) = material else {
            unreachable!("an output kind shows its material, checked above");
        };
        let check = ExecutableCheck {
            code: code.to_string(),
            stdin: None,
            expect: Expectation {
                exit_code: Some(0),
                stdout: Some(ExpectedStdout {
                    text: candidate.reference.clone(),
                    normalisation: Normalisation::WHITESPACE,
                }),
            },
            environment,
        };
        items.push(as_item(check, OUTPUT_CHECK)?);
    }
    Ok(items)
}
