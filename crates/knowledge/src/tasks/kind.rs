// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements catalogues of verifiable task kinds that
// turn any source into training tasks, for its clients. If your team needs
// expertise in synthetic task design or curriculum generation, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Task kinds as data: what a generator model is asked to write, what a
//! task of the kind must carry, where it is solved and how it is graded.
//!
//! A [`TaskKind`] is a value, not a code path: the generator reads its
//! fields and never matches on its name. Adding a kind is adding a value -
//! built in Rust, or deserialized from JSON or TOML with the field names
//! below - to a [`Catalogue`], which validates it.
//!
//! | Field | Meaning |
//! |---|---|
//! | `name` | the task kind every task of it records |
//! | `brief` | the generation instruction; `{count}` and `{runtime}` are filled in |
//! | `answer` | `text` (grounded lexically in the evidence), `program` (code, checked by running it), `output` (what shown code prints, established by running it) or `patch` (a change to a source tree, checked by the project's own commands) |
//! | `shows_material` | open-book: the instruction carries the material it asks about, verbatim |
//! | `environment` | where the student works: `closed_book`, `runtime` or `workspace` |
//! | `runtime` | the runtime code of the kind runs in (`python3`) |
//! | `requires` | privileged material every task must carry beyond the reference: `hints`, `checks`, `tests`, `checks_or_tests` |
//! | `verifiers` | which verifiers grade an answer: `formal`, `stated`, `terms`, `final_number`, `line_count`, `executable`, `mutation_validated`, `workspace`, `consistency`, `judged`, `quotation`, `grounding`, `speech` |
//! | `min_sections` | distinct sections the evidence must span |
//!
//! Whether a task of the kind must name its subject follows from these
//! fields ([`TaskKind::names_subject`]), as does whether two different
//! references to one question contradict each other
//! ([`TaskKind::exact_answer`]).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What a task's answer is, and so how its reference is grounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnswerForm {
    /// Text: its content words must be found in the evidence.
    Text,
    /// A program: the reference must pass the task's executable checks and
    /// every generated test must be admitted by mutation validation.
    Program,
    /// The output of code the instruction shows: running that code in the
    /// kind's runtime must produce the reference.
    Output,
    /// A change to a source tree: the patch the solver leaves in it, graded
    /// by running the project's own commands in a fresh copy of the tree.
    Patch,
}

impl AnswerForm {
    /// Whether the answer is computed, so grounded by execution rather
    /// than by the evidence's words.
    #[must_use]
    pub fn is_computed(self) -> bool {
        self != Self::Text
    }

    /// Whether the answer is code that a runtime of the kind runs. A patch
    /// is computed too, but it is run by the project's commands in its own
    /// tree, which name no runtime.
    #[must_use]
    pub fn needs_runtime(self) -> bool {
        matches!(self, Self::Program | Self::Output)
    }
}

/// Where the student works on a task of the kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SolverEnvironment {
    /// No tools at all.
    #[default]
    ClosedBook,
    /// The kind's runtime, through the one tool that runs code.
    Runtime,
    /// A source tree to change, with commands that run in it. Tasks of such
    /// a kind are built by code from a repository, never proposed by a
    /// model.
    Workspace,
}

/// Privileged material a task must carry beyond its reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Material {
    /// At least one hint.
    Hints,
    /// At least one executable check.
    Checks,
    /// At least one generated test.
    Tests,
    /// At least one executable check or generated test.
    ChecksOrTests,
}

/// A verifier that grades answers to tasks of a kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerifierKind {
    /// Exact match with the reference under a normalisation.
    Formal,
    /// The answer states the reference: contains it, as whole words, in a
    /// bounded answer. For short facts a model answers in a sentence.
    Stated,
    /// The answer carries every number, name and quoted term of the
    /// reference and adds none the task does not give: the claim gate's own
    /// term rule ([`crate::claims::answer`]), for a reference that is a
    /// sentence a correct answer words differently.
    Terms,
    /// The task's executable checks run against the answer.
    Executable,
    /// The task's generated tests, admitted by mutation, run against it.
    MutationValidated,
    /// The task's workspace check: the project's own commands run in a
    /// fresh copy of the tree with the answer's patch applied.
    Workspace,
    /// Agreement among independent answers.
    Consistency,
    /// A judge model of another identity.
    Judged,
    /// Every passage the answer quotes is in the task's source text word for
    /// word, and the answer gives the reference advice.
    Quotation,
    /// Every number, name and quotation the answer states is in the task's
    /// source text, its instruction or what the other speaker said.
    Grounding,
    /// The reply speaks in the person's own voice, and not about the
    /// material the teacher was shown, which the student never sees.
    Speech,
    /// The last number the answer states is the reference: a worked sum is
    /// graded by where it ends.
    FinalNumber,
    /// The answer has exactly as many non-empty lines as the reference
    /// counts: a format is graded by whether it was followed.
    LineCount,
}

impl VerifierKind {
    /// Whether this verifier compares the answer with the task's reference
    /// in code alone, so a task that carries a reference is graded without
    /// a model, a sandbox or other answers: what an anchor suite's tasks
    /// are held to.
    #[must_use]
    pub fn compares_with_reference(self) -> bool {
        matches!(
            self,
            Self::Formal | Self::Stated | Self::Terms | Self::FinalNumber | Self::LineCount
        )
    }

    /// Whether a pass of this verifier establishes that an answer is right.
    /// Grounding and speech only refute: an answer that invents nothing and
    /// names no document may still be vague, wrong or beside the point.
    #[must_use]
    pub fn establishes(self) -> bool {
        !matches!(self, Self::Grounding | Self::Speech)
    }
}

/// Which sections of a source a kind is asked about: a kind that is only
/// about some of what a source says is shown only those sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Focus {
    /// Sections that read as advice: a writer telling a correspondent what
    /// to do, what to avoid or what to value.
    Advice,
    /// Sections in which a writer judges: advises or states a position,
    /// where the rest of a correspondence is business and news.
    Judgment,
}

fn one() -> usize {
    1
}

/// One kind of task; see the module documentation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskKind {
    /// The kind every task of it records.
    pub name: String,
    /// What the generator model is asked to write. `{count}` becomes the
    /// most tasks one request may return, `{runtime}` the kind's runtime.
    pub brief: String,
    /// What the answer is.
    pub answer: AnswerForm,
    /// Whether the instruction carries the material it asks about.
    #[serde(default)]
    pub shows_material: bool,
    /// Where the student works.
    #[serde(default)]
    pub environment: SolverEnvironment,
    /// The runtime the kind's code runs in, by registry name.
    #[serde(default)]
    pub runtime: Option<String>,
    /// Privileged material beyond the reference.
    #[serde(default)]
    pub requires: Vec<Material>,
    /// Which verifiers grade an answer.
    pub verifiers: Vec<VerifierKind>,
    /// Distinct sections the evidence must span; at least one.
    #[serde(default = "one")]
    pub min_sections: usize,
    /// Which sections of a source the generator is shown for this kind;
    /// every section when `None`.
    #[serde(default)]
    pub focus: Option<Focus>,
    /// Whether the reference must be a passage of the cited evidence word for
    /// word: for a kind whose answer is what a source's author wrote, so the
    /// task cannot teach a paraphrase the model made up.
    #[serde(default)]
    pub reference_verbatim: bool,
    /// Whether the instruction must name its subject; see
    /// [`TaskKind::names_subject`]. A kind addressed to the author of the
    /// source (what would you advise) names none.
    #[serde(default = "yes")]
    pub subject_required: bool,
    /// Whether the answer is a dialogue: the instruction is the opening
    /// message of someone speaking to the writer, and the teacher's answer
    /// is a conversation that continues it.
    #[serde(default)]
    pub dialogue: bool,
    /// Whether the reference is a number the student works out from numbers
    /// the cited sections and the question state, and not one they state
    /// outright; admission checks the working the proposal states
    /// ([`super::arithmetic`]). Needs the final-number verifier.
    #[serde(default)]
    pub derived_number: bool,
}

fn yes() -> bool {
    true
}

/// Why a kind is not consistent.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("task kind {kind:?}: {reason}")]
pub struct KindError {
    /// The kind's name.
    pub kind: String,
    /// What is inconsistent.
    pub reason: String,
}

impl TaskKind {
    /// Whether a generator model may be asked to propose tasks of this
    /// kind. A workspace kind's tasks are built by code from a repository,
    /// with a check no model writes.
    #[must_use]
    pub fn model_proposable(&self) -> bool {
        self.environment != SolverEnvironment::Workspace
    }

    /// Whether only a judge can pass an answer to a task of this kind: no
    /// verifier of it besides the judged one establishes that an answer is
    /// right ([`VerifierKind::establishes`]).
    #[must_use]
    pub fn needs_judge(&self) -> bool {
        !self
            .verifiers
            .iter()
            .any(|v| *v != VerifierKind::Judged && v.establishes())
    }

    /// Checks what the fields cannot say alone: a name and a brief, at
    /// least one section and one verifier, a runtime wherever code runs, a
    /// computed answer with something to run, and verifiers that have the
    /// material they read.
    pub fn validate(&self) -> Result<(), KindError> {
        let refuse = |reason: &str| {
            Err(KindError {
                kind: self.name.clone(),
                reason: reason.to_string(),
            })
        };
        let requires = |m: Material| self.requires.contains(&m);
        let checks = requires(Material::Checks) || requires(Material::ChecksOrTests);
        let tests = requires(Material::Tests) || requires(Material::ChecksOrTests);
        let verifies = |v: VerifierKind| self.verifiers.contains(&v);
        if self.name.trim().is_empty() {
            return refuse("it has no name");
        }
        if self.brief.trim().is_empty() {
            return refuse("it has no brief");
        }
        if self.min_sections == 0 {
            return refuse("min_sections must be at least 1");
        }
        if self.verifiers.is_empty() {
            return refuse("nothing grades its answers");
        }
        if self.runtime.is_none()
            && (self.answer.needs_runtime() || self.environment == SolverEnvironment::Runtime)
        {
            return refuse("it runs code but names no runtime");
        }
        if self.answer == AnswerForm::Program && !checks && !tests {
            return refuse("a program answer requires checks, tests, or either");
        }
        if (checks || tests) && self.answer != AnswerForm::Program {
            return refuse("checks and tests grade program answers only");
        }
        if self.answer == AnswerForm::Output && !self.shows_material {
            return refuse("an output answer needs the code it is the output of shown");
        }
        if self.derived_number && !verifies(VerifierKind::FinalNumber) {
            return refuse("a derived number is graded by the final-number verifier");
        }
        if verifies(VerifierKind::Executable) && !checks {
            return refuse("the executable verifier needs checks");
        }
        if verifies(VerifierKind::MutationValidated) && !tests {
            return refuse("the mutation-validated verifier needs generated tests");
        }
        let in_workspace = self.environment == SolverEnvironment::Workspace;
        if verifies(VerifierKind::Workspace) != in_workspace {
            return refuse("the workspace verifier and the workspace environment go together");
        }
        if (self.answer == AnswerForm::Patch) != in_workspace {
            return refuse("a patch answer and the workspace environment go together");
        }
        Ok(())
    }

    /// Whether every task of the kind must name its subject: the product,
    /// document, tool, component or version it is about, in its
    /// instruction. A closed-book text answer is recalled from the source,
    /// so a question that does not say which source it is about has as many
    /// answers as there are products. A kind whose instruction shows its
    /// material (code to predict, a snippet to fix, an excerpt to
    /// transform, and the denoise kind's corrupted passage), or whose
    /// answer is computed and checked by running it, carries everything its
    /// answer depends on and names no subject.
    #[must_use]
    pub fn names_subject(&self) -> bool {
        !self.answer.is_computed() && !self.shows_material && self.subject_required
    }

    /// Whether the kind's answer is one exact fact taken from the source -
    /// a text graded by comparing it with the reference in code
    /// ([`VerifierKind::compares_with_reference`]) - so two tasks asking the
    /// same question with different references contradict each other.
    /// Answers a judge grades (an explanation, a dialogue reply) may be
    /// worded differently and still agree; a computed answer is established
    /// by running code.
    #[must_use]
    pub fn exact_answer(&self) -> bool {
        !self.answer.is_computed() && self.verifiers.iter().any(|v| v.compares_with_reference())
    }
}

/// Task kinds by name, each validated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalogue {
    kinds: BTreeMap<String, TaskKind>,
}

impl Catalogue {
    /// No kinds.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// The kinds Splinter ships: recall, taught, arithmetic, format, advise, converse,
    /// explain, predict, construct, debug, counterexample, transform, classify,
    /// retrieve, multi-turn, combine and workspace-change, and the Lua 5.1
    /// variants of predict, construct and debug.
    #[must_use]
    pub fn builtin() -> Self {
        let kinds = super::builtin_kinds::builtin_kinds()
            .into_iter()
            .map(|kind| (kind.name.clone(), kind))
            .collect();
        Self { kinds }
    }

    /// Adds `kind`, replacing one of the same name; refused when it is not
    /// consistent.
    pub fn insert(&mut self, kind: TaskKind) -> Result<(), KindError> {
        kind.validate()?;
        self.kinds.insert(kind.name.clone(), kind);
        Ok(())
    }

    /// The kind named `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TaskKind> {
        self.kinds.get(name)
    }

    /// Every kind, by name.
    pub fn kinds(&self) -> impl Iterator<Item = &TaskKind> {
        self.kinds.values()
    }
}

/// The kind of a task made from a claim: something a person taught an agent
/// in conversation.
pub const TAUGHT: &str = "taught";

/// The kind of a task that asks for a change to a source tree; see
/// [`splinter_core::kinds::WORKSPACE_CHANGE`].
pub const WORKSPACE_CHANGE: &str = splinter_core::kinds::WORKSPACE_CHANGE;

/// The runtime the built-in code kinds run in.
pub const DEFAULT_CODE_RUNTIME: &str = "python3";

/// The runtime the `-lua` variants of the code kinds run in.
pub const LUA_RUNTIME: &str = "lua";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_kind_nothing_but_a_judge_can_pass_needs_one() {
        let catalogue = Catalogue::builtin();
        let needs = |name: &str| catalogue.get(name).unwrap().needs_judge();
        // Grounding only refutes: a vague answer breaks no rule, so a judge
        // is what says a conversation is right. A judged-only kind likewise.
        assert!(needs("converse"));
        assert!(needs("explain"));
        // A stated reference, a quotation, an exact match or an executed
        // check establishes a pass without any judge.
        for name in [
            "recall",
            "taught",
            "advise",
            "predict",
            "construct",
            "debug",
        ] {
            assert!(!needs(name), "{name}");
        }
    }

    /// Arithmetic and format tasks are what a persona fine-tune erodes and
    /// trivia recall cannot show: closed-book, with one exact answer, graded
    /// by comparing the answer with the reference in code and by nothing
    /// else, so an anchor suite can hold a release to them.
    #[test]
    fn the_form_kinds_are_closed_book_and_graded_against_the_reference_by_code_alone() {
        let catalogue = Catalogue::builtin();
        for name in ["arithmetic", "format"] {
            let kind = catalogue
                .get(name)
                .unwrap_or_else(|| panic!("{name} is a kind"));
            assert_eq!(kind.environment, SolverEnvironment::ClosedBook, "{name}");
            assert!(
                kind.verifiers.iter().all(|v| v.compares_with_reference()),
                "{name}: {:?}",
                kind.verifiers
            );
            assert!(!kind.needs_judge() && kind.exact_answer(), "{name}");
        }
        for v in [
            VerifierKind::Judged,
            VerifierKind::Grounding,
            VerifierKind::Quotation,
        ] {
            assert!(!v.compares_with_reference(), "{v:?}");
        }
    }

    /// Only the standard arithmetic kind asks for a number worked out, and a kind
    /// that does so is graded by the final number.
    #[test]
    fn the_derived_property_belongs_to_arithmetic_and_needs_the_final_number_verifier() {
        let catalogue = Catalogue::builtin();
        let derived: Vec<&str> = catalogue
            .kinds()
            .filter(|k| k.derived_number)
            .map(|k| k.name.as_str())
            .collect();
        assert_eq!(derived, ["arithmetic"]);
        let mut broken = catalogue.get("recall").unwrap().clone();
        broken.derived_number = true;
        assert!(broken.validate().is_err());
    }

    /// A change to a source tree is built by code from a repository and graded
    /// by the project's own commands: no model is asked to propose one, and no
    /// judge is needed to pass one.
    #[test]
    fn the_workspace_kind_is_graded_by_commands_and_never_proposed_by_a_model() {
        let kind = Catalogue::builtin()
            .get(WORKSPACE_CHANGE)
            .cloned()
            .unwrap_or_else(|| panic!("{WORKSPACE_CHANGE} is a kind"));
        assert_eq!(kind.verifiers, [VerifierKind::Workspace]);
        assert_eq!(kind.environment, SolverEnvironment::Workspace);
        assert_eq!(kind.answer, AnswerForm::Patch);
        assert!(!kind.model_proposable() && !kind.needs_judge());
        assert!(!kind.names_subject() && !kind.exact_answer());
        // A workspace verifier without the workspace, or the workspace
        // graded by another verifier, is not a consistent kind.
        let mut broken = kind.clone();
        broken.verifiers = vec![VerifierKind::Judged];
        assert!(broken.validate().is_err());
        let mut broken = kind;
        broken.environment = SolverEnvironment::ClosedBook;
        assert!(broken.validate().is_err());
    }

    /// The Lua variants of the code kinds are the same kinds in another
    /// runtime: nothing but the name and the runtime differs.
    #[test]
    fn the_lua_kinds_are_the_code_kinds_run_in_lua() {
        let catalogue = Catalogue::builtin();
        for name in ["predict", "construct", "debug"] {
            let python = catalogue.get(name).unwrap();
            let lua = catalogue
                .get(&format!("{name}-lua"))
                .unwrap_or_else(|| panic!("{name}-lua is a kind"));
            assert_eq!(lua.runtime.as_deref(), Some(LUA_RUNTIME));
            assert_eq!(python.runtime.as_deref(), Some(DEFAULT_CODE_RUNTIME));
            let renamed = TaskKind {
                name: lua.name.clone(),
                runtime: lua.runtime.clone(),
                ..python.clone()
            };
            assert_eq!(&renamed, lua);
            assert!(lua.validate().is_ok());
        }
    }

    /// `predict-python` is `predict` under the name that says its runtime.
    #[test]
    fn predict_python_is_predict_named_for_its_runtime() {
        let catalogue = Catalogue::builtin();
        let named = catalogue.get("predict-python").unwrap();
        let predict = catalogue.get("predict").unwrap();
        assert_eq!(named.runtime.as_deref(), Some(DEFAULT_CODE_RUNTIME));
        assert_eq!(named.verifiers, predict.verifiers);
        assert_eq!(named.brief, predict.brief);
    }

    #[test]
    fn a_kind_round_trips_through_json() {
        for kind in Catalogue::builtin().kinds() {
            let json = serde_json::to_string(kind).unwrap_or_default();
            let back: TaskKind = serde_json::from_str(&json).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(&back, kind);
        }
    }
}
