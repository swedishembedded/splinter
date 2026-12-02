// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that turns a source into
// verifiable training tasks, for its clients. If your team needs expertise
// in synthetic task generation or verifier design, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The kinds Splinter ships, as [`Catalogue::builtin`] lists them.

use super::kind::{
    AnswerForm, Focus, Material, SolverEnvironment, TaskKind, VerifierKind, DEFAULT_CODE_RUNTIME,
    LUA_RUNTIME, TAUGHT, WORKSPACE_CHANGE,
};

/// A text kind, closed-book, graded by `verifiers`.
pub(super) fn text(name: &str, brief: &str, verifiers: &[VerifierKind]) -> TaskKind {
    TaskKind {
        name: name.into(),
        brief: brief.into(),
        answer: AnswerForm::Text,
        shows_material: false,
        environment: SolverEnvironment::ClosedBook,
        runtime: None,
        requires: Vec::new(),
        verifiers: verifiers.to_vec(),
        min_sections: 1,
        focus: None,
        reference_verbatim: false,
        subject_required: true,
        dialogue: false,
        derived_number: false,
    }
}

pub(super) fn builtin_kinds() -> Vec<TaskKind> {
    let mut kinds = base_kinds();
    // The code kinds again for Lua 5.1: the same briefs and checks, run in
    // the `lua` runtime, which is that version and no other.
    let lua: Vec<TaskKind> = kinds
        .iter()
        .filter(|k| matches!(k.name.as_str(), "predict" | "construct" | "debug"))
        .map(|k| TaskKind {
            name: format!("{}-lua", k.name),
            runtime: Some(LUA_RUNTIME.to_string()),
            ..k.clone()
        })
        .collect();
    kinds.extend(lua);
    // `predict` is Python already; the drills of a repository's Python code
    // carry the name that says so, beside `predict-lua`.
    let predict = kinds.iter().find(|k| k.name == "predict").cloned();
    kinds.extend(predict.map(|k| TaskKind {
        name: "predict-python".into(),
        ..k
    }));
    kinds
}

fn base_kinds() -> Vec<TaskKind> {
    use VerifierKind::{
        Consistency, Executable, FinalNumber, Formal, Grounding, Judged, LineCount,
        MutationValidated, Quotation, Speech, Stated, Terms, Workspace,
    };
    let code = || Some(DEFAULT_CODE_RUNTIME.to_string());
    vec![
        text(
            "recall",
            "Write up to {count} questions, each asking for one fact the sections state. The \
             reference is the fact, as short as it can be while complete.",
            &[Stated, Judged],
        ),
        // What a person told an agent, which the model should be able to
        // give back. Its reference is a sentence, so an answer is graded by
        // the terms it carries, not by containing the sentence.
        text(
            TAUGHT,
            "Write up to {count} questions, each asking for something a person told the agent \
             that the sections record. The reference is what they told it, as one complete \
             sentence.",
            &[Terms, Judged],
        ),
        // The two form kinds are what an anchor suite holds a release to. An
        // arithmetic task is admitted only where its number is worked out
        // from numbers the sections state; a format task's N is stated.
        TaskKind {
            derived_number: true,
            ..text(
                "arithmetic",
                "Write up to {count} questions, each needing a number worked out from quantities \
             the sections state, never a figure they give outright. Each question names its \
             operation (sum, difference, product, ratio, average, how many times, 'a as a \
             percent of b', 'percent change from a to b'), the unit of its answer ('in mA'), \
             ends in '?' and is followed by: work it out, then end your reply with 'The answer \
             is' and the number. The reference is that number alone, no unit. `working` is the \
             expression giving it: two or more quotes, one number each, word for word from the \
             sections (one at least) or your question, both operands of a sum or difference \
             quoted in the same unit, a count your question names (an average's: the number of \
             quotes), 100 for a percentage, + - * / and parentheses, ending in the operation \
             the question names: ('40 mA' + '900 mA') / 2.",
                &[FinalNumber],
            )
        },
        text(
            "format",
            "Write up to {count} requests, each for exactly N items the sections name, one per \
             line and no other text, where N is a number the sections state. The reference is \
             N alone.",
            &[LineCount],
        ),
        TaskKind {
            name: "advise".into(),
            brief: "Write up to {count} requests for advice, each the message of someone \
                    describing a concrete predicament in their own words and asking what the \
                    writer of the sections would advise. The reference is the writer's advice \
                    itself: a passage of the sections, copied word for word, of at most 85 \
                    words, that answers the predicament. Cite the section it is in as the \
                    evidence. The instruction must stand on its own: do not mention the \
                    sections, a letter, a date or the person written to, and do not give the \
                    advice."
                .into(),
            answer: AnswerForm::Text,
            shows_material: false,
            environment: SolverEnvironment::ClosedBook,
            runtime: None,
            requires: Vec::new(),
            verifiers: vec![Quotation, Judged],
            min_sections: 1,
            focus: Some(Focus::Advice),
            reference_verbatim: true,
            subject_required: false,
            dialogue: false,
            derived_number: false,
        },
        TaskKind {
            name: "converse".into(),
            brief: "Write up to {count} opening messages, each from someone who wants to talk \
                    with the writer of the sections about a matter the sections bear on: their \
                    own situation, a decision, a question about how to think or live. The \
                    reference is the passage of the sections, copied word for word, of at most \
                    85 words, that the writer would draw on in answering. Cite the section it \
                    is in as the evidence. The message must stand on its own: do not \
                    mention the sections, a letter, a date or the person written to, and do \
                    not give the answer."
                .into(),
            answer: AnswerForm::Text,
            shows_material: false,
            environment: SolverEnvironment::ClosedBook,
            runtime: None,
            requires: Vec::new(),
            verifiers: vec![Grounding, Speech, Judged],
            min_sections: 1,
            focus: Some(Focus::Judgment),
            reference_verbatim: true,
            subject_required: false,
            dialogue: true,
            derived_number: false,
        },
        text(
            "explain",
            "Write up to {count} requests to explain why or how something the sections \
             describe works. The reference is a short explanation built from the sections' \
             own statements.",
            &[Judged],
        ),
        TaskKind {
            name: "predict".into(),
            brief: "Write up to {count} tasks that show a short, self-contained {runtime} \
                    program exercising what the sections describe and ask what it prints. Put \
                    the program in `material` and the question alone in the instruction (the \
                    program is shown below it); the reference is what you expect it to print \
                    (the program is run, and what it prints is the answer)."
                .into(),
            answer: AnswerForm::Output,
            shows_material: true,
            environment: SolverEnvironment::ClosedBook,
            runtime: code(),
            requires: Vec::new(),
            verifiers: vec![Formal],
            min_sections: 1,
            focus: None,
            reference_verbatim: false,
            subject_required: true,
            dialogue: false,
            derived_number: false,
        },
        TaskKind {
            name: "construct".into(),
            brief: "Write up to {count} tasks asking for {runtime} code that meets a \
                    specification the sections give. The reference is a correct solution; \
                    add checks that call it, and tests strong enough to fail on small \
                    mistakes in it."
                .into(),
            answer: AnswerForm::Program,
            shows_material: false,
            environment: SolverEnvironment::Runtime,
            runtime: code(),
            requires: vec![Material::ChecksOrTests],
            verifiers: vec![Executable, MutationValidated],
            min_sections: 1,
            focus: None,
            reference_verbatim: false,
            subject_required: true,
            dialogue: false,
            derived_number: false,
        },
        TaskKind {
            name: "debug".into(),
            brief: "Write up to {count} tasks that show a short {runtime} snippet with one bug \
                    against what the sections specify, and ask for the fixed code. Put the \
                    faulty snippet in `material` and the question alone in the instruction (the \
                    snippet is shown below it); the \
                    reference is the fixed code, and the checks pass on it and fail on the \
                    snippet."
                .into(),
            answer: AnswerForm::Program,
            shows_material: true,
            environment: SolverEnvironment::Runtime,
            runtime: code(),
            requires: vec![Material::Checks],
            verifiers: vec![Executable],
            min_sections: 1,
            focus: None,
            reference_verbatim: false,
            subject_required: true,
            dialogue: false,
            derived_number: false,
        },
        // Built by code from a repository, never proposed by a model: the
        // brief is the sentence the instruction is composed from.
        TaskKind {
            name: WORKSPACE_CHANGE.into(),
            brief: "Change the source tree so that the behaviour its tests describe holds again."
                .into(),
            answer: AnswerForm::Patch,
            shows_material: false,
            environment: SolverEnvironment::Workspace,
            runtime: None,
            requires: Vec::new(),
            verifiers: vec![Workspace],
            min_sections: 1,
            focus: None,
            reference_verbatim: false,
            subject_required: false,
            dialogue: false,
            derived_number: false,
        },
        text(
            "counterexample",
            "Write up to {count} tasks that state a plausible but false generalisation about \
             what the sections describe and ask for a counterexample. The reference is the \
             counterexample the sections give.",
            &[Judged],
        ),
        TaskKind {
            shows_material: true,
            ..text(
                "transform",
                "Write up to {count} tasks that show a short excerpt of the sections in \
                 `material` (shown below the instruction, which is the question alone) and ask \
                 for it in another form \
                 (a list, a table row, JSON). The reference is the transformed excerpt.",
                &[Formal, Judged],
            )
        },
        text(
            "classify",
            "Write up to {count} tasks that name an item the sections describe and ask which \
             of a stated set of categories it belongs to. The reference is the category, as \
             the sections name it.",
            &[Formal, Consistency],
        ),
        text(
            "retrieve",
            "Write up to {count} questions and, as each reference, the heading of the section \
             that answers it, exactly as the section writes it.",
            &[Formal],
        ),
        text(
            "multi-turn",
            "Write up to {count} short dialogues about what the sections describe: two or \
             three alternating 'User:' and 'Assistant:' turns in the instruction, ending with a \
             user turn. The reference is the assistant's next reply.",
            &[Judged],
        ),
        TaskKind {
            min_sections: 2,
            focus: None,
            reference_verbatim: false,
            subject_required: true,
            ..text(
                "combine",
                "Write up to {count} questions that can only be answered by combining facts \
                 from two or more different sections. Cite evidence from each section used.",
                &[Judged],
            )
        },
    ]
}
