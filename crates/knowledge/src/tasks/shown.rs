// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-task generation whose answers come
// from running code, not from a model's say-so, for its clients. If your team
// needs expertise in verifiable synthetic data, you can procure our services
// by sending an email to info@swedishembedded.com.

//! What the solver of a model-written task is shown, and the answer of a
//! task whose answer is the output of the code it shows: both established by
//! code, so neither depends on the model writing them correctly.

use splinter_sandbox::{CodeCall, RuntimeEnvironment};

use super::admit::Refusal;
use super::generate_error::GenerateError;
use super::kind::{AnswerForm, TaskKind};
use super::reply::Candidate;
use super::Rejection;

/// `candidate` with the instruction the solver is shown. A kind that shows
/// material has the model write the question alone and the material apart;
/// the material is set below the question here, fenced, so it is shown once
/// and exactly as it is run or graded. A question that already repeats the
/// material is refused: a small model wraps it in other code (`x = [[...]]`)
/// and the solver would be asked about a program that is not the one run.
pub(super) fn shown(kind: &TaskKind, mut candidate: Candidate) -> Result<Candidate, Refusal> {
    if kind.shows_material {
        candidate.material = candidate.material.take().map(|m| unfenced(&m));
    }
    let Some(material) = candidate
        .material
        .as_deref()
        .filter(|m| !m.trim().is_empty())
    else {
        return Ok(candidate);
    };
    if !kind.shows_material {
        return Ok(candidate);
    }
    if candidate.instruction.contains(material.trim()) {
        return Err((
            Rejection::MaterialNotShown,
            "the instruction repeats the material, which is shown below it".into(),
        ));
    }
    let fence = match kind.runtime.as_deref() {
        Some("python3") => "python",
        Some(runtime) => runtime,
        None => "",
    };
    candidate.instruction = format!(
        "{}\n\n```{fence}\n{}\n```",
        candidate.instruction.trim_end(),
        material.trim_end()
    );
    Ok(candidate)
}

/// `material` without the Markdown fence a model wrapped it in: a block that
/// opens with a fence line (```` ```python ````) and ends with a closing
/// fence is the code between them. Anything else is returned as it is.
fn unfenced(material: &str) -> String {
    let trimmed = material.trim();
    let inner = trimmed
        .strip_prefix("```")
        .and_then(|rest| rest.split_once('\n'))
        .and_then(|(_language, body)| body.trim_end().strip_suffix("```"));
    match inner {
        Some(code) if !code.contains("```") => code.trim_end().to_string(),
        _ => material.to_string(),
    }
}

/// What a program of each runtime reads that the language does not define:
/// a pseudo-random generator's draws, the clock, the environment, input,
/// the collector's figures, compiled bytecode. A computed answer that comes
/// from one is a fact about one machine, not about the language - a seeded
/// `math.random` prints what the C library's generator draws - and training
/// a policy to repeat it teaches noise: a Qwen3-4B fine-tuned on six such
/// answers lost 15 of the 35 other probes it passed.
pub(super) fn undefined_by_the_language(runtime: &str) -> &'static [&'static str] {
    match runtime {
        "lua" => &[
            "math.random",
            "os.time",
            "os.clock",
            "os.date",
            "os.getenv",
            "os.tmpname",
            "io.read",
            "collectgarbage",
            "string.dump",
        ],
        "python3" => &[
            "import random",
            "from random",
            "random.",
            "import time",
            "time.time",
            "datetime.now",
            "os.environ",
            "os.getenv",
            "uuid",
            "input(",
            "id(",
            "hash(",
        ],
        _ => &[],
    }
}

/// The most characters a computed reference may have: an answer the solver
/// is to write out, not a dump.
pub(super) const MAX_COMPUTED_OUTPUT: usize = 2_000;

/// For a kind whose answer is the output of the material, the reference is
/// what running the material prints, not what the model says it prints: the
/// runtime is the oracle, and a small model that mispredicts its own
/// program would otherwise have a sound task refused. The material must run
/// to completion, print something of a bounded size, and print the same on
/// a second run (no clock, no unseeded randomness). A claim the run
/// disproves is kept in [`Candidate::claimed`], so the task can say it was
/// relabelled.
pub(super) fn computed(
    kind: &TaskKind,
    runtime: Option<&RuntimeEnvironment>,
    mut candidate: Candidate,
) -> Result<Result<Candidate, Refusal>, GenerateError> {
    let (AnswerForm::Output, Some(runtime), Some(code)) = (
        &kind.answer,
        runtime,
        candidate.material.clone().filter(|m| !m.trim().is_empty()),
    ) else {
        return Ok(Ok(candidate));
    };
    if let Some(name) = kind.runtime.as_deref().and_then(|r| {
        undefined_by_the_language(r)
            .iter()
            .find(|n| code.contains(*n))
    }) {
        return Ok(Err((
            Rejection::ChecksFailed,
            format!(
                "the material's output depends on `{name}`, which the language does not define"
            ),
        )));
    }
    let call = CodeCall { code, stdin: None };
    let first = runtime.run(&call)?;
    let refused = |why: String| Ok(Err((Rejection::ChecksFailed, why)));
    if first.timed_out || first.exit_code != Some(0) {
        let stderr: String = first.stderr.chars().take(300).collect();
        return refused(format!(
            "the material does not run to completion (exit {:?}): {stderr}",
            first.exit_code
        ));
    }
    let printed = first.stdout.trim_end().to_string();
    if printed.trim().is_empty() {
        return refused("the material prints nothing".into());
    }
    if printed.chars().count() > MAX_COMPUTED_OUTPUT {
        return refused(format!(
            "the material prints more than {MAX_COMPUTED_OUTPUT} characters"
        ));
    }
    if runtime.run(&call)?.stdout.trim_end() != printed {
        return refused("the material prints something else when run again".into());
    }
    // Whitespace is not a disagreement: the grading normalises it too.
    let agrees = candidate
        .reference
        .split_whitespace()
        .eq(printed.split_whitespace());
    if !agrees {
        candidate.claimed = Some(std::mem::take(&mut candidate.reference));
    }
    candidate.reference = printed;
    Ok(Ok(candidate))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(material: &str) -> Candidate {
        serde_json::from_value(serde_json::json!({
            "instruction": "What does it print?",
            "reference": "1",
            "evidence": [],
            "material": material,
        }))
        .unwrap()
    }

    fn python_predict() -> TaskKind {
        crate::tasks::Catalogue::builtin()
            .get("predict-python")
            .unwrap()
            .clone()
    }

    /// A small model writes the material the way it writes a chat reply, in a
    /// fenced block; the fence is not program text (it is a syntax error in
    /// Python) and the instruction fences the material itself, once.
    #[test]
    fn material_the_model_wrapped_in_a_markdown_fence_is_the_code_inside_it() {
        for wrapped in ["```python\nprint(1)\n```", "  ```\nprint(1)\n```\n"] {
            let shown = shown(&python_predict(), candidate(wrapped)).unwrap();
            assert_eq!(shown.material.as_deref(), Some("print(1)"), "{wrapped:?}");
            assert_eq!(
                shown.instruction,
                "What does it print?\n\n```python\nprint(1)\n```"
            );
        }
        let plain = shown(&python_predict(), candidate("x = '```'\nprint(x)")).unwrap();
        assert_eq!(plain.material.as_deref(), Some("x = '```'\nprint(x)"));
    }
}
