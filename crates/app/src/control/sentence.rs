// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research tools that take plain-language
// requests as readily as commands, for its clients. If your team needs
// expertise in natural-language front ends to learning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A sentence typed on the workbench's `:` line, routed as `splinter
//! "SENTENCE"` routes it (`router::interpret_with`): the command the router
//! settles on runs as a detached job of the state root, as everything the
//! workbench starts does, so the jobs view follows it and closing the
//! workbench stops nothing; a reading it is unsure of, or none, is asked
//! back with each candidate's command; a refusal says why. The router, not
//! the model, decides which: a destructive or networked command is always
//! asked back.

use splinter_sdk::project::ControllerCommand;
use splinter_sdk::router::{interpret_with, IntentClassifier, Routed};
use splinter_sdk::vocabulary::job::JobSpec;
use splinter_sdk::Splinter;

use super::Outcome;
use crate::sanitize::clean_line;

/// `text` routed with `classifier`; a settled command is run as
/// `controller`'s program with its flags, as a job of `splinter`'s state
/// root.
pub(super) fn route(
    splinter: &Splinter,
    classifier: &dyn IntentClassifier,
    controller: Result<&ControllerCommand, String>,
    text: &str,
) -> Result<Outcome, String> {
    let routed =
        interpret_with(classifier, &splinter.context(), text).map_err(|e| e.to_string())?;
    match routed {
        Routed::Execute(intent) => {
            let controller = controller?;
            let words = intent.command_line();
            let mut command = vec![controller.program.to_string_lossy().into_owned()];
            command.extend(controller.flags.iter().cloned());
            command.extend(words.iter().cloned());
            let submitted = splinter
                .jobs()
                .submit(&JobSpec::single(command))
                .map_err(|e| e.to_string())?;
            Ok(Outcome::Done(clean_line(&format!(
                "`splinter {}` runs as job {}{}; the jobs view (8) follows it",
                words.join(" "),
                submitted.job.spec.as_str(),
                if submitted.launched {
                    ""
                } else {
                    " (submitted already)"
                },
            ))))
        }
        Routed::Clarify(question) => {
            let mut lines = vec![clean_line(&question.reason)];
            lines.extend(question.candidates.iter().map(|c| {
                clean_line(&format!(
                    "  splinter {}  ({:.2})",
                    c.command.join(" "),
                    c.confidence
                ))
            }));
            Ok(Outcome::Report {
                title: format!("\"{}\" asked back", clean_line(text)),
                lines,
                failed: false,
            })
        }
        Routed::Refuse(why) => Err(why),
    }
}
