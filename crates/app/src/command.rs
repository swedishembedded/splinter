// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research tools that can be driven by keys,
// mouse or typed commands alike, for its clients. If your team needs
// expertise in command-driven interfaces, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The `:` command line: the same commands the keys run, and the ones that
//! take an argument.

use crate::bindings::Cmd;
use crate::control::counterfactual::BatchHow;
use crate::control::CampaignRead;
use crate::ids::View;
use splinter_sdk::counterfactuals::{Trains, TransformationKind};

/// A command typed on the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// A command a key also runs.
    Run(Cmd),
    /// Sort the pane by a column.
    Sort {
        /// The column's name.
        column: String,
        /// Largest first.
        descending: bool,
    },
    /// Filter the pane (`None`: remove the filter).
    Filter(Option<String>),
    /// Search the pane.
    Search(String),
    /// Save the trials filter and sort in force as the project's view.
    Save(String),
    /// List the project's saved views, or run the one named.
    Saved(Option<String>),
    /// Correct the marked trials (else the selected one): the teacher role,
    /// the locating instruction and the fork point's schema.
    Correct {
        /// The teacher role.
        teacher: String,
        /// The instruction file.
        instruction: String,
        /// The schema file.
        output_schema: String,
    },
    /// A counterfactual of the trajectory in the conversation viewer.
    Counterfactual(CounterfactualCmd),
    /// Correct the running attempt selected in the Attempts view: one line
    /// that steers the turn it runs.
    Steer(String),
    /// Read the compute of the run in focus.
    Compute,
    /// Read what a loop, a study or a probe left behind.
    Campaign(crate::control::CampaignRead),
    /// Open the dataset builder on a specification file of the project, or
    /// on a new one.
    Dataset(Option<String>),
    /// List the project's dataset snapshots, or read the one named with its
    /// records.
    Snapshots(Option<String>),
    /// Export a snapshot into a new or empty directory of the project.
    ExportSnapshot {
        /// The snapshot.
        id: String,
        /// The directory.
        out: String,
    },
    /// Go to the trial a snapshot's record was made from.
    Record {
        /// The snapshot.
        id: String,
        /// `train` or `validation`.
        split: String,
        /// The record's line, from 0.
        line: usize,
    },
    /// A release action on the release selected in the Models view.
    Release(ReleaseCmd),
    /// `evaluate CAPABILITY`: the candidate selected in the Models view
    /// evaluated on the capability and promoted by its requirements.
    Evaluate(String),
    /// A sentence, routed as `splinter "SENTENCE"` routes it: a line of
    /// several words whose first names no command.
    Sentence(String),
}

/// A release action typed on the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReleaseCmd {
    /// `release-export DIR`.
    Export(String),
    /// `release-merge DIR`.
    Merge(String),
    /// `release-gguf TIER DIR`.
    Gguf {
        /// The quantized tier.
        tier: String,
        /// A new directory inside the project.
        out: String,
    },
    /// `publish REPO [public] [license=SPDX] [token=FILE] [hub=URL]`.
    Publish {
        /// The model repository.
        repo: String,
        /// Public, on approval.
        public: bool,
        /// The licence; the base's own when not named.
        license: Option<String>,
        /// A file holding the Hub's access token.
        token_file: Option<String>,
        /// The Hub.
        endpoint: Option<String>,
    },
    /// `rollback ALIAS`.
    Rollback {
        /// The alias.
        alias: String,
    },
}

/// `publish`'s words.
fn publish(rest: &str) -> Result<ReleaseCmd, String> {
    let mut words = rest.split_whitespace();
    let repo = words
        .next()
        .ok_or("publish REPO [public] [license=SPDX] [token=FILE] [hub=URL]")?
        .to_owned();
    let (mut public, mut license, mut token_file, mut endpoint) = (false, None, None, None);
    for word in words {
        match word.split_once('=') {
            None if word == "public" => public = true,
            Some(("license", v)) => license = Some(v.to_owned()),
            Some(("token", v)) => token_file = Some(v.to_owned()),
            Some(("hub", v)) => endpoint = Some(v.to_owned()),
            _ => {
                return Err(format!(
                    "publish: {word} is none of public, license=SPDX, token=FILE, hub=URL"
                ))
            }
        }
    }
    Ok(ReleaseCmd::Publish {
        repo,
        public,
        license,
        token_file,
        endpoint,
    })
}

/// What every command is called, for the error that lists them.
/// What a counterfactual command asks of the conversation on screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CounterfactualCmd {
    /// The marked messages (else the selected one) transformed.
    Transform {
        /// The transformation.
        kind: TransformationKind,
        /// Why.
        reason: String,
    },
    /// A counterfactual beside its source.
    Compare {
        /// Its digest or a prefix of its hex; the latest when none.
        id: Option<String>,
    },
    /// Which side of a counterfactual trains.
    Train {
        /// What trains.
        trains: Trains,
        /// Its digest or a prefix of its hex; the latest when none.
        id: Option<String>,
        /// Why.
        reason: String,
    },
    /// A counterfactual batch over the marked trajectories.
    Batch {
        /// What it does to each.
        how: BatchHow,
    },
    /// A model asked for proposals.
    Propose {
        /// The model reference the proposing role is bound to.
        model: String,
    },
    /// A proposal accepted.
    Accept {
        /// Its digest or a prefix of its hex; the latest when none.
        proposal: Option<String>,
        /// The transformation, by its place; every one when none.
        index: Option<usize>,
    },
}

/// Whether `word` reads as a digest's hex prefix: eight or more hex digits.
fn hex_prefix(word: &str) -> bool {
    let hex = word.trim_start_matches("sha256:");
    hex.len() >= 8 && hex.chars().all(|c| c.is_ascii_hexdigit())
}

/// The counterfactual command `name` with the argument `rest`.
fn counterfactual(name: &str, rest: &str) -> Result<CounterfactualCmd, String> {
    let words: Vec<&str> = rest.split_whitespace().collect();
    let text = |from: usize| words.get(from..).unwrap_or_default().join(" ");
    Ok(match name {
        "transform" => match words.first() {
            Some(kind) if words.len() > 1 => CounterfactualCmd::Transform {
                kind: kind.parse()?,
                reason: text(1),
            },
            _ => return Err("transform KIND REASON: the transformation and why".into()),
        },
        "cf-batch" => CounterfactualCmd::Batch {
            how: match words.as_slice() {
                ["propose", model] => BatchHow::Propose {
                    model: (*model).to_owned(),
                },
                ["apply", kind, ..] if words.len() > 2 => {
                    let transformation: TransformationKind = kind.parse()?;
                    if transformation.at(&[]).is_err() {
                        return Err(format!(
                            "{transformation} names messages, which differ by trajectory: \
                             propose it with a model, then accept the proposals"
                        ));
                    }
                    BatchHow::Apply {
                        transformation,
                        reason: text(2),
                    }
                }
                ["apply", ..] => return Err("cf-batch apply KIND REASON: say why".into()),
                _ => return Err("cf-batch propose MODEL, or cf-batch apply KIND REASON".into()),
            },
        },
        "cf-compare" => CounterfactualCmd::Compare {
            id: words.first().map(|w| (*w).to_owned()),
        },
        "train" => {
            let trains = match words.first() {
                Some(&"original") => Trains::Original,
                Some(&"derived") => Trains::Derived,
                Some(&"both") => Trains::Both,
                _ => return Err("train original|derived|both [ID] REASON".into()),
            };
            let id = words
                .get(1)
                .filter(|w| hex_prefix(w))
                .map(|w| (*w).to_owned());
            let reason = text(if id.is_some() { 2 } else { 1 });
            if reason.is_empty() {
                return Err("train original|derived|both [ID] REASON: say why".into());
            }
            CounterfactualCmd::Train { trains, id, reason }
        }
        "propose-transforms" => match words.as_slice() {
            [model] => CounterfactualCmd::Propose {
                model: (*model).to_owned(),
            },
            _ => return Err("propose-transforms MODEL: the model reference asked".into()),
        },
        _ => {
            let mut accept = CounterfactualCmd::Accept {
                proposal: None,
                index: None,
            };
            if let CounterfactualCmd::Accept { proposal, index } = &mut accept {
                for word in &words {
                    match word.parse::<usize>() {
                        Ok(n) if !hex_prefix(word) => *index = Some(n),
                        _ if hex_prefix(word) => *proposal = Some((*word).to_owned()),
                        _ => return Err("accept-transform [PROPOSAL] [N]".into()),
                    }
                }
            }
            accept
        }
    })
}

const NAMES: &str = "q, quit, help, new, task, config, view NAME, a view's name, sort COLUMN [asc|desc], filter [EXPR], search TEXT, save NAME, saved [NAME], compute, loop DIR, study STUDY DIR, probe RUN, accept-routine, batch, steer TEXT, correct TEACHER INSTRUCTION SCHEMA, transform KIND REASON, cf-batch propose MODEL|apply KIND REASON, cf-compare [ID], train SIDE [ID] REASON, propose-transforms MODEL, accept-transform [PROPOSAL] [N], dataset [FILE], snapshots [ID], snapshot-export ID DIR, record ID SPLIT LINE, release-export DIR, release-merge DIR, release-gguf TIER DIR, evaluate CAPABILITY, publish REPO [public] [license=SPDX] [token=FILE] [hub=URL], rollback ALIAS, back, forward, raw, axis";

/// `line` (without the `:`) as a command.
///
/// # Errors
/// The line names no command, or its argument is wrong.
pub fn parse(line: &str) -> Result<Command, String> {
    let line = line.trim();
    let (name, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let rest = rest.trim();
    let view = |name: &str| match name {
        "run" => Some(View::Runs),
        "trial" => Some(View::Trials),
        "conv" => Some(View::Conversation),
        _ => View::ALL.into_iter().find(|v| v.name() == name),
    };
    Ok(match name {
        "q" | "quit" | "q!" => Command::Run(Cmd::ForceQuit),
        "help" | "h" => Command::Run(Cmd::Help),
        "new" => Command::Run(Cmd::NewRun),
        "config" => Command::Run(Cmd::ProjectConfig),
        "task" => Command::Run(Cmd::NewTask),
        "import" => Command::Run(Cmd::ImportTasks),
        "accept-routine" => Command::Run(Cmd::AcceptRoutine),
        "batch" => Command::Run(Cmd::CurationBatch),
        "back" => Command::Run(Cmd::Back),
        "forward" => Command::Run(Cmd::Forward),
        "raw" => Command::Run(Cmd::CycleRaw),
        "axis" => Command::Run(Cmd::CycleAxis),
        "view" => Command::Run(Cmd::View(view(rest).ok_or_else(|| {
            let names: Vec<&str> = View::ALL.iter().map(|v| v.name()).collect();
            format!("no view `{rest}`: {}", names.join(", "))
        })?)),
        "sort" => {
            let mut words = rest.split_whitespace();
            let column = words
                .next()
                .ok_or("sort needs a column: :sort reward desc")?
                .to_owned();
            let descending = match words.next() {
                None | Some("asc") => false,
                Some("desc") => true,
                Some(other) => return Err(format!("`{other}`: sort order is asc or desc")),
            };
            Command::Sort { column, descending }
        }
        "filter" => Command::Filter((!rest.is_empty()).then(|| rest.to_owned())),
        "search" if !rest.is_empty() => Command::Search(rest.to_owned()),
        "save" if !rest.is_empty() => Command::Save(rest.to_owned()),
        "saved" => Command::Saved((!rest.is_empty()).then(|| rest.to_owned())),
        "loop" if !rest.is_empty() => Command::Campaign(CampaignRead::Loop {
            dir: rest.to_owned(),
        }),
        "probe" if !rest.is_empty() => Command::Campaign(CampaignRead::Probe {
            run: rest.to_owned(),
        }),
        "compute" => Command::Compute,
        "release-export" if !rest.is_empty() => {
            Command::Release(ReleaseCmd::Export(rest.to_owned()))
        }
        "release-merge" if !rest.is_empty() => Command::Release(ReleaseCmd::Merge(rest.to_owned())),
        "release-export" | "release-merge" => {
            return Err(format!("{name} DIR: a new directory inside the project"))
        }
        "release-gguf" => match rest.split_whitespace().collect::<Vec<_>>().as_slice() {
            [tier, out] => Command::Release(ReleaseCmd::Gguf {
                tier: (*tier).to_owned(),
                out: (*out).to_owned(),
            }),
            _ => {
                return Err(
                    "release-gguf TIER DIR: the quantized tier (Q8_0, Q4_K, ...) and a new \
                     directory inside the project"
                        .into(),
                )
            }
        },
        "publish" => Command::Release(publish(rest)?),
        "evaluate" if !rest.is_empty() && !rest.contains(' ') => Command::Evaluate(rest.to_owned()),
        "evaluate" => {
            return Err("evaluate CAPABILITY: the capability to evaluate the candidate on".into())
        }
        "rollback" if !rest.is_empty() && !rest.contains(' ') => {
            Command::Release(ReleaseCmd::Rollback {
                alias: rest.to_owned(),
            })
        }
        "rollback" => return Err("rollback ALIAS: the alias to move back".into()),
        "dataset" => Command::Dataset((!rest.is_empty()).then(|| rest.to_owned())),
        "snapshots" | "snapshot" => Command::Snapshots((!rest.is_empty()).then(|| rest.to_owned())),
        "snapshot-export" => match rest.split_whitespace().collect::<Vec<_>>().as_slice() {
            [id, out] => Command::ExportSnapshot {
                id: (*id).to_owned(),
                out: (*out).to_owned(),
            },
            _ => return Err("snapshot-export ID DIR: the snapshot and a new directory".into()),
        },
        "record" => match rest.split_whitespace().collect::<Vec<_>>().as_slice() {
            [id, split, line] => Command::Record {
                id: (*id).to_owned(),
                split: (*split).to_owned(),
                line: line
                    .parse()
                    .map_err(|_| format!("record: {line} is no line number"))?,
            },
            _ => {
                return Err(
                    "record ID SPLIT LINE: the snapshot, train or validation, the line".into(),
                )
            }
        },
        "transform" | "cf-batch" | "cf-compare" | "train" | "propose-transforms"
        | "accept-transform" => Command::Counterfactual(counterfactual(name, rest)?),
        "steer" if rest.is_empty() => {
            return Err("steer TEXT: the correction, one line".into());
        }
        "steer" => Command::Steer(rest.to_owned()),
        "correct" => {
            let words: Vec<&str> = rest.split_whitespace().collect();
            match words.as_slice() {
                [teacher, instruction, schema] => Command::Correct {
                    teacher: (*teacher).to_owned(),
                    instruction: (*instruction).to_owned(),
                    output_schema: (*schema).to_owned(),
                },
                _ => return Err(
                    "correct needs the teacher role, the instruction and the fork point's schema: \
                         :correct ROLE INSTRUCTION SCHEMA"
                        .into(),
                ),
            }
        }
        "study" => {
            let mut words = rest.split_whitespace();
            match (words.next(), words.next(), words.next()) {
                (Some(study), Some(out), None) => Command::Campaign(CampaignRead::Study {
                    study: study.to_owned(),
                    out: out.to_owned(),
                }),
                _ => {
                    return Err(
                        "study needs the study file and its directory: :study STUDY DIR".into(),
                    )
                }
            }
        }
        "" => return Err("type a command (:help lists the keys)".into()),
        other => match view(other) {
            Some(v) => Command::Run(Cmd::View(v)),
            None if !rest.is_empty() => Command::Sentence(line.to_owned()),
            None => return Err(format!("no command `{other}` ({NAMES}), or a sentence")),
        },
    })
}
