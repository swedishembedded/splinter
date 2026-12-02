// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines whose agent settings are
// stated once, as what they mean, for its clients. If your team needs
// expertise in configuring coding agents for reproducible experiments, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Agent settings stated as what they mean, made into the configuration the
//! agent reads. Whether a model reasons (`thinking`) and the turn budget an
//! agent must keep to (`budget.turns`) reach sven only through its
//! configuration file, which it takes once (`--config FILE`): so the
//! configuration a profile names, if any, and these settings become one
//! file, published to the worker beside the profile's other files and
//! pinned by its digest like them. A setting the profile's file states too
//! is refused: it is stated once.

use serde_yaml::{Mapping, Value};
use splinter_core::digest::Digest;
use splinter_core::factory::trial::RunBudget;

const SVEN: &str = "sven";
const CONFIG: &str = "--config";

/// Where the made configuration is published, relative to the worker's files.
pub const PUBLISHED_DIR: &str = "agent";

/// A pass's agent arguments and files with its typed settings made into the
/// agent's configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Configured {
    /// The arguments, naming the made configuration where one is made.
    pub args: Vec<String>,
    /// The repository files the agent is given (the profile's configuration
    /// file left out when it is layered into the made one).
    pub files: Vec<String>,
    /// The made configuration: its published path and its text.
    pub made: Option<(String, String)>,
}

/// `args` and `files` with `thinking` and the budget's turns made into
/// `agent`'s configuration; `read` reads a repository file. Unchanged when
/// neither is given, or for another agent's budget (which is then only
/// checked after a trial).
///
/// `inherited` is how the connection of the model the agent is pointed at
/// asks it to reason: the setting of a `sven` profile that states no
/// `thinking` of its own and whose configuration file does not state it
/// either, so the agent does not fall back to a default that would make a
/// reasoning model think where the run closes reasoning. It is never an
/// error and never applies to an agent whose configuration is not known.
///
/// # Errors
/// `thinking` for an agent whose configuration is not known; a `--config`
/// that is not one of `files`, or not a YAML mapping; a setting its file
/// states too.
pub fn configure(
    agent: &str,
    args: Vec<String>,
    files: Vec<String>,
    thinking: Option<bool>,
    inherited: Option<bool>,
    budget: Option<&RunBudget>,
    read: &dyn Fn(&str) -> Result<String, String>,
) -> Result<Configured, String> {
    let unchanged = |args, files| Configured {
        args,
        files,
        made: None,
    };
    if agent != SVEN {
        if thinking.is_some() {
            return Err(format!(
                "agent {agent} takes no `thinking`: its configuration is not known; give it in its own files"
            ));
        }
        return Ok(unchanged(args, files));
    }
    if thinking.is_none() && inherited.is_none() && budget.is_none() {
        return Ok(unchanged(args, files));
    }
    let (original_args, original_files) = (args.clone(), files.clone());
    let (args, base) = take_config(args)?;
    let mut document = match &base {
        Some(path) => {
            if !files.contains(path) {
                return Err(format!("{CONFIG} {path} is not one of the agent's `files`"));
            }
            match serde_yaml::from_str::<Value>(&read(path)?).map_err(|e| format!("{path}: {e}"))? {
                Value::Mapping(m) => m,
                Value::Null => Mapping::new(),
                _ => return Err(format!("{path}: not a YAML mapping")),
            }
        }
        None => Mapping::new(),
    };
    let from = base.as_deref().unwrap_or("the profile");
    let file_states_thinking = mentions(&Value::Mapping(document.clone()), "enable_thinking");
    if file_states_thinking && thinking.is_some() {
        return Err(format!(
            "{from} sets enable_thinking and the profile states `thinking`: state it once"
        ));
    }
    // What the profile's own file says is the profile's word, over the connection's.
    let thinking = thinking.or(inherited.filter(|_| !file_states_thinking));
    if thinking.is_none() && budget.is_none() {
        return Ok(unchanged(original_args, original_files));
    }
    if let Some(thinking) = thinking {
        set(
            &mut document,
            "model",
            "enable_thinking",
            Value::Bool(thinking),
        );
    }
    if let Some(budget) = budget {
        if section(&document, "agent").is_some_and(|a| a.contains_key("max_tool_rounds")) {
            return Err(format!(
                "{from} sets agent.max_tool_rounds and the profile's budget states its turns: state them once"
            ));
        }
        set(
            &mut document,
            "agent",
            "max_tool_rounds",
            Value::from(budget.turns),
        );
    }
    let text = serde_yaml::to_string(&Value::Mapping(document)).map_err(|e| e.to_string())?;
    let digest = Digest::of(text.as_bytes()).to_string();
    let short = digest.rsplit(':').next().unwrap_or(&digest);
    let published = format!(
        "{PUBLISHED_DIR}/sven-{}.yaml",
        &short[..12.min(short.len())]
    );
    let mut args = args;
    args.splice(0..0, [CONFIG.to_owned(), published.clone()]);
    let files = files
        .into_iter()
        .filter(|f| Some(f) != base.as_ref())
        .collect();
    Ok(Configured {
        args,
        files,
        made: Some((published, text)),
    })
}

/// `args` without its `--config FILE` (or `--config=FILE`), and the file.
fn take_config(args: Vec<String>) -> Result<(Vec<String>, Option<String>), String> {
    let (mut rest, mut found) = (Vec::new(), None);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let value = if arg == CONFIG {
            Some(args.next().ok_or("--config names no file")?)
        } else {
            arg.strip_prefix(&format!("{CONFIG}=")).map(str::to_owned)
        };
        match value {
            Some(_) if found.is_some() => return Err("--config is given twice".into()),
            Some(path) => found = Some(path),
            None => rest.push(arg),
        }
    }
    Ok((rest, found))
}

fn section<'m>(document: &'m Mapping, name: &str) -> Option<&'m Mapping> {
    document.get(name).and_then(Value::as_mapping)
}

fn set(document: &mut Mapping, name: &str, key: &str, value: Value) {
    let entry = document
        .entry(Value::from(name))
        .or_insert_with(|| Value::Mapping(Mapping::new()));
    if !entry.is_mapping() {
        *entry = Value::Mapping(Mapping::new());
    }
    if let Value::Mapping(m) = entry {
        m.insert(Value::from(key), value);
    }
}

/// Whether `key` is set anywhere in `value`.
fn mentions(value: &Value, key: &str) -> bool {
    match value {
        Value::Mapping(m) => m
            .iter()
            .any(|(k, v)| k.as_str() == Some(key) || mentions(v, key)),
        Value::Sequence(s) => s.iter().any(|v| mentions(v, key)),
        _ => false,
    }
}
