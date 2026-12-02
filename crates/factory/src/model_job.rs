// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories that train and measure
// any kind of model - language, detection, recognition - through one recipe
// language, for its clients. If your team needs expertise in model-agnostic
// training pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `model.fit` and `model.assess`: one action of a served model run as a job
//! through the run's trainer, for every model that trains and measures itself
//! (a detector, a text recognizer, any model brain serves with its own
//! `train`, `finetune` or `eval` action) rather than through `brain/train`'s
//! language-model objectives.
//!
//! The stage names the served model, its action and the action's params
//! (`with`), exactly as the model's capability declares them. A string in
//! `with` may name a product of the stage by `{port}` (the path of the first
//! product bound to that input port, `{port.i}` the `i`-th from 0) and the product being written by
//! `{out}`; any other `{name}` is an error, so a typo never reaches the
//! engine. Those are paths on this machine, so a trainer whose servers are not
//! all local is refused when the params name one. A param the model takes as
//! a digest of the servers' artifact store (`dataset_digest`) is named in
//! `artifacts` by the product it publishes; what the job publishes back (a
//! checkpoint) is fetched into the product by digest. The product holds
//! `job.json` (the model, the action, the params as sent and the action's
//! outputs) and whatever the action writes under `{out}`: `model.fit`'s is a
//! `model` (a checkpoint), `model.assess`'s an `evaluation`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};

use crate::execute::{Call, Execute, Outcome};
use crate::registry::OperationSpec;

/// `model.fit`.
pub const MODEL_FIT: &str = "model.fit";
/// `model.assess`.
pub const MODEL_ASSESS: &str = "model.assess";
/// The record of the job in its product.
pub const JOB_FILE: &str = "job.json";

/// A served model's action and its params.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelJobParams {
    /// The served model whose action runs (`brain/textrec`, `brain/yolov8`).
    pub model: String,
    /// The action (`train`, `finetune`, `eval`).
    pub action: String,
    /// The action's params as the model declares them; `{port}` and `{out}`
    /// inside a string name paths (see the module documentation).
    #[serde(default)]
    pub with: Map<String, Value>,
    /// Params set to the digest of a file the stage publishes to the
    /// servers' artifact store: `{param: "{port}"}` publishes the product
    /// bound to `port` when it holds exactly one file, `{port}/name` a file
    /// inside it.
    #[serde(default)]
    pub artifacts: BTreeMap<String, String>,
}

/// Which of the two operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelJob {
    /// Trains: `data` (files, many, optional: a vision dataset shard is
    /// files until ports carry a schema) and `start` (a model, optional) in,
    /// a `model` out.
    Fit,
    /// Measures: `candidate` (a model), `companion` (a second model the
    /// action reads beside it, as a detector beside a recognizer; optional)
    /// and `data` (files, many, optional) in, an `evaluation` out.
    Assess,
}

fn port(name: &str, kind: ArtifactKind, many: bool, optional: bool) -> Port {
    Port {
        name: name.into(),
        kind,
        many,
        optional,
    }
}

fn params(value: &Value) -> Result<ModelJobParams, String> {
    let p: ModelJobParams = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    if p.model.trim().is_empty() || p.action.trim().is_empty() {
        return Err("model and action name a served model's action".into());
    }
    Ok(p)
}

/// The `{name}` tokens of `text`.
fn tokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            break;
        };
        out.push(&rest[open + 1..open + close]);
        rest = &rest[open + close + 1..];
    }
    out
}

/// What `{name}` may name: each port's first product as `{port}`, its
/// `i`-th as `{port.i}` (from 0), and the product being written as `{out}`.
pub fn port_paths(
    inputs: &BTreeMap<String, Vec<PathBuf>>,
    out: &std::path::Path,
) -> BTreeMap<String, PathBuf> {
    let mut paths = BTreeMap::new();
    for (port, products) in inputs {
        if let Some(first) = products.first() {
            paths.insert(port.clone(), first.clone());
        }
        for (i, p) in products.iter().enumerate() {
            paths.insert(format!("{port}.{i}"), p.clone());
        }
    }
    paths.insert("out".into(), out.to_path_buf());
    paths
}

/// `with` with every `{port}` and `{out}` replaced by its path; whether any
/// was; an unknown name is an error.
pub fn resolve_paths(
    with: &Map<String, Value>,
    paths: &BTreeMap<String, PathBuf>,
) -> Result<(Map<String, Value>, bool), String> {
    let mut named = false;
    let mut resolve = |text: &str| -> Result<String, String> {
        let mut out = text.to_string();
        for token in tokens(text) {
            let path = paths.get(token).ok_or_else(|| {
                format!("{{{token}}} in {text:?} names no input of the stage nor {{out}}; it may name {}", paths.keys().map(|k| format!("{{{k}}}")).collect::<Vec<_>>().join(", "))
            })?;
            out = out.replace(&format!("{{{token}}}"), &path.to_string_lossy());
            named = true;
        }
        Ok(out)
    };
    fn walk(v: &Value, f: &mut dyn FnMut(&str) -> Result<String, String>) -> Result<Value, String> {
        Ok(match v {
            Value::String(s) => Value::String(f(s)?),
            Value::Array(a) => {
                Value::Array(a.iter().map(|x| walk(x, f)).collect::<Result<_, _>>()?)
            }
            Value::Object(o) => Value::Object(
                o.iter()
                    .map(|(k, x)| Ok((k.clone(), walk(x, f)?)))
                    .collect::<Result<_, String>>()?,
            ),
            other => other.clone(),
        })
    }
    let resolved = with
        .iter()
        .map(|(k, v)| Ok((k.clone(), walk(v, &mut resolve)?)))
        .collect::<Result<Map<_, _>, String>>()?;
    Ok((resolved, named))
}

/// The records in a product directory beside its content: the controller's, and a job's.
const PRODUCT_RECORDS: [&str; 5] = [
    "manifest.json",
    "stage.json",
    splinter_core::factory::items::ITEMS_FILE,
    // A job's records: the stage's own, and the served job's result.
    JOB_FILE,
    splinter_model::served_train::RESULT_FILE,
];

/// Where a product's content is: `files/` for a captured input, else the
/// product itself, beside the controller's records ([`is_record`]).
pub(crate) fn content_dir(product: &std::path::Path) -> PathBuf {
    if product.join("files").is_dir() {
        product.join("files")
    } else {
        product.to_path_buf()
    }
}

/// Whether `relative` (a path inside a product's content directory) is one of
/// the controller's own records rather than content.
pub(crate) fn is_record(relative: &std::path::Path) -> bool {
    PRODUCT_RECORDS
        .iter()
        .any(|r| relative == std::path::Path::new(r))
}

/// `path` when it is a file; when it is a product, its one content file (under
/// `files/` for a captured input, else beside the controller's records);
/// else what it holds.
pub(crate) fn one_file(path: &std::path::Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let content = content_dir(path);
    let mut found = Vec::new();
    let mut dirs = vec![content.clone()];
    while let Some(dir) = dirs.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries.flatten() {
            let p = entry.path();
            let record = dir == content && p.strip_prefix(&content).is_ok_and(is_record);
            if p.is_dir() {
                dirs.push(p);
            } else if p.is_file() && !record {
                found.push(p);
            }
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        n => Err(format!(
            "{n} files under {}{}",
            path.display(),
            found
                .iter()
                .take(4)
                .map(|f| format!(", {}", f.strip_prefix(path).unwrap_or(f).display()))
                .collect::<String>()
        )),
    }
}

impl OperationSpec for ModelJob {
    fn descriptor(&self) -> OperationDescriptor {
        let (name, summary, inputs, output) = match self {
            ModelJob::Fit => (
                MODEL_FIT,
                "train a model through its own served trainer (a detector, a text recognizer, ...)",
                vec![
                    port("data", ArtifactKind::Files, true, true),
                    port("start", ArtifactKind::Model, false, true),
                ],
                port("model", ArtifactKind::Model, false, false),
            ),
            ModelJob::Assess => (
                MODEL_ASSESS,
                "measure a model through its own served evaluation action",
                vec![
                    port("candidate", ArtifactKind::Model, false, false),
                    port("companion", ArtifactKind::Model, false, true),
                    port("data", ArtifactKind::Files, true, true),
                ],
                port("evaluation", ArtifactKind::Evaluation, false, false),
            ),
        };
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: name.into(),
            revision: 1,
            summary: summary.into(),
            inputs,
            outputs: vec![output],
            parameters: serde_json::to_value(schema_for!(ModelJobParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Seeded,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for ModelJob {
    fn implementation(&self) -> String {
        format!("{} 1", self.descriptor().name)
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params(call.params)?;
        let trainer = call.trainer.ok_or_else(|| {
            format!(
                "{} runs a served model's job, and this run has no training engine",
                self.descriptor().name
            )
        })?;
        let paths = port_paths(&call.inputs, &call.out);
        let (with, names_paths) = resolve_paths(&p.with, &paths)?;
        let mut artifacts = Vec::with_capacity(p.artifacts.len());
        for (param, spec) in &p.artifacts {
            let (resolved, _) = resolve_paths(
                &Map::from_iter([(param.clone(), Value::String(spec.clone()))]),
                &paths,
            )?;
            let named = PathBuf::from(resolved[param].as_str().unwrap_or_default());
            match one_file(&named) {
                Ok(file) => artifacts.push((param.clone(), file)),
                Err(found) => return Ok(Outcome::Rejected(format!("artifact {param} = {spec} names no single file (a product that holds exactly one, or a file in it): {found}"))),
            }
        }
        if names_paths && !trainer.is_local() {
            return Ok(Outcome::Rejected(format!(
                "{} {}'s params name paths on this machine, and the trainer's servers are not all on it",
                p.model, p.action
            )));
        }
        let result = call
            .abortable(|_| {
                trainer.run_job(
                    &p.model,
                    &p.action,
                    &with,
                    &artifacts,
                    &call.out,
                    &mut |_| {},
                )
            })
            .map_err(|e| e.to_string())?;
        let record =
            json!({ "model": p.model, "action": p.action, "params": with, "result": result });
        let text = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
        std::fs::write(call.out.join(JOB_FILE), text + "\n").map_err(|e| e.to_string())?;
        Ok(Outcome::Produced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ports_and_out_resolve_inside_strings_and_an_unknown_name_is_refused() {
        let with = json!({"data": "{data}", "save": "{out}/rec.safetensors", "steps": 5, "nested": ["{start}"]}).as_object().unwrap().clone();
        let paths = BTreeMap::from([
            ("data".to_string(), PathBuf::from("/p/d")),
            ("out".to_string(), PathBuf::from("/p/o")),
            ("start".to_string(), PathBuf::from("/p/s")),
        ]);
        let (resolved, named) = resolve_paths(&with, &paths).unwrap();
        assert!(named);
        assert_eq!(resolved["data"], "/p/d");
        assert_eq!(resolved["save"], "/p/o/rec.safetensors");
        assert_eq!(resolved["steps"], 5);
        assert_eq!(resolved["nested"][0], "/p/s");
        let typo = json!({"data": "{dataa}"}).as_object().unwrap().clone();
        assert!(resolve_paths(&typo, &paths)
            .unwrap_err()
            .contains("{dataa}"));
        let plain = json!({"steps": 3}).as_object().unwrap().clone();
        assert!(!resolve_paths(&plain, &paths).unwrap().1);
    }

    /// A served job's product is its fetched files beside the records of the
    /// job (`job.json`, the served job's `result.json`) and the controller's:
    /// a shard packed by a job is that product's one file.
    #[test]
    fn a_job_products_one_file_is_its_fetched_file_not_its_records() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "dataset.vshard",
            JOB_FILE,
            splinter_model::served_train::RESULT_FILE,
            "manifest.json",
            "stage.json",
        ] {
            std::fs::write(dir.path().join(name), "x").unwrap();
        }
        assert_eq!(
            one_file(dir.path()).unwrap(),
            dir.path().join("dataset.vshard")
        );
    }

    #[test]
    fn each_product_of_a_port_is_named_by_its_position() {
        let inputs = BTreeMap::from([(
            "data".to_string(),
            vec![PathBuf::from("/p/a"), PathBuf::from("/p/b")],
        )]);
        let paths = port_paths(&inputs, std::path::Path::new("/p/o"));
        assert_eq!(
            paths["data"],
            PathBuf::from("/p/a"),
            "the port alone is its first product"
        );
        assert_eq!(
            (&paths["data.0"], &paths["data.1"]),
            (&PathBuf::from("/p/a"), &PathBuf::from("/p/b"))
        );
        assert_eq!(paths["out"], PathBuf::from("/p/o"));
        assert!(!paths.contains_key("data.2"));
    }

    #[test]
    fn the_params_name_a_model_and_an_action_and_nothing_else() {
        assert!(params(
            &json!({"model": "brain/textrec", "action": "train", "with": {"steps": 3}})
        )
        .is_ok());
        assert!(params(&json!({"model": "", "action": "train"})).is_err());
        assert!(params(&json!({"model": "m", "action": "a", "extra": 1})).is_err());
    }
}
