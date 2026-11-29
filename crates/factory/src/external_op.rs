// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data factories that run a team's own tools
// as reproducible, sandboxed pipeline steps, for its clients. If your team
// needs expertise in turning scripts into reliable pipeline operations, you
// can procure our services by sending an email to info@swedishembedded.com.

//! External operators (`splinter.operator/v1`): a task repository's own
//! programs as operations of its recipes.
//!
//! A repository declares one in `operators/NAME.yaml`: its ports, a JSON
//! Schema of its parameters, the command that runs it and the code it is
//! made of (`code`, repository paths, pinned: a change to them is a change
//! of every product it made). The controller runs the command in the process
//! sandbox with the request it is given (`--request FILE`, a
//! `splinter.operator-request/1` naming its parameters, its inputs and the
//! directory it writes into): it reads its inputs, the request, its own file
//! and its code (what its identity pins, so a cached product never depends on
//! a repository file whose change would not invalidate it) and, for a `./`
//! program outside its code, that program's top directory (the machine's
//! environment, as a virtualenv, unpinned like a program on PATH); it writes
//! only its output directory, and reaches the network only when it declares
//! `network: true`. It exits 0 having written its
//! product, 3 to reject its input (the reason on its last line of standard
//! output), anything else when it failed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::digest::{digest_of, Digest};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    OperationDescriptor, Port, Reproducibility, OPERATION_SCHEMA,
};
use splinter_sandbox::{CommandCall, Limits, ProcessSandbox, Sandbox};

use crate::execute::{Call, Execute, Outcome};
use crate::grants::{Grant, Grants};
use crate::registry::{OperationSpec, Registry};
use crate::tree::code_digest;

/// The schema of an operator file.
pub const OPERATOR_SCHEMA: &str = "splinter.operator/v1";
/// The schema of the request an operator is given.
pub const REQUEST_SCHEMA: &str = "splinter.operator-request/1";
/// Where a repository keeps its operators.
pub const OPERATORS_DIR: &str = "operators";
/// The exit code of an operator that rejects its input.
pub const REJECTED: i32 = 3;
/// The operator SDK Splinter puts on the import path of every operator it
/// runs (`import splinter_operator`), so a Python operator needs nothing
/// installed and always speaks this build's protocol.
pub const SDK: &str = include_str!("../sdk/splinter_operator.py");
/// The SDK's module file name.
const SDK_FILE: &str = "splinter_operator.py";

fn hour() -> u64 {
    3600
}

fn first_revision() -> u32 {
    1
}

fn no_parameters() -> Value {
    json!({ "type": "object", "additionalProperties": false })
}

fn deterministic() -> Reproducibility {
    Reproducibility::Deterministic
}

/// An operator file as written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperatorFile {
    /// Always [`OPERATOR_SCHEMA`].
    pub schema: String,
    /// Its name (dotted plain names).
    pub name: String,
    /// Its revision: raise it when what it computes changes (1 unless
    /// given).
    #[serde(default = "first_revision")]
    pub revision: u32,
    /// What it does, in a line.
    pub summary: String,
    /// Its input ports.
    #[serde(default)]
    pub inputs: Vec<Port>,
    /// Its one output port.
    pub output: Port,
    /// The JSON Schema of its parameters; none taken unless given.
    #[serde(default = "no_parameters")]
    pub parameters: Value,
    /// Whether the same request computes the same product; deterministic
    /// unless given.
    #[serde(default = "deterministic")]
    pub reproducibility: Reproducibility,
    /// The program and its arguments; a program written `./PATH` is the
    /// repository's.
    pub command: Vec<String>,
    /// The repository paths it is made of, pinned.
    pub code: Vec<String>,
    /// Whether it reaches the network (a machine grants it).
    #[serde(default)]
    pub network: bool,
    /// The variables of the controller's environment it is given, by name
    /// (a machine grants each).
    #[serde(default)]
    pub env: Vec<String>,
    /// The longest one run may take, in seconds.
    #[serde(default = "hour")]
    pub timeout_seconds: u64,
    /// What one run may use beyond the sandbox's defaults.
    #[serde(default)]
    pub resources: Resources,
}

/// The resources one run of an operator may use, where the sandbox's
/// defaults are too few (a compiler, a simulator). Each bound is the
/// sandbox's default when not given.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    /// The address space of each of its processes, in MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<u64>,
    /// The largest file one of its processes may write, in MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_size_mib: Option<u64>,
    /// The processes and threads it may run at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processes: Option<u64>,
}

/// The largest bound an operator may declare: 1 TiB, a million processes.
const MAX_MIB: u64 = 1024 * 1024;
const MAX_PROCESSES: u64 = 1_000_000;

impl Resources {
    fn check(&self) -> Result<(), String> {
        for (name, value, max) in [
            ("memory_mib", self.memory_mib, MAX_MIB),
            ("file_size_mib", self.file_size_mib, MAX_MIB),
            ("processes", self.processes, MAX_PROCESSES),
        ] {
            if let Some(value) = value {
                if value == 0 || value > max {
                    return Err(format!("resources.{name} is {value}, not 1 to {max}"));
                }
            }
        }
        Ok(())
    }

    /// `limits` with every declared bound in place of the default.
    fn apply(&self, mut limits: Limits) -> Limits {
        const MIB: u64 = 1024 * 1024;
        if let Some(mib) = self.memory_mib {
            limits.memory_bytes = mib * MIB;
        }
        if let Some(mib) = self.file_size_mib {
            limits.file_size_bytes = mib * MIB;
        }
        if let Some(processes) = self.processes {
            limits.max_processes = Some(processes);
        }
        limits
    }
}

/// An operator of a repository, ready to run.
pub struct External {
    file: OperatorFile,
    repository: PathBuf,
    /// The repository paths it may read: its own file and its code (what its
    /// identity pins), and the directory of a `./` program outside its code
    /// (the machine's environment, as a virtualenv).
    pinned_paths: Vec<PathBuf>,
    /// The directories of its pinned files, which it may list but not read:
    /// a program finds the files it pins by name (an interpreter importing
    /// one module of a package lists the package), and a file beside them
    /// stays unread, so pinning a few files of a directory is enough.
    listable: Vec<PathBuf>,
    /// What this machine grants it.
    grant: Grant,
    /// The digest of the operator file and its code.
    code: Digest,
    validator: jsonschema::Validator,
}

impl External {
    /// The operator file at `relative` in `repository`, checked, with its
    /// code pinned.
    ///
    /// # Errors
    /// It cannot be read, is not an operator file, or names code that is
    /// not there.
    pub fn load(repository: &Path, relative: &str, grants: &Grants) -> Result<Self, String> {
        Self::load_granted(repository, relative, grants).map_err(|refusal| match refusal {
            Refusal::Invalid(why) | Refusal::Ungranted { why, .. } => why,
        })
    }

    /// As [`Self::load`], telling an operator the machine does not grant what it needs from one that is broken.
    fn load_granted(repository: &Path, relative: &str, grants: &Grants) -> Result<Self, Refusal> {
        let path = repository.join(relative);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Refusal::Invalid(format!("{relative}: {e}")))?;
        let file: OperatorFile = serde_yaml::from_str(&text)
            .map_err(|e| Refusal::Invalid(format!("{relative}: {e}")))?;
        if file.schema != OPERATOR_SCHEMA {
            return Err(Refusal::Invalid(format!(
                "{relative}: not a {OPERATOR_SCHEMA} file"
            )));
        }
        if file.command.is_empty() {
            return Err(Refusal::Invalid(format!("{relative}: names no command")));
        }
        file.resources
            .check()
            .map_err(|e| Refusal::Invalid(format!("{relative}: {e}")))?;
        let validator = jsonschema::validator_for(&file.parameters).map_err(|e| {
            Refusal::Invalid(format!("{relative}: parameters are not a JSON Schema: {e}"))
        })?;
        let mut pinned = vec![(
            relative.to_owned(),
            splinter_core::digest::Digest::of(text.as_bytes()),
        )];
        // A `./` program outside its code is the machine's (a virtualenv
        // the repository keeps, like a program on PATH): readable whole,
        // never pinned.
        let environment = file.command[0].strip_prefix("./").and_then(|program| {
            let covered = file.code.iter().any(|code| {
                let code = code.trim_end_matches('/');
                program == code || program.starts_with(&format!("{code}/"))
            });
            let top = program
                .split('/')
                .next()
                .filter(|top| !top.is_empty() && *top != "..")?;
            (!covered).then(|| repository.join(top))
        });
        for code in &file.code {
            if code.starts_with('/') || code.split('/').any(|p| p == "..") {
                return Err(Refusal::Invalid(format!(
                    "{relative}: code {code:?} leaves the repository"
                )));
            }
            let digest = code_digest(&repository.join(code))
                .map_err(|e| Refusal::Invalid(format!("{relative}: code {code}: {e}")))?;
            pinned.push((code.clone(), digest));
        }
        let grant = grants.of(&file.name);
        let mut ungranted: Vec<String> = file
            .env
            .iter()
            .filter(|v| !grant.env.contains(v))
            .map(|v| format!("variable {v}"))
            .collect();
        if file.network && !grant.network {
            ungranted.push("the network".into());
        }
        if !ungranted.is_empty() {
            return Err(Refusal::Ungranted {
                name: file.name.clone(),
                why: format!(
                    "{relative}: {} needs {}, which this machine does not grant it (see `splinter config`, the operators section)",
                    file.name,
                    ungranted.join(", ")
                ),
            });
        }
        let pinned_paths: Vec<PathBuf> = pinned
            .iter()
            .map(|(path, _)| repository.join(path))
            .chain(environment)
            .collect();
        let mut listable: Vec<PathBuf> = pinned_paths
            .iter()
            .filter(|path| path.is_file())
            .filter_map(|path| path.parent().map(Path::to_path_buf))
            .collect();
        listable.sort();
        listable.dedup();
        let external = Self {
            code: digest_of(&(pinned, &grant)),
            file,
            repository: repository.to_path_buf(),
            pinned_paths,
            listable,
            grant,
            validator,
        };
        let problems = external.descriptor().problems();
        if problems.is_empty() {
            Ok(external)
        } else {
            Err(Refusal::Invalid(format!(
                "{relative}: {}",
                problems.join("; ")
            )))
        }
    }

    /// The digest of the operator file and its code, as the lock pins it.
    #[must_use]
    pub fn code(&self) -> &Digest {
        &self.code
    }

    /// The operator's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.file.name
    }

    fn program(&self) -> String {
        match self.file.command[0].strip_prefix("./") {
            Some(own) => self.repository.join(own).to_string_lossy().into_owned(),
            None => self.file.command[0].clone(),
        }
    }
}

/// Why an operator file was not loaded.
enum Refusal {
    /// It needs what this machine does not grant it. That matters only to a
    /// recipe that uses it, so it is withheld from the registry, not an error.
    Ungranted { name: String, why: String },
    /// It is not a usable operator file.
    Invalid(String),
}

/// Every operator of the repository at `repository` (`operators/*.yaml`),
/// added to `registry`. One this machine does not grant what it needs is
/// withheld: a recipe that uses it is refused with that reason, and a recipe
/// that does not is not affected by it.
///
/// # Errors
/// Every operator file that cannot be loaded, each with why.
pub fn with_operators(
    registry: Registry,
    repository: &Path,
    grants: &Grants,
) -> Result<Registry, Vec<String>> {
    let dir = repository.join(OPERATORS_DIR);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Ok(registry);
    };
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".yaml"))
        .collect();
    names.sort();
    let (mut registry, mut problems) = (registry, Vec::new());
    for name in names {
        match External::load_granted(repository, &format!("{OPERATORS_DIR}/{name}"), grants) {
            Ok(external) if registry.get(external.name()).is_some() => problems.push(format!(
                "{OPERATORS_DIR}/{name}: {} is an operation already",
                external.name()
            )),
            Ok(external) => registry = registry.with(external),
            Err(Refusal::Ungranted { name, why }) => registry = registry.withholding(name, why),
            Err(Refusal::Invalid(why)) => problems.push(why),
        }
    }
    if problems.is_empty() {
        Ok(registry)
    } else {
        Err(problems)
    }
}

impl OperationSpec for External {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: self.file.name.clone(),
            revision: self.file.revision,
            summary: self.file.summary.clone(),
            inputs: self.file.inputs.clone(),
            outputs: vec![self.file.output.clone()],
            parameters: self.file.parameters.clone(),
            reproducibility: self.file.reproducibility,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, params: &Value) -> Result<(), String> {
        // A parameter the schema does not declare is named, with those it
        // does, before the validator words it as its own schema logic.
        let declared = self
            .file
            .parameters
            .get("properties")
            .and_then(Value::as_object);
        let closed = self.file.parameters.get("additionalProperties") == Some(&Value::Bool(false));
        if let (true, Some(given)) = (closed, params.as_object()) {
            let unknown: Vec<&String> = given
                .keys()
                .filter(|k| declared.is_none_or(|d| !d.contains_key(*k)))
                .collect();
            if !unknown.is_empty() {
                let takes: Vec<&String> = declared.into_iter().flat_map(|d| d.keys()).collect();
                return Err(format!(
                    "{} takes no parameter {}; it takes: {}",
                    self.file.name,
                    unknown
                        .iter()
                        .map(|k| k.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    if takes.is_empty() {
                        "none".to_owned()
                    } else {
                        takes
                            .iter()
                            .map(|k| k.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                ));
            }
        }
        let problems: Vec<String> = self
            .validator
            .iter_errors(params)
            .map(|e| format!("{}: {e}", e.instance_path()))
            .collect();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("; "))
        }
    }

    fn pinned(&self) -> Option<(String, Digest)> {
        Some((format!("operator:{}", self.file.name), self.code.clone()))
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for External {
    fn implementation(&self) -> String {
        format!(
            "external {}@{} {} sdk {}",
            self.file.name,
            self.file.revision,
            self.code,
            Digest::of(SDK.as_bytes())
        )
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let work = tempfile::tempdir().map_err(|e| e.to_string())?;
        let request_dir = work.path().join("request");
        std::fs::create_dir(&request_dir).map_err(|e| e.to_string())?;
        let request = request_dir.join("request.json");
        let body = json!({
            "schema": REQUEST_SCHEMA,
            "operator": self.file.name,
            "params": call.params,
            "inputs": call.inputs,
            "out": call.out,
            "repository": self.repository,
        });
        std::fs::write(&request, body.to_string()).map_err(|e| e.to_string())?;
        // The SDK beside the request, which the operator may read.
        let sdk = request_dir.join("sdk");
        std::fs::create_dir(&sdk).map_err(|e| e.to_string())?;
        std::fs::write(sdk.join(SDK_FILE), SDK).map_err(|e| e.to_string())?;
        let readable: Vec<PathBuf> = call
            .inputs
            .values()
            .flatten()
            .cloned()
            .chain([request_dir])
            .chain(self.pinned_paths.iter().cloned())
            .chain(self.grant.read.iter().cloned())
            .collect();
        let mut variables: BTreeMap<String, String> = self
            .file
            .env
            .iter()
            .filter_map(|name| Some((name.clone(), (call.variables?)(name)?)))
            .collect();
        variables.insert("PYTHONPATH".into(), sdk.to_string_lossy().into_owned());

        let limits = self.file.resources.apply(Limits {
            wall_time_ms: self.file.timeout_seconds.saturating_mul(1000),
            cpu_seconds: self.file.timeout_seconds,
            ..Limits::default()
        });
        let sandbox = ProcessSandbox::new(work.path().join("calls"), BTreeMap::new(), &[], limits)
            .granted_env(variables)
            .read_write(self.grant.write.clone())
            .read_only(readable)
            .listable(self.listable.clone())
            .allow_network(self.file.network);
        let mut argv = vec![self.program()];
        argv.extend(self.file.command[1..].iter().cloned());
        argv.push("--request".into());
        argv.push(request.to_string_lossy().into_owned());
        let ran = sandbox
            .run_command(&call.out, &CommandCall { argv, stdin: None })
            .map_err(|e| format!("{}: {e}", self.file.name))?;
        match ran.exit_code {
            Some(0) => Ok(Outcome::Produced),
            Some(REJECTED) => Ok(Outcome::Rejected(
                ran.stdout.lines().last().unwrap_or("rejected").to_owned(),
            )),
            code => {
                let tail: String = ran
                    .stderr
                    .lines()
                    .rev()
                    .take(8)
                    .collect::<Vec<_>>()
                    .join(" | ");
                Err(format!("{} ended with {code:?}: {tail}", self.file.name))
            }
        }
    }
}
