// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements executable practice tasks for AI agents that
// a domain expert writes in one file, for its clients. If your team needs
// expertise in verifiable task design for agent training, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Task manifests (`splinter.task/v1`): a task written as one file.
//!
//! ```yaml
//! schema: splinter.task/v1
//! environment: environments/vim/environment.yaml
//! instruction: Remove the duplicate lines of names.txt, keeping the first of each.
//! initial:
//!   files: { names.txt: "Alice\nBob\nAlice\n" }
//! expected:
//!   files: { names.txt: "Alice\nBob\n" }
//! family: deduplication
//! tools:                     # beside the environment's
//!   - { name: lookup, command: python3, args: [/usr/local/lib/lookup.py] }
//! ```
//!
//! A collection's root may hold manifests (`*.yaml` files naming this
//! schema) beside Harbor task directories; a manifest's id is its path
//! without `.yaml`, its split the first segment. Pinning compiles it into the
//! Harbor task every worker runs, so a task's digest is the digest of what
//! runs: `instruction.md`; `task.toml` (name, family and metadata, limits, the
//! environment's tools and the task's own as MCP servers); `environment/` (the environment's
//! Dockerfile with the initial files copied to its workspace, the files its
//! build context lists, and `workspace/`); `tests/` (the verifier); and
//! `solution/solve.sh` when a reference solution is given.
//!
//! Verification is the files verifier unless the manifest names a command:
//! the workspace the agent leaves must hold exactly the expected files, byte
//! for byte, no more and no fewer. A command verifier runs the manifest's
//! `verify.command` from a copy of its `verify.directory`, and writes the
//! reward itself (`/logs/verifier/reward.txt`). Either runs after the agent,
//! from files the agent never saw.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::environment::{Environment, Tool};

/// The schema every task manifest names.
pub const TASK_SCHEMA: &str = "splinter.task/v1";

/// The longest a manifest file may be; a task is small by design.
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;

/// A task manifest as written.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TaskManifest {
    /// Always [`TASK_SCHEMA`].
    pub schema: String,
    /// The task's name; its id when not given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The environment file it runs in, relative to the task repository.
    pub environment: String,
    /// What the agent is asked, as it is shown.
    pub instruction: String,
    /// The workspace the agent starts in.
    #[serde(default, skip_serializing_if = "Files::is_empty")]
    pub initial: Files,
    /// The workspace a solution leaves, for the files verifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<Files>,
    /// How the result is verified; the files verifier when not given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<Verify>,
    /// A reference solution, a shell script run in the workspace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solution: Option<Solution>,
    /// The family it is grouped and split by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// Tools the agent is offered at this task beside its environment's:
    /// MCP servers over stdio, started from the image.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
    /// Further metadata, kept in `task.toml` (any value but null).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
    /// How long the agent and the verifier may take.
    #[serde(default, skip_serializing_if = "Limits::is_default")]
    pub limits: Limits,
}

impl TaskManifest {
    /// A task asking `instruction` in the environment file `environment`,
    /// with nothing else stated: every other field is its default, and a
    /// verifier (`expected` or `verify`) is still to be given.
    #[must_use]
    pub fn new(environment: impl Into<String>, instruction: impl Into<String>) -> Self {
        Self {
            schema: TASK_SCHEMA.into(),
            name: None,
            environment: environment.into(),
            instruction: instruction.into(),
            initial: Files::default(),
            expected: None,
            verify: None,
            solution: None,
            family: None,
            tools: Vec::new(),
            metadata: BTreeMap::new(),
            limits: Limits::default(),
        }
    }
}

/// Files by their path in the workspace.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Files {
    /// Each file's text, by its path relative to the workspace.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
}

impl Files {
    /// Whether it names no file.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

/// How a task's result is verified: exactly one of `files` and `command`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Verify {
    /// The workspace must hold the expected files, compared so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<FilesComparison>,
    /// A command, run from the verifier's directory, writes the reward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<CommandVerifier>,
}

/// A verifier that is a command of the task's own.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CommandVerifier {
    /// The shell command.
    pub run: String,
    /// A directory, relative to the manifest, copied into `tests/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directory: Option<String>,
    /// Files written into `tests/`, by path: a program that writes tasks
    /// keeps a task's check in its one file.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, String>,
}

/// How the files verifier compares.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FilesComparison {
    /// Byte for byte, every file, no more and no fewer.
    Exact,
}

/// A reference solution.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Solution {
    /// The shell commands, run in the workspace; a script that begins with
    /// `#!` is the whole `solve.sh`, as written.
    pub script: String,
}

/// Time limits.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// The agent's, in seconds.
    #[serde(default = "agent_seconds")]
    pub agent_seconds: u32,
    /// The verifier's, in seconds.
    #[serde(default = "verifier_seconds")]
    pub verifier_seconds: u32,
}

impl Limits {
    /// Whether both are the defaults.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            agent_seconds: agent_seconds(),
            verifier_seconds: verifier_seconds(),
        }
    }
}

fn agent_seconds() -> u32 {
    600
}

fn verifier_seconds() -> u32 {
    60
}

/// The files verifier: the workspace against `expected/`, byte for byte.
/// The workspace and the log directory are overridable so the script can be
/// checked outside a sandbox.
const FILES_TEST_SH: &str = r#"#!/bin/sh
# Generated by Splinter from a task manifest: the workspace must hold exactly the expected files.
logs="${SPLINTER_LOGS:-/logs}/verifier"
expected="$(cd "$(dirname "$0")" && pwd)/expected"
mkdir -p "$logs"
cd "${SPLINTER_WORKSPACE:-@WORKSPACE@}" || { echo 0 > "$logs/reward.txt"; echo "no workspace" > "$logs/reason.txt"; exit 0; }
if diff -rq --no-dereference --exclude=.git "$expected" . > "$logs/reason.txt" 2>&1; then
    echo 1 > "$logs/reward.txt"
else
    echo 0 > "$logs/reward.txt"
fi
"#;

/// Whether `path` is a task manifest: a `.yaml` file (YAML, or JSON, which
/// is YAML too) whose `schema` is [`TASK_SCHEMA`].
#[must_use]
pub fn is_manifest(path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()) != Some("yaml") || !path.is_file() {
        return false;
    }
    std::fs::metadata(path).is_ok_and(|m| m.len() <= MAX_MANIFEST_BYTES)
        && std::fs::read_to_string(path)
            .ok()
            .and_then(|text| serde_yaml::from_str::<serde_yaml::Value>(&text).ok())
            .is_some_and(|value| {
                value.get("schema").and_then(serde_yaml::Value::as_str) == Some(TASK_SCHEMA)
            })
}

/// The manifest at `path`, read and checked.
///
/// # Errors
/// Too large, not its shape, or a problem with what it names (every one).
pub fn read(path: &Path) -> Result<TaskManifest, String> {
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_MANIFEST_BYTES {
        return Err(format!(
            "{size} bytes, more than a task may be ({MAX_MANIFEST_BYTES})"
        ));
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    parse(&text)
}

/// The manifest `text`, read and checked: what [`read`] checks of a file.
///
/// # Errors
/// Not its shape, or a problem with what it names (every one).
pub fn parse(text: &str) -> Result<TaskManifest, String> {
    let manifest: TaskManifest = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
    check(manifest)
}

/// `manifest` when every field holds: the problems with it otherwise, all
/// of them.
///
/// # Errors
/// Each problem ([`problems`]), joined.
pub fn check(manifest: TaskManifest) -> Result<TaskManifest, String> {
    let found = problems(&manifest);
    if found.is_empty() {
        Ok(manifest)
    } else {
        Err(found.join("; "))
    }
}

/// Every problem with the fields of `manifest`, each its own line; empty
/// when every field holds.
#[must_use]
pub fn problems(manifest: &TaskManifest) -> Vec<String> {
    let mut problems = Vec::new();
    if manifest.schema != TASK_SCHEMA {
        problems.push(format!(
            "schema is {:?}; expected {TASK_SCHEMA}",
            manifest.schema
        ));
    }
    if manifest.instruction.trim().is_empty() {
        problems.push("the instruction is empty".into());
    }
    for name in manifest
        .initial
        .files
        .keys()
        .chain(manifest.expected.iter().flat_map(|e| e.files.keys()))
    {
        if !workspace_path(name) {
            problems.push(format!("{name:?} is not a plain path inside the workspace"));
        }
    }
    let command = manifest.verify.as_ref().and_then(|v| v.command.as_ref());
    if manifest
        .verify
        .as_ref()
        .is_some_and(|v| v.files.is_some() == v.command.is_some())
    {
        problems.push("verify names exactly one of `files` and `command`".into());
    }
    match (command, &manifest.expected) {
        (None, None) => problems.push("the files verifier needs the `expected` files".into()),
        (Some(_), Some(_)) => {
            problems.push("a command verifier decides alone: leave `expected` out".into());
        }
        _ => {}
    }
    if let Some(command) = command {
        if let Some(dir) = &command.directory {
            if !splinter_core::factory::task::plain_relative(dir) {
                problems.push(format!(
                    "verify.command.directory {dir:?} is not a plain relative path"
                ));
            }
        }
        for name in command.files.keys() {
            if !workspace_path(name) {
                problems.push(format!(
                    "verify.command.files: {name:?} is not a plain path"
                ));
            }
        }
    }
    for (key, value) in &manifest.metadata {
        if let Err(e) = toml::Value::try_from(value) {
            problems.push(format!("metadata {key} cannot be kept in task.toml: {e}"));
        }
    }
    for tool in &manifest.tools {
        if tool.name.trim().is_empty() || tool.command.trim().is_empty() {
            problems.push(format!("tool {:?} needs a name and a command", tool.name));
        }
    }
    problems
}

/// A path a task may write in its workspace: relative, plain, no `..`.
fn workspace_path(name: &str) -> bool {
    splinter_core::factory::task::plain_relative(name)
        && !name
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
}

/// The environment `manifest` names, and the directory it is in.
fn environment_of(
    manifest: &TaskManifest,
    repository: &Path,
) -> Result<(Environment, PathBuf), String> {
    if !splinter_core::factory::task::plain_relative(&manifest.environment) {
        return Err(format!(
            "environment {:?} is not a plain path of the repository",
            manifest.environment
        ));
    }
    let file = repository.join(&manifest.environment);
    let text =
        std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", manifest.environment))?;
    let environment =
        Environment::parse(&text).map_err(|e| format!("{}: {e}", manifest.environment))?;
    if environment.image.is_none() {
        return Err(format!(
            "{} has no `image:`, which a task written as a manifest runs in",
            manifest.environment
        ));
    }
    let dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
    Ok((environment, dir))
}

/// Compile the manifest at `path` (id `id`) into the Harbor task directory
/// `out`, its environment read from `repository`.
///
/// # Errors
/// The manifest or its environment is refused, or a file cannot be written.
pub fn compile(path: &Path, id: &str, repository: &Path, out: &Path) -> Result<(), String> {
    let manifest = read(path)?;
    compile_manifest(
        &manifest,
        path.parent().unwrap_or(Path::new(".")),
        id,
        repository,
        out,
    )
}

/// Compile `manifest` (id `id`; a verifier directory it names is relative to
/// `base`) into the Harbor task directory `out`, its environment read from
/// `repository`.
///
/// # Errors
/// Its environment is refused, or a file cannot be written.
pub fn compile_manifest(
    manifest: &TaskManifest,
    base: &Path,
    id: &str,
    repository: &Path,
    out: &Path,
) -> Result<(), String> {
    let (environment, environment_dir) = environment_of(manifest, repository)?;
    let Some(image) = &environment.image else {
        return Err("the environment has no image".into());
    };
    let write = |relative: &str, text: &str| -> Result<(), String> {
        let file = out.join(relative);
        if let Some(parent) = file.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))
    };
    let dockerfile = std::fs::read_to_string(environment_dir.join(&image.dockerfile))
        .map_err(|e| format!("{}: {e}", image.dockerfile))?;
    // A pinned task keeps files, not empty directories: a task that starts
    // from nothing copies no workspace, and WORKDIR makes it.
    let copy = if manifest.initial.files.is_empty() {
        String::new()
    } else {
        format!("COPY workspace/ {}/\n", image.workspace)
    };
    write(
        "environment/Dockerfile",
        &format!(
            "{}\n# Added by Splinter: the task's initial files.\n{copy}WORKDIR {}\n",
            dockerfile.trim_end(),
            image.workspace
        ),
    )?;
    for name in &image.context {
        let source = environment_dir.join(name);
        let text = std::fs::read(&source).map_err(|e| format!("{name}: {e}"))?;
        let file = out.join("environment").join(name);
        if let Some(parent) = file.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
        // A program the image runs keeps its executable bit, which COPY carries.
        let mode = std::fs::metadata(&source).map_err(|e| format!("{name}: {e}"))?;
        if std::os::unix::fs::PermissionsExt::mode(&mode.permissions()) & 0o111 != 0 {
            executable(&file)?;
        }
    }
    std::fs::create_dir_all(out.join("environment/workspace")).map_err(|e| e.to_string())?;
    for (name, text) in &manifest.initial.files {
        write(&format!("environment/workspace/{name}"), text)?;
    }
    write(
        "instruction.md",
        &format!("{}\n", manifest.instruction.trim_end()),
    )?;
    write("task.toml", &task_toml(manifest, id, &environment))?;
    match manifest.verify.as_ref().and_then(|v| v.command.as_ref()) {
        Some(command) => {
            if let Some(dir) = &command.directory {
                crate::tree::copy_input(&base.join(dir), &out.join("tests"))
                    .map_err(|e| format!("verify.command.directory {dir}: {e}"))?;
            }
            for (name, text) in &command.files {
                write(&format!("tests/{name}"), text)?;
            }
            write(
                "tests/test.sh",
                &format!(
                    "#!/bin/sh\n# Generated by Splinter from a task manifest.\ncd \"$(dirname \"$0\")\" && {}\n",
                    command.run
                ),
            )?;
        }
        None => {
            std::fs::create_dir_all(out.join("tests/expected")).map_err(|e| e.to_string())?;
            for (name, text) in manifest.expected.iter().flat_map(|e| &e.files) {
                write(&format!("tests/expected/{name}"), text)?;
            }
            write(
                "tests/test.sh",
                &FILES_TEST_SH.replace("@WORKSPACE@", &image.workspace),
            )?;
        }
    }
    executable(&out.join("tests/test.sh"))?;
    if let Some(solution) = &manifest.solution {
        let script = if solution.script.starts_with("#!") {
            solution.script.clone()
        } else {
            format!(
                "#!/bin/sh\nset -e\ncd {}\n{}\n",
                image.workspace,
                solution.script.trim_end()
            )
        };
        write("solution/solve.sh", &script)?;
        executable(&out.join("solution/solve.sh"))?;
    }
    Ok(())
}

fn executable(file: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o755))
        .map_err(|e| format!("{}: {e}", file.display()))
}

/// The Harbor `task.toml` of a manifest, written by the TOML serializer.
fn task_toml(manifest: &TaskManifest, id: &str, environment: &Environment) -> String {
    use toml::{Table, Value as Toml};
    let table = |entries: Vec<(&str, Toml)>| -> Toml {
        Toml::Table(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
        )
    };
    let mut metadata = Table::new();
    if let Some(family) = &manifest.family {
        metadata.insert("family".into(), Toml::String(family.clone()));
    }
    for (key, value) in &manifest.metadata {
        if let Ok(value) = Toml::try_from(value) {
            metadata.insert(key.clone(), value);
        }
    }
    let servers: Vec<Toml> = environment
        .tools
        .iter()
        .chain(&manifest.tools)
        .map(|tool| {
            table(vec![
                ("name", Toml::String(tool.name.clone())),
                ("transport", Toml::String("stdio".into())),
                ("command", Toml::String(tool.command.clone())),
                (
                    "args",
                    Toml::Array(tool.args.iter().cloned().map(Toml::String).collect()),
                ),
            ])
        })
        .collect();
    let mut environment_table = vec![("os", Toml::String("linux".into()))];
    if !servers.is_empty() {
        environment_table.push(("mcp_servers", Toml::Array(servers)));
    }
    let name = manifest.name.clone().unwrap_or_else(|| id.to_owned());
    let document = table(vec![
        ("schema_version", Toml::String("1.4".into())),
        ("artifacts", Toml::Array(Vec::new())),
        (
            "task",
            table(vec![
                ("name", Toml::String(name)),
                ("authors", Toml::Array(Vec::new())),
                ("keywords", Toml::Array(Vec::new())),
            ]),
        ),
        ("metadata", Toml::Table(metadata)),
        (
            "verifier",
            table(vec![(
                "timeout_sec",
                Toml::Float(f64::from(manifest.limits.verifier_seconds)),
            )]),
        ),
        (
            "agent",
            table(vec![(
                "timeout_sec",
                Toml::Float(f64::from(manifest.limits.agent_seconds)),
            )]),
        ),
        ("environment", table(environment_table)),
    ]);
    toml::to_string(&document).unwrap_or_default()
}
