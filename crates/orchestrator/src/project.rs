// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! A project: the task repository a researcher works in, with the few
//! settings nothing else holds, read from its `splinter.yaml`
//! (`splinter.project/v1`).
//!
//! The file names the run roots where run directories are discovered, the
//! state root and the job attempt root to pin (job records live in the state
//! root, and a container's home directory does not outlive the container),
//! and a default `splinter.bindings/v1` file. Every path is relative to the
//! project directory, or absolute. A repository without the file is a
//! project too: its directory is its one run root, and nothing is pinned.
//!
//! The project is the layer between the built-in defaults and the command
//! line: a flag given explicitly wins over the file
//! (`Config::apply_project` is called before the flags are applied).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The file a project's settings are read from, in its directory.
pub const PROJECT_FILE: &str = "splinter.yaml";

/// The schema a project file states.
pub const PROJECT_SCHEMA: &str = "splinter.project/v1";

/// The document a project without a file starts from: the schema alone,
/// which pins nothing.
pub const PROJECT_STARTER: &str = "schema: splinter.project/v1\n";

/// One setting a project file may make, besides its `schema`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectField {
    /// Its name in the file.
    pub name: &'static str,
    /// Whether it is a list of paths (else one path).
    pub list: bool,
    /// What it means.
    pub about: &'static str,
}

/// Every setting a project file may make, in the order a form shows them.
pub const PROJECT_FIELDS: &[ProjectField] = &[
    ProjectField {
        name: "runs",
        list: true,
        about: "the roots run directories are discovered under (default: the project directory)",
    },
    ProjectField {
        name: "state",
        list: false,
        about: "the state root the project pins (job records, releases, the experience store)",
    },
    ProjectField {
        name: "job_attempt_root",
        list: false,
        about: "where job attempts keep their files (a container's home does not outlive it)",
    },
    ProjectField {
        name: "bindings",
        list: false,
        about: "the default splinter.bindings/v1 file of a run started in the project",
    },
];

/// Why a project file is refused.
#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    /// The file exists but cannot be read.
    #[error("{}: {source}", path.display())]
    Unreadable {
        /// The file.
        path: PathBuf,
        /// What failed.
        source: std::io::Error,
    },
    /// The file is not a valid `splinter.project/v1` document.
    #[error("{}: {message}", path.display())]
    Invalid {
        /// The file.
        path: PathBuf,
        /// What is wrong, naming the field.
        message: String,
    },
}

/// The file as written; every field but `schema` is optional, and an unknown
/// field is refused.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectFile {
    /// Checked by [`problems`] before the file is read.
    #[serde(rename = "schema")]
    _schema: serde::de::IgnoredAny,
    #[serde(default)]
    runs: Option<Vec<PathBuf>>,
    #[serde(default)]
    state: Option<PathBuf>,
    #[serde(default)]
    job_attempt_root: Option<PathBuf>,
    #[serde(default)]
    bindings: Option<PathBuf>,
}

/// A project with every path resolved against its directory. Serialized
/// (`run_roots` for [`Self::runs`]) wherever a reader shows the project as
/// resolved; a setting the project does not make is absent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Project {
    /// The project directory (the task repository).
    pub dir: PathBuf,
    /// The project file, when the directory holds one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<PathBuf>,
    /// The roots run directories are discovered under: the project directory
    /// when the file names none.
    #[serde(rename = "run_roots")]
    pub runs: Vec<PathBuf>,
    /// The state root the project pins, when it pins one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<PathBuf>,
    /// The job attempt root the project pins, when it pins one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_attempt_root: Option<PathBuf>,
    /// The default `splinter.bindings/v1` file of a run started in the
    /// project, when it names one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bindings: Option<PathBuf>,
}

impl Project {
    /// The project of the directory `dir`: its [`PROJECT_FILE`] when it holds
    /// one, else a project that pins nothing and whose run root is `dir`.
    ///
    /// # Errors
    /// The file exists and cannot be read or is invalid.
    pub fn load(dir: &Path) -> Result<Project, ProjectError> {
        let path = dir.join(PROJECT_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => Project::parse(dir, &path, &text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Project::bare(dir)),
            Err(source) => Err(ProjectError::Unreadable { path, source }),
        }
    }

    /// The project of a directory without a project file.
    #[must_use]
    pub fn bare(dir: &Path) -> Project {
        Project {
            dir: dir.to_path_buf(),
            file: None,
            runs: vec![dir.to_path_buf()],
            state: None,
            job_attempt_root: None,
            bindings: None,
        }
    }

    /// The project the file `path` of the directory `dir` describes with
    /// `text`.
    ///
    /// # Errors
    /// The text is not a valid `splinter.project/v1` document.
    pub fn parse(dir: &Path, path: &Path, text: &str) -> Result<Project, ProjectError> {
        let invalid = |message: String| ProjectError::Invalid {
            path: path.to_path_buf(),
            message,
        };
        let found = problems(text);
        if !found.is_empty() {
            return Err(invalid(found.join("; ")));
        }
        let file: ProjectFile = serde_yaml::from_str(text).map_err(|e| invalid(e.to_string()))?;
        let runs = match file.runs {
            None => vec![dir.to_path_buf()],
            Some(runs) => runs.into_iter().map(|root| dir.join(root)).collect(),
        };
        Ok(Project {
            dir: dir.to_path_buf(),
            file: Some(path.to_path_buf()),
            runs,
            state: file.state.map(|p| dir.join(p)),
            job_attempt_root: file.job_attempt_root.map(|p| dir.join(p)),
            bindings: file.bindings.map(|p| dir.join(p)),
        })
    }

    /// Writes `text` as the project file of the directory `dir` once it is
    /// a valid `splinter.project/v1` document: whole or not at all (a
    /// temporary sibling synced, renamed into place, the directory synced),
    /// so a reader never sees a torn file. The project it describes.
    ///
    /// # Errors
    /// Every problem of the document ([`problems`]), or why the file could
    /// not be written; nothing is written then.
    pub fn save(dir: &Path, text: &str) -> Result<Project, Vec<String>> {
        let found = problems(text);
        if !found.is_empty() {
            return Err(found);
        }
        let path = dir.join(PROJECT_FILE);
        let project = Project::parse(dir, &path, text).map_err(|e| vec![e.to_string()])?;
        splinter_store::factory::write_atomic(&path, text.as_bytes())
            .map_err(|e| vec![format!("{}: {e}", path.display())])?;
        Ok(project)
    }
}

/// Every problem of `text` as a `splinter.project/v1` document, each naming
/// the setting it concerns; empty when the document is valid. A document
/// that is no YAML mapping has that one problem.
#[must_use]
pub fn problems(text: &str) -> Vec<String> {
    use serde_yaml::Value;
    let doc: Value = match serde_yaml::from_str(text) {
        Ok(doc) => doc,
        Err(e) => return vec![format!("the document does not parse as YAML: {e}")],
    };
    let Some(settings) = doc.as_mapping() else {
        return vec!["the document is not a mapping of settings".into()];
    };
    let mut found = Vec::new();
    match settings.get("schema") {
        Some(Value::String(schema)) if schema == PROJECT_SCHEMA => {}
        None => found.push(format!("schema is missing; it is {PROJECT_SCHEMA}")),
        Some(other) => found.push(format!(
            "schema is {}, not {PROJECT_SCHEMA}",
            serde_json::to_string(other).unwrap_or_default()
        )),
    }
    let path = |name: &str, value: &Value| match value {
        Value::Null => None,
        Value::String(p) if p.is_empty() => Some(format!("{name} names an empty path")),
        Value::String(_) => None,
        _ => Some(format!("{name} is not a path")),
    };
    for (key, value) in settings {
        let name = key.as_str().unwrap_or_default();
        if name == "schema" {
            continue;
        }
        match PROJECT_FIELDS.iter().find(|f| f.name == name) {
            None => found.push(format!(
                "unknown field {} (the settings are schema, {})",
                serde_json::to_string(key)
                    .unwrap_or_default()
                    .trim_matches('"'),
                PROJECT_FIELDS
                    .iter()
                    .map(|f| f.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
            Some(field) if field.list => match value {
                Value::Null => {}
                Value::Sequence(items) if items.is_empty() => found.push(format!(
                    "{name} names no run root (leave it out to discover runs in the project \
                     directory)"
                )),
                Value::Sequence(items) => found.extend(
                    items
                        .iter()
                        .enumerate()
                        .filter_map(|(i, item)| path(&format!("{name}[{i}]"), item)),
                ),
                _ => found.push(format!("{name} is not a list of paths")),
            },
            Some(_) => found.extend(path(name, value)),
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Project, ProjectError> {
        Project::parse(
            Path::new("/work/bench"),
            Path::new("/work/bench/splinter.yaml"),
            text,
        )
    }

    #[test]
    fn every_path_is_resolved_against_the_project_directory() {
        let project = parse(
            "schema: splinter.project/v1\nruns: [runs, /scratch/runs]\nstate: .state\n\
             job_attempt_root: .state/jobs\nbindings: bindings/default.yaml\n",
        )
        .unwrap();
        assert_eq!(
            project.runs,
            [
                PathBuf::from("/work/bench/runs"),
                PathBuf::from("/scratch/runs")
            ]
        );
        assert_eq!(project.state, Some(PathBuf::from("/work/bench/.state")));
        assert_eq!(
            project.job_attempt_root,
            Some(PathBuf::from("/work/bench/.state/jobs"))
        );
        assert_eq!(
            project.bindings,
            Some(PathBuf::from("/work/bench/bindings/default.yaml"))
        );

        let bare = parse("schema: splinter.project/v1\n").unwrap();
        assert_eq!(bare.runs, [PathBuf::from("/work/bench")]);
        assert_eq!((bare.state, bare.bindings), (None, None));
    }

    #[test]
    fn a_file_of_another_schema_an_unknown_field_or_no_run_root_is_refused() {
        for (text, named) in [
            ("schema: splinter.bindings/v1\n", "splinter.project/v1"),
            ("schema: splinter.project/v1\nmodels: {}\n", "models"),
            ("schema: splinter.project/v1\nruns: []\n", "runs"),
            ("schema: splinter.project/v1\nstate: ''\n", "state"),
            ("runs: [runs]\n", "schema"),
        ] {
            let error = parse(text).unwrap_err().to_string();
            assert!(
                error.contains(named) && error.contains("splinter.yaml"),
                "{text:?}: {error}"
            );
        }
    }

    #[test]
    fn every_problem_of_a_document_is_named_at_once() {
        let found = problems(
            "schema: splinter.bindings/v1\nruns: [runs, '']\nstate: 3\nmodels: {}\nbindings: ''\n",
        );
        for named in [
            "schema",
            "runs[1] names an empty path",
            "state is not a path",
            "unknown field models",
            "bindings names an empty path",
        ] {
            assert!(
                found.iter().any(|p| p.contains(named)),
                "{named} in {found:?}"
            );
        }
        assert_eq!(found.len(), 5, "{found:?}");
        assert!(problems(PROJECT_STARTER).is_empty());
        assert_eq!(problems("- a\n- b\n").len(), 1);
        assert_eq!(problems("schema: [\n").len(), 1);
    }

    #[test]
    fn a_document_is_saved_whole_only_when_valid() {
        let dir = tempfile::tempdir().unwrap();
        let refused = Project::save(dir.path(), "schema: splinter.project/v1\nruns: []\n");
        assert!(refused.unwrap_err()[0].contains("runs"));
        assert!(!dir.path().join(PROJECT_FILE).exists(), "nothing written");
        let text = "schema: splinter.project/v1\nstate: .state\n";
        let saved = Project::save(dir.path(), text).unwrap();
        assert_eq!(saved.state, Some(dir.path().join(".state")));
        assert_eq!(
            std::fs::read_to_string(dir.path().join(PROJECT_FILE)).unwrap(),
            text
        );
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .filter(|n| n != PROJECT_FILE)
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    #[test]
    fn a_directory_without_the_file_is_its_own_run_root_and_pins_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            Project::load(dir.path()).unwrap(),
            Project::bare(dir.path())
        );
        std::fs::write(
            dir.path().join(PROJECT_FILE),
            "schema: splinter.project/v1\nstate: .state\n",
        )
        .unwrap();
        let project = Project::load(dir.path()).unwrap();
        assert_eq!(project.state, Some(dir.path().join(".state")));
        assert_eq!(project.file, Some(dir.path().join(PROJECT_FILE)));
    }

    #[test]
    fn a_project_pins_what_it_names_over_the_defaults_and_nothing_else() {
        let home = PathBuf::from("home");
        let mut config = crate::config::Config::from_vars(|_| None, &home);
        let defaults = (config.state_root.clone(), config.jobs.attempt_root.clone());
        let bare = Project::bare(Path::new("/work/bench"));
        config.apply_project(&bare);
        assert_eq!(
            (config.state_root.clone(), config.jobs.attempt_root.clone()),
            defaults
        );
        let pinned = Project {
            state: Some(PathBuf::from("/work/bench/.state")),
            job_attempt_root: Some(PathBuf::from("/work/bench/.jobs")),
            ..bare
        };
        config.apply_project(&pinned);
        assert_eq!(
            config.state_root,
            splinter_store::StateRoot::new("/work/bench/.state")
        );
        assert_eq!(
            config.jobs.attempt_root,
            Some(PathBuf::from("/work/bench/.jobs"))
        );
    }
}
