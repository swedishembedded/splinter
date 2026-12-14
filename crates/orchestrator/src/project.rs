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
    schema: String,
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
        let file: ProjectFile = serde_yaml::from_str(text).map_err(|e| invalid(e.to_string()))?;
        if file.schema != PROJECT_SCHEMA {
            return Err(invalid(format!(
                "schema is {:?}, not {PROJECT_SCHEMA}",
                file.schema
            )));
        }
        let resolve = |field: &str, path: PathBuf| -> Result<PathBuf, ProjectError> {
            if path.as_os_str().is_empty() {
                return Err(invalid(format!("{field} names an empty path")));
            }
            Ok(dir.join(path))
        };
        let runs = match file.runs {
            None => vec![dir.to_path_buf()],
            Some(runs) if runs.is_empty() => return Err(invalid(
                "runs names no run root (leave it out to discover runs in the project directory)"
                    .into(),
            )),
            Some(runs) => runs
                .into_iter()
                .map(|root| resolve("runs", root))
                .collect::<Result<Vec<_>, _>>()?,
        };
        Ok(Project {
            dir: dir.to_path_buf(),
            file: Some(path.to_path_buf()),
            runs,
            state: file.state.map(|p| resolve("state", p)).transpose()?,
            job_attempt_root: file
                .job_attempt_root
                .map(|p| resolve("job_attempt_root", p))
                .transpose()?,
            bindings: file.bindings.map(|p| resolve("bindings", p)).transpose()?,
        })
    }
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
