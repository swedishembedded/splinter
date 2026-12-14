// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements operator tools where a definition people
// edit is one value shown as a form and as its YAML, checked as it is typed,
// for its clients. If your team needs expertise in operator interfaces for
// machine-learning pipelines, you can procure our services by sending an
// email to info@swedishembedded.com.

//! A YAML document a person edits, as a form beside its text: the
//! project's configuration (`splinter.yaml`) and the definitions the
//! workbench writes.
//!
//! The document is the one value: a field shows what the document holds at
//! its key path and editing a field rewrites the document, while the text
//! can be typed directly (cut, copy, paste, undo and redo as in the run
//! form). Every edit raises the form's generation and is checked by the
//! SDK operation that owns the document; a check of an older edit is
//! dropped, and the document is saved only when the check of the current
//! edit found no problem.

use serde_yaml::{Mapping, Value as Yaml};

use crate::editor::TextEditor;
use crate::value::Slot;

/// Which document a form edits; the SDK operation that owns it reads,
/// checks and saves it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DocumentKind {
    /// The project's configuration, `splinter.yaml` (`splinter.project/v1`).
    ProjectConfig,
    /// A new task of the project (`splinter.task/v1`), by the reference
    /// typed so far: `ID`, or `COLLECTION:ID` with the collection's file.
    NewTask(String),
    /// A task written as one file, revised.
    Task {
        /// Its collection's file, relative to the project.
        collection: String,
        /// Its id there.
        id: String,
        /// Its manifest, relative to the project.
        manifest: String,
    },
    /// A run of chosen tasks (`splinter tasks run`), its request as a
    /// document: the tasks, the agent, the model, the environment, the
    /// attempts.
    TaskRun {
        /// The tasks it was opened on, as `COLLECTION:ID`.
        tasks: Vec<String>,
    },
}

impl DocumentKind {
    /// What the form is titled.
    #[must_use]
    pub fn title(&self) -> String {
        match self {
            DocumentKind::ProjectConfig => "Project configuration".into(),
            DocumentKind::NewTask(_) => "New task".into(),
            DocumentKind::Task { id, .. } => format!("Task {id}, a new revision"),
            DocumentKind::TaskRun { tasks } => match tasks.as_slice() {
                [one] => format!("Run {one}"),
                many => format!("Run {} tasks", many.len()),
            },
        }
    }

    /// What saving it does, on the form's button.
    #[must_use]
    pub fn submit(&self) -> &'static str {
        match self {
            DocumentKind::ProjectConfig => "Save it, whole or not at all (Enter)",
            DocumentKind::NewTask(_) => "Write it as a new task of its collection (Enter)",
            DocumentKind::Task { .. } => "Write it as the task's new revision (Enter)",
            DocumentKind::TaskRun { .. } => "Start it as a detached job and go to the run (Enter)",
        }
    }

    /// The command line that does what saving does, for a session that may
    /// not save.
    #[must_use]
    pub fn command(&self) -> String {
        match self {
            DocumentKind::ProjectConfig => "edit splinter.yaml".into(),
            DocumentKind::NewTask(_) => "`splinter tasks new ID --spec FILE` writes a task".into(),
            DocumentKind::Task { manifest, .. } => format!("edit {manifest}"),
            DocumentKind::TaskRun { .. } => {
                "`splinter tasks run TASK... --agent PROFILE --detach` starts it".into()
            }
        }
    }

    /// Whether the form takes a name above its fields (a new task's id).
    #[must_use]
    pub fn named(&self) -> bool {
        matches!(self, DocumentKind::NewTask(_))
    }
}

/// One field of the form: where the document holds it, and what it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocField {
    /// Its key path in the document.
    pub path: Vec<String>,
    /// What type of value it takes, in words.
    pub type_name: String,
    /// What it means.
    pub about: String,
    /// Whether a typed value is read as YAML (a list, a number), else taken
    /// as text whatever it looks like.
    pub yaml: bool,
}

impl DocField {
    /// A field at `path`.
    #[must_use]
    pub fn new(path: &[&str], type_name: &str, about: &str, yaml: bool) -> Self {
        Self {
            path: path.iter().map(|p| (*p).to_owned()).collect(),
            type_name: type_name.to_owned(),
            about: about.to_owned(),
            yaml,
        }
    }

    /// Its key path, dotted.
    #[must_use]
    pub fn name(&self) -> String {
        self.path.join(".")
    }
}

/// The part of the form keys go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocFocus {
    /// The name, for a form that takes one.
    Name,
    /// The fields.
    Fields,
    /// The document, as text.
    Document,
    /// The button that saves it.
    Submit,
}

impl DocFocus {
    /// The parts in the order Tab visits them.
    pub const ORDER: [DocFocus; 4] = [
        DocFocus::Name,
        DocFocus::Fields,
        DocFocus::Document,
        DocFocus::Submit,
    ];

    /// The part `by` steps further, wrapping; the name only when `named`.
    #[must_use]
    pub fn step(self, by: isize, named: bool) -> Self {
        let order: Vec<DocFocus> = Self::ORDER
            .into_iter()
            .filter(|f| named || *f != DocFocus::Name)
            .collect();
        let at = order.iter().position(|f| *f == self).unwrap_or(0) as isize;
        order[(at + by).rem_euclid(order.len() as isize) as usize]
    }
}

/// What the last check of the document said.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DocCheck {
    /// Not checked yet, or being checked.
    #[default]
    Pending,
    /// Every problem the owning operation reports.
    Problems(Vec<String>),
    /// Valid: what saving it makes, resolved, in lines.
    Valid(Vec<String>),
}

/// A document being edited.
#[derive(Clone, Debug, PartialEq)]
pub struct DocumentForm {
    /// Which document.
    pub kind: DocumentKind,
    /// Where it is read from and saved to, in words.
    pub origin: String,
    /// The name typed, for a form that takes one.
    pub name: String,
    /// Its fields, once read.
    pub fields: Slot<Vec<DocField>>,
    /// The selected field, by index.
    pub field: usize,
    /// The value being typed into the selected field.
    pub editing: Option<String>,
    /// The document, as it is edited.
    pub editor: TextEditor,
    /// Where keys go.
    pub focus: DocFocus,
    /// Raised by every edit; a check names the one it checked.
    pub generation: u64,
    /// The last check of the current generation.
    pub check: DocCheck,
}

impl DocumentForm {
    /// A form for `kind`, its document still being read.
    #[must_use]
    pub fn new(kind: DocumentKind) -> Self {
        let focus = if kind.named() {
            DocFocus::Name
        } else {
            DocFocus::Fields
        };
        Self {
            kind,
            origin: String::new(),
            name: String::new(),
            fields: Slot::Pending,
            field: 0,
            editing: None,
            editor: TextEditor::default(),
            focus,
            generation: 0,
            check: DocCheck::Pending,
        }
    }

    /// The document as one text.
    #[must_use]
    pub fn text(&self) -> String {
        self.editor.text()
    }

    /// The selected field.
    #[must_use]
    pub fn selected_field(&self) -> Option<&DocField> {
        self.fields.value()?.get(self.field)
    }

    /// Marks the document changed: a new generation, not checked yet.
    pub fn touch(&mut self) -> u64 {
        self.generation += 1;
        self.check = DocCheck::Pending;
        self.generation
    }

    /// What the document holds at `field`'s path, as YAML on one line.
    #[must_use]
    pub fn value_of(&self, field: &DocField) -> Option<String> {
        value_at(&self.text(), &field.path)
    }

    /// Sets `field` to `text` (empty removes it) in the document, which is
    /// written anew.
    ///
    /// # Errors
    /// The document or the value does not parse.
    pub fn bind(&mut self, field: &DocField, text: &str) -> Result<(), String> {
        let written = set_at(&self.text(), &field.path, text, field.yaml)?;
        self.editor.replace(&written);
        Ok(())
    }
}

/// What `text` holds at `path`, as YAML on one line (text as it is).
#[must_use]
pub fn value_at(text: &str, path: &[String]) -> Option<String> {
    let doc: Yaml = serde_yaml::from_str(text).ok()?;
    let mut value = &doc;
    for key in path {
        value = value.as_mapping()?.get(key.as_str())?;
    }
    Some(one_line(value))
}

/// `text` with `path` set to `value` (read as YAML when `yaml`, else as
/// text; empty removes it, and a mapping left empty goes with it).
///
/// # Errors
/// The document does not parse or is no mapping, a key on the way holds no
/// mapping, or the value does not parse.
pub fn set_at(text: &str, path: &[String], value: &str, yaml: bool) -> Result<String, String> {
    let mut doc: Yaml = if text.trim().is_empty() {
        Yaml::Mapping(Mapping::new())
    } else {
        serde_yaml::from_str(text).map_err(|e| format!("the document does not parse: {e}"))?
    };
    let value = value.trim();
    let new = if value.is_empty() {
        None
    } else if yaml {
        Some(
            serde_yaml::from_str(value)
                .map_err(|e| format!("{}: {value:?} is not YAML: {e}", path.join(".")))?,
        )
    } else {
        Some(Yaml::String(value.to_owned()))
    };
    set(&mut doc, path, new)?;
    serde_yaml::to_string(&doc).map_err(|e| e.to_string())
}

fn set(doc: &mut Yaml, path: &[String], value: Option<Yaml>) -> Result<(), String> {
    let map = doc
        .as_mapping_mut()
        .ok_or("the document is not a mapping")?;
    let Some((key, rest)) = path.split_first() else {
        return Ok(());
    };
    if rest.is_empty() {
        match value {
            Some(value) => {
                map.insert(key.as_str().into(), value);
            }
            None => {
                map.remove(key.as_str());
            }
        }
        return Ok(());
    }
    if value.is_none() && !map.contains_key(key.as_str()) {
        return Ok(());
    }
    let inner = map
        .entry(key.as_str().into())
        .or_insert_with(|| Yaml::Mapping(Mapping::new()));
    if !inner.is_mapping() {
        return Err(format!("{key} is not a mapping"));
    }
    set(inner, rest, value)?;
    if inner.as_mapping().is_some_and(Mapping::is_empty) {
        map.remove(key.as_str());
    }
    Ok(())
}

/// `value` as YAML on one line.
fn one_line(value: &Yaml) -> String {
    match value {
        Yaml::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nested_path_is_set_and_removed_and_read_back() {
        let path = ["agent".to_owned(), "timeout".to_owned()];
        let text = set_at("name: a\n", &path, "30", true).unwrap();
        assert_eq!(value_at(&text, &path).as_deref(), Some("30"));
        let text = set_at(&text, &path, "", true).unwrap();
        assert_eq!(text, "name: a\n");
        assert!(set_at("name: a\n", &["name".into(), "x".into()], "1", true).is_err());
        assert!(set_at("name: [\n", &path, "1", true).is_err());
        let text = set_at("", &["runs".into()], "[a, b]", true).unwrap();
        assert_eq!(
            value_at(&text, &["runs".into()]).as_deref(),
            Some("[\"a\",\"b\"]")
        );
        let text = set_at("", &["state".into()], "123", false).unwrap();
        assert_eq!(text, "state: '123'\n");
    }
}
