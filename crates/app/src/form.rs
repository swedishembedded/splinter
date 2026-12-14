// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment launchers where a form and the
// file it writes are one value, checked as they are typed, for its clients.
// If your team needs expertise in operator interfaces for machine-learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The form a run is started (or forked) from: a recipe, the fields it
//! leaves to its runner, and the `splinter.bindings/v1` document that binds
//! them, side by side.
//!
//! The document is the one value: a field shows what the document binds and
//! editing a field rewrites the document, while the document can be edited
//! as text directly. Every edit raises the form's generation and is checked
//! as `splinter validate` checks it; a check of an older edit is dropped.

use serde_yaml::{Mapping, Value as Yaml};
pub use splinter_sdk::factory::binding_form::{BindingField, FieldKind};
use splinter_sdk::factory::plan::ExpandedStage;

use crate::control::RecipeEntry;
use crate::model::RunId;
use crate::value::Slot;

/// What the form starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// A new run.
    New,
    /// A fork of this run, reusing its products.
    Fork(RunId),
}

/// The part of the form keys go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormFocus {
    /// The recipe list.
    Recipe,
    /// The fields.
    Fields,
    /// The bindings document, as text.
    Document,
    /// The new run's directory.
    Out,
    /// Whether the bindings are written into the project.
    Save,
    /// The button that starts the run.
    Start,
}

impl FormFocus {
    /// The parts in the order Tab visits them.
    pub const ORDER: [FormFocus; 6] = [
        FormFocus::Recipe,
        FormFocus::Fields,
        FormFocus::Document,
        FormFocus::Out,
        FormFocus::Save,
        FormFocus::Start,
    ];

    /// The part `by` steps further, wrapping.
    #[must_use]
    pub fn step(self, by: isize) -> Self {
        let at = Self::ORDER.iter().position(|f| *f == self).unwrap_or(0) as isize;
        let len = Self::ORDER.len() as isize;
        Self::ORDER[(at + by).rem_euclid(len) as usize]
    }
}

/// What the last check of the document said.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Check {
    /// Not checked yet, or being checked.
    #[default]
    Pending,
    /// Every problem `validate` reports.
    Problems(Vec<String>),
    /// Valid: every stage the run computes.
    Valid(Vec<ExpandedStage>),
}

/// The new-run form.
#[derive(Clone, Debug, PartialEq)]
pub struct RunForm {
    /// What it starts.
    pub purpose: Purpose,
    /// The recipes to choose from.
    pub recipes: Slot<Vec<RecipeEntry>>,
    /// The chosen recipe, by index.
    pub recipe: usize,
    /// What the chosen recipe leaves to its runner.
    pub fields: Slot<Vec<BindingField>>,
    /// The selected field, by index.
    pub field: usize,
    /// The value being typed into the selected field.
    pub editing: Option<String>,
    /// The bindings document, by line.
    pub document: Vec<String>,
    /// The cursor in the document: line and character.
    pub cursor: (usize, usize),
    /// The new run's directory, relative to the project.
    pub out: String,
    /// Whether the directory was typed (it no longer follows the recipe).
    pub out_typed: bool,
    /// Whether the bindings are written into the project before the run
    /// starts.
    pub save: bool,
    /// Where keys go.
    pub focus: FormFocus,
    /// Raised by every edit; a check names the one it checked.
    pub generation: u64,
    /// The last check of the current generation.
    pub check: Check,
}

impl RunForm {
    /// An empty form for `purpose`, its run to go to `out`.
    #[must_use]
    pub fn new(purpose: Purpose, out: String) -> Self {
        Self {
            purpose,
            recipes: Slot::Pending,
            recipe: 0,
            fields: Slot::Pending,
            field: 0,
            editing: None,
            document: Vec::new(),
            cursor: (0, 0),
            out,
            out_typed: false,
            save: false,
            focus: FormFocus::Recipe,
            generation: 0,
            check: Check::Pending,
        }
    }

    /// The chosen recipe.
    #[must_use]
    pub fn chosen(&self) -> Option<&RecipeEntry> {
        self.recipes.value()?.get(self.recipe)
    }

    /// The document as one text.
    #[must_use]
    pub fn text(&self) -> String {
        let mut text = self.document.join("\n");
        text.push('\n');
        text
    }

    /// Replaces the document with `text`, the cursor at its start.
    pub fn set_text(&mut self, text: &str) {
        self.document = text.lines().map(str::to_owned).collect();
        if self.document.is_empty() {
            self.document.push(String::new());
        }
        self.cursor = (0, 0);
    }

    /// Where the bindings are written when they are kept:
    /// `bindings/<recipe file stem>.yaml`.
    #[must_use]
    pub fn save_path(&self) -> Option<String> {
        let recipe = self.chosen()?;
        let stem = recipe
            .path
            .rsplit('/')
            .next()
            .unwrap_or(&recipe.path)
            .trim_end_matches(".yaml")
            .trim_end_matches(".yml")
            .replace([':', '@'], "-");
        Some(format!("bindings/{stem}.yaml"))
    }

    /// Marks the document changed: a new generation, not checked yet.
    pub fn touch(&mut self) -> u64 {
        self.generation += 1;
        self.check = Check::Pending;
        self.generation
    }

    /// The document parsed as a mapping (empty when it does not parse).
    fn parsed(&self) -> Mapping {
        serde_yaml::from_str::<Yaml>(&self.text())
            .ok()
            .and_then(|v| v.as_mapping().cloned())
            .unwrap_or_default()
    }

    /// What the document binds `field` to, written as YAML on one line.
    #[must_use]
    pub fn value_of(&self, field: &BindingField) -> Option<String> {
        let doc = self.parsed();
        let value = doc
            .get(field.kind.section())?
            .as_mapping()?
            .get(field.name.as_str())?
            .clone();
        Some(one_line(&value))
    }

    /// Binds `field` to `text` (read as YAML; empty unbinds it) in the
    /// document, which is written anew.
    ///
    /// # Errors
    /// The document or the value does not parse.
    pub fn bind(&mut self, field: &BindingField, text: &str) -> Result<(), String> {
        let mut doc: Yaml = serde_yaml::from_str(&self.text())
            .map_err(|e| format!("the bindings document does not parse: {e}"))?;
        let doc = doc
            .as_mapping_mut()
            .ok_or("the bindings document is not a mapping")?;
        let section = doc
            .entry(field.kind.section().into())
            .or_insert_with(|| Yaml::Mapping(Mapping::new()));
        let section = section
            .as_mapping_mut()
            .ok_or_else(|| format!("{} is not a mapping", field.kind.section()))?;
        let text = text.trim();
        if text.is_empty() {
            section.remove(field.name.as_str());
        } else {
            let value = match field.kind {
                // A path or a model reference is text, whatever it looks like.
                FieldKind::Input | FieldKind::Model => Yaml::String(text.to_owned()),
                FieldKind::Param => serde_yaml::from_str(text)
                    .map_err(|e| format!("{}: {text:?} is not YAML: {e}", field.name))?,
            };
            section.insert(field.name.as_str().into(), value);
        }
        if section.is_empty() {
            doc.remove(field.kind.section());
        }
        let written = serde_yaml::to_string(&doc).map_err(|e| e.to_string())?;
        let cursor = self.cursor;
        self.set_text(&written);
        self.cursor = cursor;
        self.clamp();
        Ok(())
    }

    fn clamp(&mut self) {
        if self.document.is_empty() {
            self.document.push(String::new());
        }
        self.cursor.0 = self.cursor.0.min(self.document.len() - 1);
        let len = self.document[self.cursor.0].chars().count();
        self.cursor.1 = self.cursor.1.min(len);
    }

    fn byte_at(&self) -> usize {
        let line = &self.document[self.cursor.0];
        line.char_indices()
            .nth(self.cursor.1)
            .map_or(line.len(), |(i, _)| i)
    }

    /// Types `c` at the cursor.
    pub fn insert(&mut self, c: char) {
        self.clamp();
        let at = self.byte_at();
        self.document[self.cursor.0].insert(at, c);
        self.cursor.1 += 1;
    }

    /// Breaks the line at the cursor, keeping its indentation.
    pub fn newline(&mut self) {
        self.clamp();
        let at = self.byte_at();
        let line = &mut self.document[self.cursor.0];
        let rest = line.split_off(at);
        let indent: String = line.chars().take_while(|c| *c == ' ').collect();
        let width = indent.chars().count();
        self.document
            .insert(self.cursor.0 + 1, format!("{indent}{rest}"));
        self.cursor = (self.cursor.0 + 1, width);
    }

    /// Deletes the character before the cursor, joining lines at a line's
    /// start.
    pub fn backspace(&mut self) {
        self.clamp();
        if self.cursor.1 > 0 {
            self.cursor.1 -= 1;
            let at = self.byte_at();
            self.document[self.cursor.0].remove(at);
        } else if self.cursor.0 > 0 {
            let line = self.document.remove(self.cursor.0);
            self.cursor.0 -= 1;
            self.cursor.1 = self.document[self.cursor.0].chars().count();
            self.document[self.cursor.0].push_str(&line);
        }
    }

    /// Moves the cursor by `lines` and `chars`, staying in the document.
    pub fn move_cursor(&mut self, lines: isize, chars: isize) {
        self.clamp();
        let line = (self.cursor.0 as isize + lines).clamp(0, self.document.len() as isize - 1);
        self.cursor.0 = line as usize;
        let len = self.document[self.cursor.0].chars().count() as isize;
        self.cursor.1 = (self.cursor.1 as isize + chars).clamp(0, len) as usize;
    }
}

/// What `field` is when nothing binds it, on one line (text as it is).
#[must_use]
pub fn default_of(field: &BindingField) -> Option<String> {
    match field.default.as_ref()? {
        serde_json::Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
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

    fn field(kind: FieldKind, name: &str) -> BindingField {
        BindingField {
            kind,
            name: name.into(),
            type_name: "integer".into(),
            default: None,
            required: true,
            description: None,
            allowed: Vec::new(),
            used_by: Vec::new(),
        }
    }

    #[test]
    fn a_field_edits_the_document_and_the_document_is_what_a_field_shows() {
        let mut form = RunForm::new(Purpose::New, "runs/a".into());
        form.set_text("schema: splinter.bindings/v1\n");
        let attempts = field(FieldKind::Param, "attempts");
        let docs = field(FieldKind::Input, "docs");
        form.bind(&attempts, "3").unwrap();
        form.bind(&docs, "/archive/a").unwrap();
        assert_eq!(form.value_of(&attempts).as_deref(), Some("3"));
        assert_eq!(form.value_of(&docs).as_deref(), Some("/archive/a"));
        assert!(form.text().contains("attempts: 3"), "{}", form.text());
        form.bind(&attempts, "").unwrap();
        assert_eq!(form.value_of(&attempts), None);
        assert!(!form.text().contains("params"), "{}", form.text());
        assert!(form.bind(&attempts, "[").is_err());

        // Typed as text, the field reads it.
        form.set_text("schema: splinter.bindings/v1");
        form.cursor = (0, form.document[0].len());
        form.newline();
        for c in "params: { attempts: 9 }".chars() {
            form.insert(c);
        }
        assert_eq!(form.value_of(&attempts).as_deref(), Some("9"));
        form.backspace();
        form.backspace();
        assert_eq!(form.value_of(&attempts), None, "{}", form.text());
    }
}
