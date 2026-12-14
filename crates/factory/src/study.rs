// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements controlled learning experiments whose arms
// and seeds share every product they can, for its clients. If your team
// needs expertise in reproducible model-training studies, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Studies (`splinter.study/v1`): one recipe run once per cell of a matrix.
//!
//! ```yaml
//! schema: splinter.study/v1
//! name: transfer
//! recipe: recipes/arm.yaml
//! matrix:
//!   arm:  { b: {}, c: { per_task: 1 } }
//!   seed: { s1: { seed: 1 }, s2: { seed: 2 } }
//! ```
//!
//! Each axis names its values, and each value the recipe parameters it sets;
//! `cells:` sets further parameters for single cells by name (an extra
//! measurement of some arms), never one an axis sets.
//! The cells are the product of the axes in the order written (`b-s1`,
//! `b-s2`, `c-s1`, `c-s2`); a cell is the recipe with its values as the
//! parameters' defaults and the cell's name appended to the recipe's, so
//! its run is an ordinary run of an ordinary recipe that resumes, forks and
//! reports as any other. Cells share every stage whose identity they share:
//! each is run as a fork of the cells before it, so the material an arm does
//! not change is computed once and is the same pinned product in every arm.

use serde::Deserialize;
use serde_json::{Map, Value};
use serde_yaml::Mapping;

use splinter_core::factory::operation::plain_name;

use crate::bindings::{apply, Bindings};
use crate::recipe::RecipeError;

/// The schema every study names.
pub const STUDY_SCHEMA: &str = "splinter.study/v1";

/// A study as written.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StudyFile {
    schema: String,
    name: String,
    #[serde(default)]
    summary: Option<String>,
    recipe: String,
    matrix: Mapping,
    #[serde(default)]
    cells: Mapping,
    #[serde(default)]
    reuse: Vec<String>,
}

/// One axis: its name and its values, each with the parameters it sets.
#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    /// The axis's name.
    pub name: String,
    /// Its values in the order written: a name and the parameters it sets.
    pub values: Vec<(String, Map<String, Value>)>,
}

/// A parsed study.
#[derive(Clone, Debug, PartialEq)]
pub struct Study {
    /// Its name.
    pub name: String,
    /// What it compares, in a line.
    pub summary: Option<String>,
    /// The recipe each cell runs, relative to the task repository.
    pub recipe: String,
    /// Its axes, in the order written.
    pub axes: Vec<Axis>,
    /// Parameters set for single cells, by cell name, beside their axes'.
    pub cells: Vec<(String, Map<String, Value>)>,
    /// Earlier runs (directories) whose products every cell reuses.
    pub reuse: Vec<String>,
}

/// One cell of a study.
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    /// Its name: its values' names joined by `-`.
    pub name: String,
    /// The parameters it sets.
    pub params: Value,
    /// The study's recipe with those values as its parameters' defaults.
    pub recipe_text: String,
}

impl Study {
    /// `text` as a study.
    ///
    /// # Errors
    /// Not a study, or not its shape.
    pub fn parse(text: &str) -> Result<Self, RecipeError> {
        let refuse = |why: String| RecipeError(vec![why]);
        let file: StudyFile = serde_yaml::from_str(text).map_err(|e| refuse(e.to_string()))?;
        if file.schema != STUDY_SCHEMA {
            return Err(refuse(format!(
                "this is a {} file, not a study ({STUDY_SCHEMA})",
                file.schema
            )));
        }
        let mut problems = Vec::new();
        let mut axes = Vec::new();
        for (axis, values) in &file.matrix {
            let Some(axis) = axis.as_str() else {
                problems.push(format!("axis {axis:?} is not a name"));
                continue;
            };
            let Some(values) = values.as_mapping() else {
                problems.push(format!("axis {axis} does not name its values"));
                continue;
            };
            let mut found = Vec::new();
            for (value, params) in values {
                let name = value.as_str().unwrap_or_default();
                if !plain_name(name) || name.contains('-') {
                    problems.push(format!(
                        "axis {axis}: value {value:?} is not a plain name without a dash"
                    ));
                    continue;
                }
                match serde_json::to_value(params) {
                    Ok(Value::Object(params)) => found.push((name.to_owned(), params)),
                    Ok(Value::Null) => found.push((name.to_owned(), Map::new())),
                    _ => problems.push(format!(
                        "axis {axis}: value {name} does not map parameters to values"
                    )),
                }
            }
            if found.is_empty() {
                problems.push(format!("axis {axis} has no values"));
            }
            axes.push(Axis {
                name: axis.to_owned(),
                values: found,
            });
        }
        if axes.is_empty() {
            problems.push("the study's matrix has no axis".into());
        }
        let mut cells = Vec::new();
        for (cell, params) in &file.cells {
            match (cell.as_str(), serde_json::to_value(params)) {
                (Some(cell), Ok(Value::Object(params))) => cells.push((cell.to_owned(), params)),
                _ => problems.push(format!("cells: {cell:?} does not map parameters to values")),
            }
        }
        if !problems.is_empty() {
            return Err(RecipeError(problems));
        }
        Ok(Self {
            name: file.name,
            summary: file.summary,
            recipe: file.recipe,
            axes,
            cells,
            reuse: file.reuse,
        })
    }

    /// Every cell's name with the value of each axis that makes it, `(axis,
    /// value)`, in the order the axes are written: what a reader of the
    /// study's runs needs without its recipe.
    #[must_use]
    pub fn cell_values(&self) -> Vec<(String, Vec<(String, String)>)> {
        product(&self.axes)
            .iter()
            .map(|combination| {
                let values = combination
                    .iter()
                    .map(|(axis, value, _)| ((*axis).to_owned(), (*value).to_owned()))
                    .collect();
                (name_of(combination), values)
            })
            .collect()
    }

    /// Every cell, in the order the axes are written, its recipe bound by its
    /// own parameters and by `given`, what the invocation binds for every
    /// cell (the inputs and models the recipe leaves open); `load` reads the
    /// recipe by its path in the task repository.
    ///
    /// # Errors
    /// The recipe cannot be read, a cell sets a parameter the recipe does not
    /// have or sets one twice, `given` sets a parameter a cell sets (the
    /// study fixes it), or something the recipe leaves open is not bound;
    /// every problem at once.
    pub fn cells(
        &self,
        load: &dyn Fn(&str) -> Result<String, String>,
        given: &Bindings,
    ) -> Result<Vec<Cell>, RecipeError> {
        let text = load(&self.recipe).map_err(|why| RecipeError(vec![why]))?;
        let mut cells = Vec::new();
        let mut problems = Vec::new();
        let combinations = product(&self.axes);
        for (cell, _) in &self.cells {
            if !combinations.iter().any(|c| &name_of(c) == cell) {
                problems.push(format!("cells: the matrix has no cell {cell}"));
            }
        }
        for combination in combinations {
            let name = name_of(&combination);
            let mut params = Map::new();
            let mut set_by: Map<String, Value> = Map::new();
            for (axis, _, values) in &combination {
                for (param, value) in *values {
                    if let Some(earlier) = set_by.get(param) {
                        problems.push(format!(
                            "cell {name}: parameter {param} is set by axis {} and by axis {axis}",
                            earlier.as_str().unwrap_or_default()
                        ));
                    }
                    set_by.insert(param.clone(), Value::from(*axis));
                    params.insert(param.clone(), value.clone());
                }
            }
            for (param, value) in self
                .cells
                .iter()
                .filter(|(cell, _)| *cell == name)
                .flat_map(|(_, params)| params)
            {
                if let Some(axis) = set_by.get(param) {
                    problems.push(format!(
                        "cell {name}: parameter {param} is set by axis {} and by the cell",
                        axis.as_str().unwrap_or_default()
                    ));
                }
                params.insert(param.clone(), value.clone());
            }
            for param in given.params.keys().filter(|p| params.contains_key(*p)) {
                problems.push(format!(
                    "cell {name}: parameter {param} is the study's to set, not the invocation's"
                ));
            }
            let mut bound = given.clone();
            bound.params.extend(params.clone());
            match apply(&text, &bound).and_then(|bound| named_for_cell(&bound, &name)) {
                Ok(recipe_text) => cells.push(Cell {
                    name,
                    params: Value::Object(params),
                    recipe_text,
                }),
                Err(RecipeError(why)) => {
                    problems.extend(why.into_iter().map(|w| format!("cell {name}: {w}")));
                }
            }
        }
        if problems.is_empty() {
            Ok(cells)
        } else {
            Err(RecipeError(problems))
        }
    }
}

/// One axis's value in a cell: `(axis, value, the parameters it sets)`.
type Choice<'a> = (&'a str, &'a str, &'a Map<String, Value>);

/// A cell's name: its values' names joined by `-`.
fn name_of(combination: &[Choice<'_>]) -> String {
    combination
        .iter()
        .map(|(_, value, _)| *value)
        .collect::<Vec<_>>()
        .join("-")
}

/// Every combination of one value per axis.
fn product(axes: &[Axis]) -> Vec<Vec<Choice<'_>>> {
    let mut combinations: Vec<Vec<Choice<'_>>> = vec![Vec::new()];
    for axis in axes {
        combinations = combinations
            .into_iter()
            .flat_map(|prefix| {
                axis.values.iter().map(move |(value, params)| {
                    let mut next = prefix.clone();
                    next.push((axis.name.as_str(), value.as_str(), params));
                    next
                })
            })
            .collect();
    }
    combinations
}

/// `text` as the recipe of the cell `cell`: its name suffixed `-cell`, and
/// a header saying where it comes from.
fn named_for_cell(text: &str, cell: &str) -> Result<String, RecipeError> {
    let fail = |e: serde_yaml::Error| RecipeError(vec![e.to_string()]);
    let mut recipe: serde_yaml::Value = serde_yaml::from_str(text).map_err(fail)?;
    let name = recipe
        .get("name")
        .and_then(serde_yaml::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    recipe["name"] = serde_yaml::Value::from(format!("{name}-{cell}"));
    let body = serde_yaml::to_string(&recipe).map_err(fail)?;
    Ok(format!(
        "# Cell {cell} of a study: the recipe with the cell's parameter values.\n{body}"
    ))
}
