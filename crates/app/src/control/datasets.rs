// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The dataset builder, through the SDK's dataset specifications
//! (`splinter_sdk::dataset_specs`): a specification as a form beside its
//! YAML, every edit checked on its own and previewed (what a build would
//! admit and exclude with each reason, the distribution over tasks and
//! families, the tokens brain counted, sample records and every mandatory
//! check); saved into the project's `datasets/` once a build committed its
//! snapshot, nothing written or committed when a check fails. The
//! project's snapshots are read back with their provenance, exported, and
//! each record leads to the trial it was made from.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::Value;
use splinter_sdk::dataset_specs::{
    self, DatasetPreview, DatasetSpec, Snapshot, DEFAULT_SAMPLES, SPECS_DIR, SPEC_SCHEMA,
};
use splinter_sdk::Config;

use crate::document::{DocField, SpecSourceAsk};
use crate::sanitize::clean_line;

/// The most admitted or excluded trials a preview lists; the rest are
/// counted.
const LISTED: usize = 20;
/// The most records a snapshot's report lists.
const RECORDS_LISTED: usize = 200;
/// The longest sample record shown, in characters.
const SAMPLE_CHARS: usize = 240;

/// The fields of the dataset builder's form.
pub(super) fn fields() -> Vec<DocField> {
    let field =
        |path: &[&str], kind: &str, about: &str, yaml: bool| DocField::new(path, kind, about, yaml);
    vec![
        field(&["name"], "name", "the dataset's name", false),
        field(
            &["objective"],
            "sft, preference, feedback or distill",
            "what it trains",
            false,
        ),
        field(
            &["target"],
            "REF",
            "the model its records are for (brain:Qwen/Qwen3-8B)",
            false,
        ),
        field(
            &["sources"],
            "list of {run, stages, slots}",
            "the runs, attempt stages and trials it learns from",
            true,
        ),
        field(
            &["curation"],
            "policy",
            "a curation policy whose accepted trajectories alone are admitted",
            false,
        ),
        field(
            &["annotations"],
            "path",
            "the annotation file whose committed refinements are projected",
            false,
        ),
        field(
            &["reviews"],
            "path",
            "the review file whose rejections are excluded",
            false,
        ),
        field(
            &["admit"],
            "list of evidence classes",
            "the evidence classes admitted (original, verified-derived, ...)",
            true,
        ),
        field(
            &["collections"],
            "list of paths",
            "collections whose tasks alone are admitted",
            true,
        ),
        field(
            &["max_seq_len"],
            "tokens",
            "the longest record, in the target's tokens",
            true,
        ),
        field(
            &["validation", "percent"],
            "percent",
            "the share of groups held out for validation",
            true,
        ),
        field(
            &["validation", "group_by"],
            "task or task_family",
            "what is held out whole",
            false,
        ),
        field(
            &["per_task"],
            "count",
            "the most trials kept per task",
            true,
        ),
        field(
            &["prefer"],
            "fewest-actions, ...",
            "which trials per_task keeps",
            false,
        ),
        field(
            &["seed"],
            "number",
            "the seed of the split and every draw",
            true,
        ),
    ]
}

/// The specification a builder opened on `sources` starts from: a seed
/// drawn now, shown so the build can be repeated.
pub(super) fn starter(sources: &[SpecSourceAsk]) -> String {
    let seed = splinter_sdk::model::seed::draw().value();
    let quoted = |s: &str| serde_json::to_string(s).unwrap_or_default();
    let mut text =
        format!("schema: {SPEC_SCHEMA}\nname: ''\nobjective: sft\ntarget: ''\nsources:\n");
    if sources.is_empty() {
        text.push_str("  - run: ''\n");
    }
    for source in sources {
        let _ = writeln!(text, "  - run: {}", quoted(&source.run));
        if let Some(stage) = &source.stage {
            let _ = writeln!(text, "    stages: [{}]", quoted(stage));
        }
        if !source.slots.is_empty() {
            let slots: Vec<String> = source.slots.iter().map(|s| quoted(s)).collect();
            let _ = writeln!(text, "    slots: [{}]", slots.join(", "));
        }
    }
    let _ = writeln!(text, "seed: {seed}");
    text
}

/// The specification `file` of the project `root`.
pub(super) fn read(root: &Path, file: &str) -> Result<String, String> {
    let path = root.join(file);
    std::fs::read_to_string(&path)
        .map(|t| crate::sanitize::clean(&t))
        .map_err(|e| clean_line(&format!("{}: {e}", path.display())))
}

fn parse(text: &str) -> Result<DatasetSpec, Vec<String>> {
    let spec = DatasetSpec::parse(text).map_err(|e| e.0)?;
    let problems = spec.problems();
    if problems.is_empty() {
        Ok(spec)
    } else {
        Err(problems)
    }
}

/// Every problem with the specification `text`, or its preview in lines.
pub(super) fn check(config: &Config, text: &str) -> (Vec<String>, Vec<String>) {
    let previewed = parse(text).and_then(|spec| {
        dataset_specs::preview(config, &spec, DEFAULT_SAMPLES).map_err(|e| vec![e.to_string()])
    });
    match previewed {
        Err(problems) => (problems.iter().map(|p| clean_line(p)).collect(), Vec::new()),
        Ok(preview) => {
            let problems = preview.problems();
            let lines = preview_lines(&preview);
            (problems.iter().map(|p| clean_line(p)).collect(), lines)
        }
    }
}

/// What a preview shows, in lines.
#[must_use]
pub fn preview_lines(p: &DatasetPreview) -> Vec<String> {
    let mut out = vec![format!(
        "{} ({} by {} for {}): {} train and {} validation records",
        p.name, p.objective, p.projection, p.target, p.train_records, p.validation_records
    )];
    if let Some(id) = &p.built {
        out.push(format!("already built as snapshot {id}"));
    }
    for s in &p.sources {
        out.push(format!("source {} ({})", s.pass, s.product));
    }
    if let Some(c) = &p.curation {
        out.push(format!(
            "curation {} v{}: {} accepted trajectories",
            c.policy.name,
            c.policy.version,
            c.accepted.len()
        ));
    }
    let steps: Vec<String> = p
        .waterfall
        .iter()
        .map(|w| format!("{} {}", w.step, w.remaining))
        .collect();
    out.push(format!("trials: {}", steps.join(" -> ")));
    out.push(match &p.tokens {
        Some(t) => {
            let part =
                |v: Option<u64>| v.map_or_else(|| "not counted".to_owned(), |v| v.to_string());
            format!(
                "tokens: {} in {} records, {} context, {} supervised",
                t.total,
                t.records,
                part(t.context),
                part(t.supervised)
            )
        }
        None => "tokens: not counted".to_owned(),
    });
    out.push(format!(
        "held out: {}",
        if p.held_out.is_empty() {
            "none".to_owned()
        } else {
            p.held_out.join(", ")
        }
    ));
    for (family, n) in &p.families {
        out.push(format!("family {family}: {n}"));
    }
    for (task, n) in &p.tasks {
        out.push(format!("task {task}: {n}"));
    }
    for a in p.accepted.iter().take(LISTED) {
        out.push(format!(
            "admitted {} {} ({}, {} supervised actions)",
            a.pass, a.slot, a.split, a.actions
        ));
    }
    if p.accepted.len() > LISTED {
        out.push(format!("... {} more admitted", p.accepted.len() - LISTED));
    }
    for (reason, n) in &p.exclusions {
        out.push(format!("excluded {reason}: {n}"));
    }
    for e in p.excluded.iter().take(LISTED) {
        out.push(format!(
            "excluded {} {} {}: {}",
            e.pass, e.slot, e.reason, e.detail
        ));
    }
    if p.excluded.len() > LISTED {
        out.push(format!("... {} more excluded", p.excluded.len() - LISTED));
    }
    for c in &p.checks {
        out.push(format!(
            "check {}: {}{}",
            c.check,
            if c.passed { "passed" } else { "FAILED" },
            c.note
                .as_ref()
                .map(|n| format!(" ({n})"))
                .unwrap_or_default()
        ));
        out.extend(c.problems.iter().map(|problem| format!("  {problem}")));
    }
    for sample in &p.samples {
        let text: String = sample.to_string().chars().take(SAMPLE_CHARS).collect();
        out.push(format!("sample {text}"));
    }
    out.iter().map(|l| clean_line(l)).collect()
}

/// Builds the specification `text` and, once its snapshot is committed,
/// saves it as `file` (else `datasets/NAME.yaml`); what was done. A failing
/// check writes and commits nothing.
pub(super) fn save(config: &Config, file: Option<&str>, text: &str) -> Result<String, String> {
    let spec = parse(text).map_err(|p| clean_line(&p.join("; ")))?;
    let path_of = |f: &Path| config.working_dir.join(f);
    let file = match file {
        Some(file) => PathBuf::from(file),
        None => {
            // A new specification never replaces another one's file.
            let file = Path::new(SPECS_DIR).join(format!("{}.yaml", spec.name));
            if path_of(&file).exists() {
                return Err(clean_line(&format!(
                    "{} holds another specification: open it to change it, or name this one \
                     otherwise",
                    file.display()
                )));
            }
            file
        }
    };
    let path = path_of(&file);
    let built = dataset_specs::build(config, &spec).map_err(|e| clean_line(&e.to_string()))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| clean_line(&e.to_string()))?;
    }
    std::fs::write(&path, text).map_err(|e| clean_line(&format!("{}: {e}", path.display())))?;
    let r = &built.snapshot.record;
    Ok(clean_line(&format!(
        "saved {}; {} snapshot {} ({} train, {} validation records, every check passed)",
        file.display(),
        if built.reused {
            "the same inputs are the"
        } else {
            "built the"
        },
        built.snapshot.id,
        r.train_records,
        r.validation_records
    )))
}

/// The project's snapshots with their provenance, in lines.
pub(super) fn listing(config: &Config) -> Result<Vec<String>, String> {
    let all = dataset_specs::snapshots(config).map_err(|e| clean_line(&e.to_string()))?;
    if all.is_empty() {
        return Ok(vec![
            "no snapshot yet: build a dataset from the Datasets view (b)".into(),
        ]);
    }
    let mut out = Vec::new();
    for s in &all {
        out.extend(provenance(s));
        out.push(String::new());
    }
    Ok(out)
}

fn provenance(s: &Snapshot) -> Vec<String> {
    let r = &s.record;
    let mut out = vec![format!(
        "{} {} ({} by {} for {}), {} train and {} validation records, seed {}, committed {}",
        s.id,
        r.name,
        r.objective,
        r.projection,
        r.target,
        r.train_records,
        r.validation_records,
        r.seed,
        s.created_at
    )];
    for source in &r.sources {
        out.push(format!("  source {} ({})", source.pass, source.product));
    }
    if let Some(d) = &r.annotations {
        out.push(format!("  annotations {d}"));
    }
    if let Some(d) = &r.reviews {
        out.push(format!("  reviews {d}"));
    }
    if let Some(c) = &r.curation {
        out.push(format!(
            "  curation {} v{} ({}): {} accepted",
            c.policy.name,
            c.policy.version,
            c.policy.digest,
            c.accepted.len()
        ));
    }
    if !r.held_out.is_empty() {
        out.push(format!("  held out {}", r.held_out.join(", ")));
    }
    let passed = r.checks.iter().filter(|c| c.passed).count();
    out.push(format!("  checks: {passed} of {} passed", r.checks.len()));
    out.iter().map(|l| clean_line(l)).collect()
}

/// The snapshot `id` with its provenance and its records, each with the
/// trial it was made from, in lines.
pub(super) fn snapshot_lines(config: &Config, id: &str) -> Result<Vec<String>, String> {
    let s = dataset_specs::snapshot(config, id).map_err(|e| clean_line(&e.to_string()))?;
    let mut out = provenance(&s);
    out.push(format!(
        "records (open one with :record {} SPLIT LINE):",
        &s.id.hex()[..12]
    ));
    let mut listed = 0;
    for split in ["train", "validation"] {
        for (line, trial) in record_trials(&s, split)?.into_iter().enumerate() {
            if listed == RECORDS_LISTED {
                out.push(format!("... more records in {}", s.dir.display()));
                return Ok(out);
            }
            listed += 1;
            out.push(clean_line(&format!(
                "  {split} {line}: {} {} {}",
                trial.pass, trial.slot, trial.task
            )));
        }
    }
    Ok(out)
}

/// The trial a record names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RecordTrial {
    pub(super) pass: String,
    pub(super) slot: String,
    pub(super) task: String,
}

/// Each record of `split` of `snapshot` with the trial it names first
/// (`metadata.trial`, or a pair's first trial).
fn record_trials(snapshot: &Snapshot, split: &str) -> Result<Vec<RecordTrial>, String> {
    let path = snapshot.dir.join(format!("{split}.jsonl"));
    let text = std::fs::read_to_string(&path)
        .map_err(|e| clean_line(&format!("{}: {e}", path.display())))?;
    Ok(text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let value: Value = serde_json::from_str(l).unwrap_or(Value::Null);
            let meta = &value["metadata"];
            let trial = meta
                .get("trial")
                .filter(|t| !t.is_null())
                .unwrap_or(&Value::Null);
            let field = |k: &str| trial[k].as_str().unwrap_or_default().to_owned();
            RecordTrial {
                pass: field("pass"),
                slot: field("slot"),
                task: field("task"),
            }
        })
        .collect())
}

/// The run, attempt stage, task and slot of the trial the record `line` of
/// `split` of the snapshot `id` was made from.
pub(super) fn record_trial(
    config: &Config,
    id: &str,
    split: &str,
    line: usize,
) -> Result<(String, String, String, Option<String>), String> {
    let s = dataset_specs::snapshot(config, id).map_err(|e| clean_line(&e.to_string()))?;
    if split != "train" && split != "validation" {
        return Err(format!("{split} is no split: train or validation"));
    }
    let trial = record_trials(&s, split)?
        .into_iter()
        .nth(line)
        .ok_or_else(|| format!("the snapshot holds no {split} record {line}"))?;
    // A record names its trial's pass as RUN/STAGE.
    let (run, stage) = trial
        .pass
        .rsplit_once('/')
        .ok_or_else(|| format!("{split} record {line} names no run of its trial"))?;
    let index = trial.slot.rsplit('/').next().map(str::to_owned);
    Ok((run.to_owned(), stage.to_owned(), trial.task, index))
}

/// Exports the snapshot `id` into `out` (relative to the project); what was
/// done.
pub(super) fn export(config: &Config, id: &str, out: &str) -> Result<String, String> {
    let dir = config.working_dir.join(out);
    let export = dataset_specs::export(config, id, &dir).map_err(|e| clean_line(&e.to_string()))?;
    Ok(clean_line(&format!(
        "exported snapshot {} into {out}: {} records read by brain for {}{}",
        export.snapshot,
        export.records,
        export.target,
        if export.portable {
            ", with the portable formats"
        } else {
            ""
        }
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_starter_names_its_sources_and_draws_its_seed_and_a_spec_is_checked_on_its_own() {
        let sources = vec![SpecSourceAsk {
            run: "runs/a".into(),
            stage: Some("local".into()),
            slots: vec!["local/train/001/0".into()],
        }];
        let text = starter(&sources);
        let spec = DatasetSpec::parse(&text).unwrap();
        assert_eq!(spec.sources[0].slots, ["local/train/001/0"]);
        assert_eq!(spec.sources[0].stages, ["local"]);
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::from_vars(|_| None, &dir.path().join("home"));
        config.working_dir = dir.path().to_path_buf();
        // No name, no target: refused on its own, before any run is read.
        let (problems, preview) = check(&config, &text);
        assert!(preview.is_empty());
        assert!(problems.iter().any(|p| p.contains("name")), "{problems:?}");
        assert!(
            problems.iter().any(|p| p.contains("target")),
            "{problems:?}"
        );
        // A build that is refused writes nothing.
        let named = text
            .replace("name: ''", "name: vim")
            .replace("target: ''", "target: 'brain:Qwen/Qwen3-4B'");
        assert!(save(&config, None, &named).is_err());
        assert!(!dir.path().join("datasets/vim.yaml").exists());
    }
}
