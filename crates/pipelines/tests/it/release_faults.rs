// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose export and merge
// survive a crash at any step without a half-written artifact ever being
// taken for a whole one, for its clients. If your team needs expertise in
// crash-safe delivery of fine-tuned models, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec, by enumeration: a standalone export or a merge of a release killed
//! at each of its crash points, in a child process as a crash would end it.
//!
//! * After an export is killed, its directory holds nothing or the whole
//!   export (the adapter hashes to the digest its manifest names, which is
//!   the release's); a retry completes; an export already complete is not
//!   written again, and one whose adapter changed is refused.
//! * After a merge is killed, a record beside it is whole and its weights
//!   hash to the digest it names; a retry completes; a merge already
//!   recorded is answered from its record without asking the trainer again.
//! * After a GGUF export is killed, a record in its directory is whole and
//!   its file hashes to the digest it names; a retry completes, merging
//!   again only when no merge was recorded, and a recorded export is
//!   answered from its record without asking the trainer again.

#![allow(clippy::unwrap_used)]

use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use splinter_agent::CancelToken;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_pipelines::release::gguf::{export_gguf, EXPORTED_FILE, MERGE_DIR};
use splinter_pipelines::release::merge::{merge, MERGED_FILE};
use splinter_pipelines::release::standalone::{
    export_release, ADAPTER_FILE, ADAPTER_MANIFEST_FILE, EVALUATION_FILE, RELEASE_FILE,
};
use splinter_store::faults::injection;

use crate::common::Scratch;
use crate::release_tools::{context, lineage, Merging, ALIAS};

const PROBE: &str = "release_faults::probe";
const SCRATCH_ARG: &str = "release-faults-scratch=";
const OP_ARG: &str = "release-faults-op=";
const OUT_ARG: &str = "release-faults-out=";
const AT_ARG: &str = "release-faults-at=";
/// The tier the GGUF exports are written at.
const TIER: &str = "Q4_K";
/// What the recording child writes the crash points it passed to.
const POINTS: &str = "points.txt";

/// Run as a child: record the crash points an export or a merge passes, or
/// end at the one numbered.
#[test]
#[ignore = "a child process of the release fault enumeration, run by it"]
fn probe() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |prefix: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("the enumeration passes {prefix}"))
            .to_owned()
    };
    // The scratch belongs to the parent: it is not removed here.
    let scratch = ManuallyDrop::new(Scratch(PathBuf::from(arg(SCRATCH_ARG))));
    let out = PathBuf::from(arg(OUT_ARG));
    let at = arg(AT_ARG);
    match at.as_str() {
        "record" => injection::record_process(),
        at => injection::arm_process(at.parse().unwrap()),
    }
    let ctx = context(&scratch);
    match arg(OP_ARG).as_str() {
        "export" => {
            export_release(&ctx, ALIAS, &out).unwrap();
        }
        "gguf" => {
            export_gguf(&ctx, &honest(), ALIAS, TIER, &out, &CancelToken::default()).unwrap();
        }
        _ => {
            merge(&ctx, &honest(), ALIAS, &out, &CancelToken::default()).unwrap();
        }
    }
    if at == "record" {
        let points = injection::seen_process().join("\n");
        std::fs::write(scratch.0.join(POINTS), points).unwrap();
    }
}

fn honest() -> Merging {
    Merging::new(true)
}

/// The child run of `op` into `out`: its exit code and stderr.
fn child(scratch: &Scratch, op: &str, out: &Path, at: &str) -> (Option<i32>, String) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            PROBE,
            "--test-threads=1",
            "--quiet",
            "--nocapture",
        ])
        .arg(format!("{SCRATCH_ARG}{}", scratch.0.display()))
        .arg(format!("{OP_ARG}{op}"))
        .arg(format!("{OUT_ARG}{}", out.display()))
        .arg(format!("{AT_ARG}{at}"))
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The crash points named `prefix` an `op` passes, numbered as the child
/// counts every boundary.
fn crash_points(scratch: &Scratch, op: &str, prefix: &str) -> Vec<(usize, String)> {
    let out = scratch.0.join(format!("{op}-recorded"));
    let (code, stderr) = child(scratch, op, &out, "record");
    assert_eq!(code, Some(0), "the recording run: {stderr}");
    let points: Vec<(usize, String)> = std::fs::read_to_string(scratch.0.join(POINTS))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .enumerate()
        .filter(|(_, name)| name.starts_with(prefix))
        .collect();
    assert!(!points.is_empty(), "{op} passes no crash point");
    points
}

fn sha256(path: &Path) -> Digest {
    Digest::sha256_of(&std::fs::read(path).unwrap())
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// `out` holds the whole export of `release`, its adapter `adapter`.
fn whole_export(out: &Path, release: &ReleaseId, adapter: &Digest, what: &str) {
    let manifest = json(&out.join(ADAPTER_MANIFEST_FILE));
    assert_eq!(manifest["digest"], adapter.as_str(), "{what}");
    assert_eq!(&sha256(&out.join(ADAPTER_FILE)), adapter, "{what}");
    assert_eq!(
        json(&out.join(RELEASE_FILE))["id"],
        serde_json::json!(release),
        "{what}"
    );
    for file in [EVALUATION_FILE, "README.md"] {
        assert!(out.join(file).is_file(), "{what}: {file}");
    }
}

/// Every entry of `dir`'s parent that is not a finished directory: what an
/// interrupted write would leave beside it.
fn leftovers(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with('.'))
        .collect()
}

#[test]
fn an_export_killed_at_any_step_is_never_taken_as_complete_and_a_retry_completes() {
    let scratch = Scratch::new("release-export-faults");
    let ctx = context(&scratch);
    let [_, _, third] = lineage(&ctx);
    let adapter = ctx
        .releases()
        .get(&third)
        .unwrap()
        .manifest
        .artifact
        .content_digest()
        .clone();
    for (at, name) in crash_points(&scratch, "export", "release export:") {
        let crash = format!("crash point {at} ({name})");
        let out = scratch.0.join(format!("exports/{at}"));
        let (code, stderr) = child(&scratch, "export", &out, &at.to_string());
        assert_eq!(code, Some(injection::CRASHED), "{crash}: {stderr}");

        if std::fs::read_dir(&out).is_ok_and(|mut d| d.next().is_some()) {
            whole_export(&out, &third, &adapter, &crash);
        }
        let done =
            export_release(&ctx, ALIAS, &out).unwrap_or_else(|e| panic!("{crash}: the retry: {e}"));
        assert_eq!(done.release, third.to_string(), "{crash}");
        whole_export(&out, &third, &adapter, &crash);
        assert_eq!(leftovers(&out), Vec::<String>::new(), "{crash}");
    }

    // Complete, it is not written again; changed, it is refused.
    let out = scratch.0.join("exports/whole");
    export_release(&ctx, ALIAS, &out).unwrap();
    let written = std::fs::metadata(out.join(ADAPTER_FILE))
        .unwrap()
        .modified()
        .unwrap();
    export_release(&ctx, ALIAS, &out).unwrap();
    let again = std::fs::metadata(out.join(ADAPTER_FILE))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(written, again, "a complete export is not written again");
    std::fs::write(out.join(ADAPTER_FILE), b"not the adapter").unwrap();
    let refused = export_release(&ctx, ALIAS, &out).unwrap_err().to_string();
    assert!(refused.contains("holds files"), "{refused}");
}

#[test]
fn a_merge_killed_at_any_step_completes_on_retry_and_a_recorded_one_is_not_merged_again() {
    let scratch = Scratch::new("release-merge-faults");
    let ctx = context(&scratch);
    let [_, _, third] = lineage(&ctx);
    for (at, name) in crash_points(&scratch, "merge", "release merge:") {
        let crash = format!("crash point {at} ({name})");
        let out = scratch.0.join(format!("merges/{at}"));
        let (code, stderr) = child(&scratch, "merge", &out, &at.to_string());
        assert_eq!(code, Some(injection::CRASHED), "{crash}: {stderr}");

        let recorded = out.join(MERGED_FILE);
        let committed = recorded.is_file();
        if committed {
            let record = json(&recorded);
            let weights = PathBuf::from(record["weights"].as_str().unwrap());
            assert_eq!(
                record["weights_digest"],
                sha256(&weights).as_str(),
                "{crash}"
            );
        }
        let trainer = honest();
        let merged = merge(&ctx, &trainer, ALIAS, &out, &CancelToken::default())
            .unwrap_or_else(|e| panic!("{crash}: the retry: {e}"));
        assert_eq!(merged.release, third.to_string(), "{crash}");
        assert_eq!(sha256(&merged.weights), merged.weights_digest, "{crash}");
        let asked = trainer.asked.lock().unwrap().len();
        assert_eq!(asked, usize::from(!committed), "{crash}");

        let again = merge(&ctx, &trainer, ALIAS, &out, &CancelToken::default()).unwrap();
        assert_eq!(again, merged, "{crash}");
        assert_eq!(
            trainer.asked.lock().unwrap().len(),
            asked,
            "{crash}: a recorded merge is not merged again"
        );
    }
}

#[test]
fn a_gguf_export_killed_at_any_step_completes_on_retry_and_a_recorded_one_is_not_asked_again() {
    let scratch = Scratch::new("release-gguf-faults");
    let ctx = context(&scratch);
    let [_, _, third] = lineage(&ctx);
    for (at, name) in crash_points(&scratch, "gguf", "release ") {
        let crash = format!("crash point {at} ({name})");
        let out = scratch.0.join(format!("ggufs/{at}"));
        let (code, stderr) = child(&scratch, "gguf", &out, &at.to_string());
        assert_eq!(code, Some(injection::CRASHED), "{crash}: {stderr}");

        let recorded = out.join(EXPORTED_FILE);
        let committed = recorded.is_file();
        if committed {
            let record = json(&recorded);
            let file = PathBuf::from(record["file"].as_str().unwrap());
            let digest = Digest::of(&std::fs::read(&file).unwrap());
            assert_eq!(record["artifact_digest"], digest.as_str(), "{crash}");
        }
        let merge_recorded = out.join(MERGE_DIR).join(MERGED_FILE).is_file();
        let trainer = honest();
        let exported = export_gguf(&ctx, &trainer, ALIAS, TIER, &out, &CancelToken::default())
            .unwrap_or_else(|e| panic!("{crash}: the retry: {e}"));
        assert_eq!(exported.release, third.to_string(), "{crash}");
        assert_eq!(
            Digest::of(&std::fs::read(&exported.file).unwrap()),
            exported.artifact_digest,
            "{crash}"
        );
        assert_eq!(
            trainer.asked.lock().unwrap().len(),
            usize::from(!merge_recorded),
            "{crash}: a recorded merge is not merged again"
        );
        assert_eq!(
            trainer.exported.lock().unwrap().len(),
            usize::from(!committed),
            "{crash}: a recorded export is not exported again"
        );
    }
}
