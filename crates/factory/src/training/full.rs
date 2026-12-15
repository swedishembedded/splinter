// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning pipelines that train every
// weight of a model as a resumable service job and serve the result by name,
// for its clients. If your team needs expertise in full-parameter training
// infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A variant trained with `method: full`: every weight of the base, as
//! brain's `full_train` job, checked with `validate_only` before it is
//! queued. The run is asked under the stage's resume key, so an interrupted
//! one continues and a completed one is answered from brain's record, and its
//! checkpoint is installed in brain's model store under a name derived from
//! the same key ([`install_name`]), where brain serves it by name. A full
//! fine-tune reads chat records (`sft` datasets, with replay), trains from
//! the base (it continues no adapter) and holds no records out.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use splinter_model::consolidate::FullTune;
use splinter_model::served_train::{full_fine_tune_served, validate_full_fine_tune, Install};

use super::{error, refusal, BrainTrainer, FullParams, TrainCheck, TrainError, TrainRequest};
use super::{Trained, TrainedModel};

/// The parameter that says how many records one optimiser step averages,
/// in every method's parameters.
pub(super) const GRAD_ACCUM: &str = "grad_accum";

/// The longest model-store name brain installs a checkpoint under.
const MAX_INSTALL_NAME: usize = 100;

/// The full fine-tune parameters a recipe's `params` state.
pub(super) fn params(params: &Value) -> Result<FullParams, TrainError> {
    serde_json::from_value(params.clone()).map_err(|e| TrainError(format!("full params: {e}")))
}

/// The model-store name a run under `resume_key` installs its checkpoint
/// under (`local/<name>`): the key with every character brain does not take
/// in a name made `-`, and no leading dot. The key is the stage's identity,
/// so a changed variant installs under another name and the same one finds
/// its own.
#[must_use]
pub fn install_name(resume_key: &str) -> String {
    let name: String = resume_key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let name = name.trim_start_matches('.');
    // The digest that ends a stage's key is what makes it unique: a long key
    // keeps its end.
    let skip = name.len().saturating_sub(MAX_INSTALL_NAME);
    let name = &name[skip..];
    if name.is_empty() {
        "full".to_owned()
    } else {
        name.to_owned()
    }
}

/// The request as a full fine-tune takes it, refused where it asks what a
/// full fine-tune does not do.
fn tune<'r>(
    request: &TrainRequest<'r>,
    params: &'r FullParams,
    model_dir: &'r Path,
) -> Result<FullTune<'r>, TrainError> {
    if request.objective != "sft" {
        return Err(TrainError(format!(
            "brain trainer: a full fine-tune trains chat records (sft); a {} dataset trains an \
             adapter (method lora)",
            request.objective
        )));
    }
    if request.start.is_some() {
        return Err(TrainError(
            "brain trainer: a full fine-tune trains every weight from the base; it continues no \
             adapter (start)"
                .into(),
        ));
    }
    Ok(FullTune {
        model_dir,
        train: request.train,
        replay: request.replay,
        replay_share: request.replay_share,
        weighted_replay: &[],
        grad_accum: params.grad_accum,
        attempt_dir: request.out,
        steps: params.steps,
        learning_rate: params.learning_rate,
        weight_decay: params.weight_decay,
        train_precision: params.train_precision.as_deref(),
        seed: request.seed,
        thinking: request.thinking,
        cancel: None,
        on_step: None,
        max_block: params.max_block,
        resume_key: Some(request.resume_key),
        checkpoint_every: params.checkpoint_every,
    })
}

/// What brain says of the full fine-tune `request` before it is queued.
pub(super) fn validate(
    trainer: &BrainTrainer,
    request: &TrainRequest<'_>,
) -> Result<TrainCheck, TrainError> {
    let params = params(&super::Trainer::resolve(
        trainer,
        request.method,
        request.params,
    )?)?;
    let model_dir = trainer.base_dir(request.base);
    let name = install_name(request.resume_key);
    let install = Install {
        models_dir: &trainer.models,
        name: &name,
    };
    validate_full_fine_tune(
        &trainer.endpoints,
        &tune(request, &params, &model_dir)?,
        &install,
    )
    .map_err(refusal)
}

/// Trains the full fine-tune `request`: the checkpoint brain installed, its
/// files, and the report of the run.
pub(super) fn train(
    trainer: &BrainTrainer,
    request: &TrainRequest<'_>,
) -> Result<Trained, TrainError> {
    let params = params(&super::Trainer::resolve(
        trainer,
        request.method,
        request.params,
    )?)?;
    let model_dir = trainer.base_dir(request.base);
    let name = install_name(request.resume_key);
    let install = Install {
        models_dir: &trainer.models,
        name: &name,
    };
    let checkpoint = full_fine_tune_served(
        &trainer.endpoints,
        &tune(request, &params, &model_dir)?,
        &install,
    )
    .map_err(error)?;
    let installed_as = format!("local/{name}");
    let mut files = Vec::new();
    files_under(&checkpoint.dir, &mut files)?;
    files.sort();
    let report = json!({
        "regime": "full", "steps_completed": checkpoint.steps_completed,
        "initial_loss": checkpoint.initial_loss, "final_loss": checkpoint.final_loss,
        "weights_sha256": checkpoint.weights_digest, "installed_as": installed_as,
        "parallel": checkpoint.parallel,
    });
    Ok(Trained {
        files,
        model: TrainedModel::Checkpoint {
            dir: checkpoint.dir,
            installed_as,
            served: checkpoint.served,
            base_manifest_digest: checkpoint.base_manifest_digest,
            installed_manifest_digest: checkpoint.installed_manifest_digest,
        },
        params: serde_json::to_value(&params).map_err(error)?,
        report,
        record: None,
    })
}

/// Every file under `dir`.
fn files_under(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), TrainError> {
    let read = |e: std::io::Error| TrainError(format!("{}: {e}", dir.display()));
    for entry in std::fs::read_dir(dir).map_err(read)? {
        let path = entry.map_err(read)?.path();
        if path.is_dir() {
            files_under(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::install_name;

    #[test]
    fn an_install_name_is_the_resume_key_as_brain_takes_a_name() {
        assert_eq!(install_name("full-8-abc123"), "full-8-abc123");
        assert_eq!(install_name("loop/g2 full-abc"), "loop-g2-full-abc");
        assert_eq!(install_name(".hidden"), "hidden");
        let long = format!("{}-0123456789ab", "x".repeat(200));
        let name = install_name(&long);
        assert_eq!(name.len(), 100);
        assert!(name.ends_with("-0123456789ab"), "the digest is kept");
    }
}
