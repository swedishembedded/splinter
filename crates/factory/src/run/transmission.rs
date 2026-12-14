// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data pipelines that keep documents held
// under a data use agreement on the machine that holds them, for its clients.
// If your team needs expertise in learning from documents that may not leave
// your infrastructure, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Where document text may be sent.
//!
//! A document under `restricted_DUA` terms is never sent to a model whose
//! connection is not local ([`ModelBinding::is_local`]): a stage whose
//! operation sends document text to a model role ([`OperationSpec::sends_document_text`])
//! is refused before it asks anything, naming the documents and the role.
//! Every other label, `unknown` included, may be sent anywhere the machine's
//! connections reach, and the stage's report says which connections were.
//! The same holds for the trainer: what it is sent (a dataset to train on,
//! records to count the tokens of) is never data under that agreement unless
//! [`Trainer::is_local`]. A stage whose documents cannot be read is refused,
//! never taken to hold none.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_core::factory::execution::ModelBinding;
use splinter_core::factory::items::{ItemIndex, ITEMS_FILE};
use splinter_core::terms::Terms;
use splinter_core::terms::UsagePolicy;
use splinter_knowledge::corpus::{item_terms, read, TEXT_FIELD};

use crate::training::Trainer;

/// The documents (or the items made from documents) under `view`, each with
/// the terms it came under. A view that holds none is not a document
/// collection and yields nothing.
///
/// # Errors
/// A document tree that cannot be read: what it holds is then unknown.
fn documents_in(view: &Path) -> Result<Vec<(String, UsagePolicy)>, String> {
    if let Some(policy) = item_terms(view).map_err(|e| e.to_string())? {
        return Ok(vec![(view.display().to_string(), policy)]);
    }
    let index: Option<ItemIndex> = std::fs::read(view.join(ITEMS_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let mut items = Vec::new();
    for item in index.iter().flat_map(|index| &index.items) {
        if let Some(policy) = item_terms(&view.join(&item.path)).map_err(|e| e.to_string())? {
            items.push((item.id.clone(), policy));
        }
    }
    if !items.is_empty() {
        return Ok(items);
    }
    let read = read(view, TEXT_FIELD)
        .map_err(|why| format!("cannot tell which terms {} is under: {why}", view.display()))?;
    Ok(read
        .documents
        .into_iter()
        .map(|d| {
            (
                d.path,
                d.metadata.usage_policy.unwrap_or(UsagePolicy::Unknown),
            )
        })
        .collect())
}

/// Refuse sending `what` to `trainer` when it is not local and any of the
/// documents `restricted` names is under a data use agreement.
///
/// # Errors
/// The refusal, naming the trainer and the documents.
pub(crate) fn permit_trainer(
    trainer: &dyn Trainer,
    what: &str,
    restricted: &[String],
) -> Result<(), String> {
    if trainer.is_local() || restricted.is_empty() {
        return Ok(());
    }
    Err(format!(
        "sends {what} to trainer {} and its servers are not local, but {} {} under {}: they are never sent off this machine",
        trainer.identity(),
        restricted.join(", "),
        if restricted.len() == 1 { "is" } else { "are" },
        UsagePolicy::RestrictedDua.as_str(),
    ))
}

/// [`permit_trainer`] for data whose combined `terms` are all that is known
/// of what it was made from, named `name`.
///
/// # Errors
/// As [`permit_trainer`].
pub(crate) fn permit_trainer_terms(
    trainer: &dyn Trainer,
    what: &str,
    name: &str,
    terms: Option<&Terms>,
) -> Result<(), String> {
    let restricted: Vec<String> = terms
        .filter(|terms| terms.is_restricted_dua())
        .map(|_| name.to_owned())
        .into_iter()
        .collect();
    permit_trainer(trainer, what, &restricted)
}

/// Refuses training on data whose combined `terms` do not allow it
/// ([`splinter_core::terms::training_refusal`]); `what` and `name` say which
/// dataset it is.
///
/// # Errors
/// The refusal, naming the dataset.
pub(crate) fn permit_training(what: &str, name: &str, terms: Option<&Terms>) -> Result<(), String> {
    match splinter_core::terms::training_refusal(terms, &splinter_core::clock::utc_now()) {
        Some(why) => Err(format!("{what} ({name}) cannot be trained on: {why}")),
        None => Ok(()),
    }
}

/// The documents under `views` that are under a data use agreement.
///
/// # Errors
/// A view whose documents cannot be read.
pub(crate) fn restricted_in<'a>(
    views: impl IntoIterator<Item = &'a Path>,
) -> Result<Vec<String>, String> {
    let mut restricted = Vec::new();
    for view in views {
        restricted.extend(
            documents_in(view)?
                .into_iter()
                .filter(|(_, policy)| *policy == UsagePolicy::RestrictedDua)
                .map(|(name, _)| name),
        );
    }
    Ok(restricted)
}

/// What a stage that sends document text to models is allowed and what it
/// reports.
pub(crate) struct Transmission {
    /// Each role the stage sends to, with its connection and whether that is
    /// local.
    roles: BTreeMap<String, (String, bool)>,
}

impl Transmission {
    /// The transmission of a stage reading `views` that sends text to
    /// `roles`, or what refuses it, or nothing when it sends no document
    /// text.
    ///
    /// # Errors
    /// The refusal: the restricted documents and the roles that are not local.
    pub(crate) fn of<'a>(
        views: impl IntoIterator<Item = &'a Path>,
        roles: impl IntoIterator<Item = (&'a String, &'a ModelBinding)>,
    ) -> Result<Option<Self>, String> {
        let mut documents: Vec<(String, UsagePolicy)> = Vec::new();
        for view in views {
            documents.extend(documents_in(view)?);
        }
        if documents.is_empty() {
            return Ok(None);
        }
        let roles: BTreeMap<String, (String, bool)> = roles
            .into_iter()
            .map(|(role, binding)| {
                (
                    role.clone(),
                    (binding.connection.clone(), binding.is_local()),
                )
            })
            .collect();
        let away: Vec<String> = roles
            .iter()
            .filter(|(_, (_, local))| !local)
            .map(|(role, (connection, _))| format!("{role} ({connection})"))
            .collect();
        let restricted: Vec<&str> = documents
            .iter()
            .filter(|(_, policy)| *policy == UsagePolicy::RestrictedDua)
            .map(|(name, _)| name.as_str())
            .collect();
        if !away.is_empty() && !restricted.is_empty() {
            return Err(format!(
                "sends document text to model role {} and the connection is not local, but {} {} under {}: they are never sent off this machine",
                away.join(", "),
                restricted.join(", "),
                if restricted.len() == 1 { "is" } else { "are" },
                UsagePolicy::RestrictedDua.as_str(),
            ));
        }
        Ok(Some(Self { roles }))
    }

    /// The stage's report: which connections it sent document text to.
    pub(crate) fn report(&self, stage: &str) -> String {
        let mut text = format!("# {stage}\n\nThe stage sent document text to:\n\n");
        for (role, (connection, local)) in &self.roles {
            let place = if *local { "local" } else { "not local" };
            text.push_str(&format!(
                "- model role {role}, connection {connection} ({place})\n"
            ));
        }
        text
    }
}
