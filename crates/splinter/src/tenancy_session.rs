// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `tenancy`, as a recorded run where it writes state.

use serde::Serialize;
use serde_json::json;
use splinter_sdk::runs::record;
use splinter_sdk::tenancy;
use splinter_sdk::vocabulary::terms::Admission;
use splinter_sdk::{Context, Error};

use crate::cli::TenancyCommand;
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// What `tenancy` prints: the rule the root takes data in under.
#[derive(Serialize)]
pub struct Rule {
    rule: Admission,
}

impl Report for Rule {
    fn human(&self) -> String {
        match &self.rule {
            Admission::Any => "this state root takes in any data\n".into(),
            Admission::Tenant { owner_ref } => {
                format!("this state root takes in data of tenant {owner_ref} only\n")
            }
            Admission::Shared => "this state root takes in shareable data only\n".into(),
        }
    }
}

/// Runs a `tenancy` command.
pub fn tenancy(ctx: &Context, format: Format, command: TenancyCommand) -> Result<Exit, Error> {
    let wanted = match command {
        TenancyCommand::Show => {
            emit(
                format,
                &Rule {
                    rule: tenancy::admission(ctx)?,
                },
            );
            return Ok(Exit::Ok);
        }
        TenancyCommand::Tenant { owner_ref } => Admission::Tenant { owner_ref },
        TenancyCommand::Shared => Admission::Shared,
    };
    let recorded = record(ctx, "tenancy", &json!({ "rule": wanted }), |_| {
        tenancy::set_admission(ctx, &wanted).map(|rule| Rule { rule })
    })?;
    emit(format, &recorded);
    Ok(Exit::Ok)
}
