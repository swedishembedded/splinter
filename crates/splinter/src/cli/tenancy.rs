// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grammar of `tenancy`: whose data a state root takes in.

use clap::Subcommand;

/// `tenancy ...`.
#[derive(Debug, Subcommand)]
pub enum TenancyCommand {
    /// Show the rule this state root takes data in under.
    Show,
    /// Make this state root one tenant's: it takes in only data whose consent
    /// names that tenant as its owner. Set once; it cannot be changed.
    Tenant {
        /// The tenant's opaque reference, as the usage records name it.
        #[arg(value_name = "OWNER-REF")]
        owner_ref: String,
    },
    /// Make this state root the shared one: it takes in only data whose
    /// consent allows the result to be shared. Set once; it cannot be changed.
    Shared,
}
