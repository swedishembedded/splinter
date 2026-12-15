// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grammar of `withdraw`: taking back what was taken in.

use clap::Subcommand;

/// `withdraw ...`.
#[derive(Debug, Subcommand)]
pub enum WithdrawCommand {
    /// Withdraw every session taken in under a grant. Datasets built from now
    /// on contain none of it and count what they left out; datasets and
    /// models made before keep what they hold, which nothing here removes.
    Grant {
        /// The grant reference the sessions' usage records name.
        #[arg(value_name = "GRANT-REF")]
        grant_ref: String,
        /// Why, for the record.
        #[arg(long, default_value = "", value_name = "TEXT")]
        reason: String,
    },
    /// Withdraw one session file, named by its path or, when the file is gone,
    /// by the sha256:... digest of its bytes.
    Session {
        /// The file, or the digest of its bytes.
        #[arg(value_name = "FILE|DIGEST")]
        target: String,
        /// Why, for the record.
        #[arg(long, default_value = "", value_name = "TEXT")]
        reason: String,
    },
    /// Withdraw one stored source (a document, a repository, a command's
    /// capture or a session).
    Source {
        /// The source's id, or a unique prefix of it.
        #[arg(value_name = "SOURCE-ID")]
        id: String,
        /// Why, for the record.
        #[arg(long, default_value = "", value_name = "TEXT")]
        reason: String,
    },
    /// List every withdrawal on record.
    List,
    /// Erase what every withdrawal covers: the stored session sources, the
    /// experiences taken in from them (their graph and annotations) and the
    /// records files of the datasets that held them, physically, keeping the
    /// withdrawals and lineage metadata. Releases trained on the data are
    /// listed, flagged and left in place: nothing is unlearned. Without
    /// --apply it only lists what would be erased. Run it with nothing else
    /// using the state: a packed database is repacked.
    Erase {
        /// Erase, rather than list.
        #[arg(long)]
        apply: bool,
    },
    /// List every dataset, candidate and release made from the data a grant,
    /// a session file or a source covers, whether it is withdrawn or not:
    /// what a withdrawal leaves holding it.
    #[command(subcommand)]
    Affected(Named),
}

/// `withdraw affected ...`: what is named.
#[derive(Debug, Subcommand)]
pub enum Named {
    /// Everything taken in under a grant.
    Grant {
        /// The grant reference the sessions' usage records name.
        #[arg(value_name = "GRANT-REF")]
        grant_ref: String,
    },
    /// One session file, by its path or the sha256:... digest of its bytes.
    Session {
        /// The file, or the digest of its bytes.
        #[arg(value_name = "FILE|DIGEST")]
        target: String,
    },
    /// One stored source.
    Source {
        /// The source's id, or a unique prefix of it.
        #[arg(value_name = "SOURCE-ID")]
        id: String,
    },
}
