// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment records that travel as one file
// and verify on arrival, for its clients. If your team needs expertise in
// reproducible machine-learning archives, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A run as one bundle: its products, views, state and record as a
//! `tar.zst`, the unfinished work and the staging areas left out, so the
//! bundle unpacked is a run `verify` checks. The status endpoint's token,
//! record and authority are left out too: the token is a secret of this
//! machine's run, and the record and authority name its addresses.

use std::path::Path;
use std::process::Command;

use splinter_factory::run;

/// What a run's bundle leaves out: work in progress and staging areas.
const LEFT_OUT: [&str; 3] = ["./work", "./staging", "./pending"];

/// Writes the run in `run` to the bundle `out` (`.tar.zst`) with `tar`.
///
/// # Errors
/// `run` is not a run directory, `tar` cannot be started, or it fails.
pub fn export(run: &Path, out: &Path) -> Result<(), crate::Error> {
    run::require_run(run).map_err(|e| crate::Error::Refused(e.to_string()))?;
    let mut tar = Command::new("tar");
    tar.arg("--zstd").arg("-cf").arg(out);
    for left_out in LEFT_OUT {
        tar.arg(format!("--exclude={left_out}"));
    }
    for endpoint in [
        crate::endpoint::TOKEN_FILE,
        crate::endpoint::ENDPOINT_FILE,
        crate::endpoint::AUTHORITY_FILE,
    ] {
        tar.arg(format!("--exclude=./{endpoint}"));
    }
    let status = tar
        .arg("-C")
        .arg(run)
        .arg(".")
        .status()
        .map_err(|e| crate::Error::Refused(format!("tar: {e}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(crate::Error::Refused(format!(
            "tar could not write {} ({status})",
            out.display()
        )))
    }
}
