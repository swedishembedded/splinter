// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in training-data
// permissions or deletion obligations for model improvement, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Withdrawals ([`splinter_core::withdrawal`]) kept beside the data they
//! cover: one document each, so recording the same withdrawal again at the
//! same instant changes nothing, and none is ever rewritten or removed.

use splinter_core::digest::Digest;
use splinter_core::withdrawal::{Withdrawal, Withdrawals};

use crate::error::StoreError;
use crate::workspace::Workspace;

const WITHDRAWAL: &str = "withdrawal";

impl Workspace {
    /// Records `withdrawal` and returns its address.
    pub fn put_withdrawal(&self, withdrawal: &Withdrawal) -> Result<Digest, StoreError> {
        self.put_document(WITHDRAWAL, withdrawal)
    }

    /// Every withdrawal on record, in the order recorded.
    pub fn withdrawals(&self) -> Result<Withdrawals, StoreError> {
        let mut records = Vec::new();
        for id in self.documents_in_order(WITHDRAWAL)? {
            if let Some(record) = self.get_document::<Withdrawal>(WITHDRAWAL, &id)? {
                records.push(record);
            }
        }
        Ok(Withdrawals::new(records))
    }
}
