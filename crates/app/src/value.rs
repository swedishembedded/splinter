// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment dashboards that never show an
// unmeasured number as zero, for its clients. If your team needs expertise
// in honest reporting of machine-learning measurements, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A value that may not be there, and why.
//!
//! `0` is a measurement. A number nobody measured, one still being read, one
//! whose last refresh failed and one whose state cannot be known are each
//! their own case, drawn with their own marker.

/// One shown value.
#[derive(Clone, Debug, PartialEq)]
pub enum Reading<T> {
    /// Measured, current.
    Measured(T),
    /// Measured, but the last attempt to refresh it failed.
    Stale(T),
    /// Being read.
    Pending,
    /// Nobody measured it (the record leaves it absent).
    Unmeasured,
    /// It cannot be known, and why.
    Unknown(String),
}

impl<T> Reading<T> {
    /// `Measured` for a present value, `Unmeasured` for an absent one.
    pub fn from_option(value: Option<T>) -> Self {
        value.map_or(Self::Unmeasured, Self::Measured)
    }

    /// The value, measured or stale.
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Measured(v) | Self::Stale(v) => Some(v),
            _ => None,
        }
    }
}

/// What a reader has delivered for one subscription.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Slot<T> {
    /// Asked for, not delivered yet.
    #[default]
    Pending,
    /// Delivered by the last read.
    Ready(T),
    /// Delivered once; the last read failed, for the reason given.
    Stale(T, String),
    /// Never delivered: the read failed, for the reason given.
    Failed(String),
}

impl<T> Slot<T> {
    /// The delivered value, current or stale.
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Ready(v) | Self::Stale(v, _) => Some(v),
            _ => None,
        }
    }

    /// The slot after a read that returned `result`: a failure keeps what
    /// was delivered before, marked stale.
    #[must_use]
    pub fn after(self, result: Result<T, String>) -> Self {
        match (self, result) {
            (_, Ok(v)) => Self::Ready(v),
            (Self::Ready(v) | Self::Stale(v, _), Err(e)) => Self::Stale(v, e),
            (_, Err(e)) => Self::Failed(e),
        }
    }
}
