// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! A project: the task repository a researcher works in, and what its
//! `splinter.yaml` pins.

pub use splinter_orchestrator::project::{Project, ProjectError, PROJECT_FILE, PROJECT_SCHEMA};
