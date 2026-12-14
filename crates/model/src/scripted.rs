// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements test doubles that let a learning system's
// client side be specified without a model or a device, for its clients. If
// your team needs expertise in testing ML infrastructure against its APIs,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! A scripted brain server, for specs that drive Splinter's client side of
//! brain's API without a model or a device: the OpenAI-compatible endpoint
//! ([`endpoint`]), its server-sent events, the training jobs ([`jobs`]) with
//! their monitoring and dataset check, and streamed sessions ([`stream`]).
//! One fake server, its parts routing to one another.

mod check;
mod checkpoint;
pub mod endpoint;
mod export;
pub mod jobs;
mod monitoring;
mod sse;
pub mod stream;
