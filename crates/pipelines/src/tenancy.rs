// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, for its clients. If your team needs expertise in tenant isolation
// for model improvement, you can procure our services by sending an email
// to info@swedishembedded.com.

//! Whose data a state root takes in.
//!
//! One experience database holds no owner key on its records, so tenant
//! separation is a property of the root: one root per tenant that admits only
//! that tenant's data, and one shared root that admits only data whose consent
//! allows sharing ([`splinter_core::terms::Admission`]). The rule is stored
//! in the root itself and checked by every intake, so it holds for whoever
//! takes data in; it is set once and cannot be changed, since data already
//! taken in under another rule would then sit in a root that does not admit it.

use splinter_core::terms::Admission;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;

const POINTER: &str = "tenancy";

/// The rule the root takes data in under: [`Admission::Any`] until one is set.
pub fn admission(ctx: &Context) -> Result<Admission, OrchestratorError> {
    let Some((_, stored)) = ctx.workspace().pointer(POINTER)? else {
        return Ok(Admission::Any);
    };
    serde_json::from_str(&stored).map_err(|e| {
        OrchestratorError::Refused(format!("the root's tenancy rule is unreadable: {e}"))
    })
}

/// Sets the rule the root takes data in under. Setting the rule it already has
/// changes nothing; another rule than the one set is refused.
pub fn set_admission(ctx: &Context, rule: &Admission) -> Result<Admission, OrchestratorError> {
    let current = admission(ctx)?;
    if current == *rule {
        return Ok(current);
    }
    if current != Admission::Any {
        return Err(OrchestratorError::Refused(format!(
            "this state root takes in under {current:?} and that cannot be changed to {rule:?}: use another state root"
        )));
    }
    let value = serde_json::to_string(rule)
        .map_err(|e| OrchestratorError::Refused(format!("the tenancy rule: {e}")))?;
    ctx.workspace()
        .move_pointer(POINTER, None, &value, &ctx.clock().utc_now())?;
    Ok(rule.clone())
}
