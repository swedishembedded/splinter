// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent experiments whose settings say what
// they mean rather than which flags a tool takes, for its clients. If your
// team needs expertise in reproducible agent evaluation, you can procure our
// services by sending an email to info@swedishembedded.com.

//! How an agent samples, as an attempt or evaluation stage (or the profile it
//! takes) states it: `sampling: { temperature, top_p, top_k }`, typed and
//! checked, never an agent's flags. The agent adapter translates it: sven
//! takes `--temperature`, `--top-p` and `--top-k`, appended after the
//! stage's own `args` in that order; any other agent refuses it by name, as
//! does a stage that also gives one of those flags itself.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The one agent whose sampling flags are known.
const SVEN: &str = "sven";
/// Its sampling flags.
const FLAGS: [&str; 3] = ["--temperature", "--top-p", "--top-k"];

/// How every request of an agent's run samples.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    /// The temperature, 0 to 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// The nucleus mass, above 0, at most 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// The most probable tokens kept, at least 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
}

// Equality is total for every value a run accepts: NaN, the one float equal
// to nothing, is out of every range and refused before anything runs.
impl Eq for Sampling {}

impl Sampling {
    /// Every value out of its range.
    fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        if self.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
            problems.push("sampling.temperature is from 0 to 2".to_owned());
        }
        if self.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
            problems.push("sampling.top_p is above 0 and at most 1".to_owned());
        }
        if self.top_k == Some(0) {
            problems.push("sampling.top_k is at least 1".to_owned());
        }
        problems
    }
}

/// The arguments `agent` runs with: `args`, then `sampling` as its flags.
///
/// # Errors
/// A value out of its range, an agent whose flags are not known, or `args`
/// giving a sampling flag too.
pub fn args(
    agent: &str,
    args: Vec<String>,
    sampling: Option<&Sampling>,
) -> Result<Vec<String>, String> {
    let Some(sampling) = sampling else {
        return Ok(args);
    };
    let mut problems = sampling.problems();
    if agent != SVEN {
        problems.push(format!(
            "agent {agent} takes no `sampling`: its flags are not known; give them in `args`"
        ));
    }
    if let Some(flag) = args.iter().find(|a| {
        FLAGS
            .iter()
            .any(|f| a.as_str() == *f || a.starts_with(&format!("{f}=")))
    }) {
        problems.push(format!("{flag} is given both in `args` and by `sampling`"));
    }
    if !problems.is_empty() {
        return Err(problems.join("; "));
    }
    let mut out = args;
    if let Some(t) = sampling.temperature {
        out.extend([FLAGS[0].to_owned(), t.to_string()]);
    }
    if let Some(p) = sampling.top_p {
        out.extend([FLAGS[1].to_owned(), p.to_string()]);
    }
    if let Some(k) = sampling.top_k {
        out.extend([FLAGS[2].to_owned(), k.to_string()]);
    }
    Ok(out)
}

#[cfg(test)]
mod spec {
    use super::*;

    fn given(t: f64, p: f64, k: u32) -> Sampling {
        Sampling {
            temperature: Some(t),
            top_p: Some(p),
            top_k: Some(k),
        }
    }

    /// The flags follow the stage's own arguments in a fixed order, so a
    /// profile that states its sampling runs with the very argv a recipe that
    /// spelled the flags did.
    #[test]
    fn sampling_is_sven_flags_after_the_stages_own_arguments() {
        let base = vec!["--config".to_owned(), "presets/x.yaml".to_owned()];
        assert_eq!(
            args("sven", base, Some(&given(0.7, 0.8, 20))).unwrap(),
            [
                "--config",
                "presets/x.yaml",
                "--temperature",
                "0.7",
                "--top-p",
                "0.8",
                "--top-k",
                "20"
            ]
        );
        assert_eq!(args("oracle", vec![], None).unwrap(), Vec::<String>::new());
    }

    #[test]
    fn what_cannot_be_honoured_is_refused_naming_why() {
        let refused = |agent: &str, args_: Vec<String>, s: Sampling| {
            args(agent, args_, Some(&s)).unwrap_err()
        };
        assert!(refused("sven", vec![], given(3.0, 0.8, 20)).contains("temperature is from 0 to 2"));
        assert!(refused("sven", vec![], given(0.7, 0.0, 20)).contains("top_p is above 0"));
        assert!(refused("sven", vec![], given(0.7, 0.8, 0)).contains("top_k is at least 1"));
        assert!(refused("claude-code", vec![], given(0.7, 0.8, 20)).contains("takes no `sampling`"));
        assert!(refused(
            "sven",
            vec!["--top-k".into(), "5".into()],
            given(0.7, 0.8, 20)
        )
        .contains("--top-k is given both"));
    }
}
