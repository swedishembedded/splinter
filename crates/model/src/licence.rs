// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose licence is read from
// the weights they were built on, never guessed, for its clients. If your
// team needs expertise in licence-compliant model supply chains, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A model checkpoint's licence, as its own metadata states it: the
//! `license` brain's model card carries inside a safetensors file's
//! `__metadata__` (the flat key, else the `brain.card` JSON), which travels
//! with the weights; else the top-level `license:` of the checkpoint
//! directory's `README.md` front matter, the model card a model repository
//! ships. A
//! checkpoint that states none has an unknown licence: absent, never a
//! default.

use std::io::Read;
use std::path::Path;

/// The largest safetensors header read: a header past it is no model card
/// worth reading, and a corrupt length is not followed into memory.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// The `__metadata__` entries of the safetensors file `file`; none when it
/// cannot be read or holds no header.
fn safetensors_metadata(file: &Path) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut reader = std::fs::File::open(file).ok()?;
    let mut length = [0u8; 8];
    reader.read_exact(&mut length).ok()?;
    let length = u64::from_le_bytes(length);
    if length == 0 || length > MAX_HEADER_BYTES {
        return None;
    }
    let mut header = vec![0u8; usize::try_from(length).ok()?];
    reader.read_exact(&mut header).ok()?;
    let header: serde_json::Value = serde_json::from_slice(&header).ok()?;
    header.get("__metadata__")?.as_object().cloned()
}

/// The licence the metadata `meta` states.
fn licence_in(meta: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    let flat = meta.get("license").and_then(|v| v.as_str());
    let carded = || {
        let card: serde_json::Value =
            serde_json::from_str(meta.get("brain.card")?.as_str()?).ok()?;
        card.get("license")?.as_str().map(str::to_owned)
    };
    flat.map(str::to_owned)
        .or_else(carded)
        .map(|l| l.trim().to_owned())
        .filter(|l| !l.is_empty())
}

/// The `license:` of the front matter of the model card `readme`: its
/// top-level scalar, unquoted.
fn readme_licence(readme: &Path) -> Option<String> {
    let text = std::fs::read_to_string(readme).ok()?;
    let rest = text.strip_prefix("---")?;
    let front = &rest[..rest.find("\n---")?];
    front.lines().find_map(|line| {
        let value = line.strip_prefix("license:")?.trim();
        let value = value.trim_matches(|c| c == '"' || c == '\'');
        Some(value.to_owned()).filter(|v| !v.is_empty())
    })
}

/// The licence of the checkpoint at `checkpoint` (a directory, or one
/// weights file), as its metadata states it; `None` when it states none or
/// cannot be read.
#[must_use]
pub fn checkpoint_licence(checkpoint: &Path) -> Option<String> {
    if checkpoint.is_file() {
        return safetensors_metadata(checkpoint).and_then(|m| licence_in(&m));
    }
    let mut weights: Vec<std::path::PathBuf> = std::fs::read_dir(checkpoint)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    weights.sort();
    weights
        .iter()
        .find_map(|w| safetensors_metadata(w).and_then(|m| licence_in(&m)))
        .or_else(|| readme_licence(&checkpoint.join("README.md")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn safetensors(path: &Path, metadata: &serde_json::Value) {
        let header = serde_json::json!({ "__metadata__": metadata }).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn a_checkpoint_states_its_licence_in_its_weights_or_its_card_and_none_is_unknown() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        assert_eq!(checkpoint_licence(base), None);
        std::fs::write(
            base.join("README.md"),
            "---\nlicense: mit\ntags: [x]\n---\n# A model\n",
        )
        .unwrap();
        assert_eq!(checkpoint_licence(base).as_deref(), Some("mit"));
        let card = serde_json::json!({ "id": "toy/chat", "family": "qwen3", "schema_version": 1,
                                       "license": "apache-2.0" })
        .to_string();
        safetensors(
            &base.join("model.safetensors"),
            &serde_json::json!({ "brain.card": card }),
        );
        assert_eq!(checkpoint_licence(base).as_deref(), Some("apache-2.0"));
        let file = base.join("flat.safetensors");
        safetensors(&file, &serde_json::json!({ "license": "llama3.1" }));
        assert_eq!(checkpoint_licence(&file).as_deref(), Some("llama3.1"));
        // A length past any header is not followed.
        std::fs::write(base.join("broken.safetensors"), u64::MAX.to_le_bytes()).unwrap();
        assert_eq!(checkpoint_licence(&base.join("broken.safetensors")), None);
    }
}
