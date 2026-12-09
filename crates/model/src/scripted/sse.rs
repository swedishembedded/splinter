// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that reach their model
// only through a serving API, for its clients. If your team needs expertise
// in testing clients against a scripted model server, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The streamed reply of the scripted endpoint: its usage frame and its paced
//! delivery, as brain sends them.

use std::io::Write;
use std::net::TcpStream;
use std::time::Duration;

use crate::scripted::endpoint::Seen;

/// The characters a token of a capped reply stands for.
pub const CHARS_PER_CAPPED_TOKEN: usize = 4;

/// The bytes of a prompt that the usage a scripted endpoint reports counts as
/// a token.
const PROMPT_BYTES_PER_TOKEN: usize = 3;

/// How many pieces a paced reply is generated in.
const PACED_PIECES: usize = 4;

/// Streams `text` as brain does while it generates: the headers at once, then
/// the text in [`PACED_PIECES`] pieces spread over `generation`. The body ends
/// with the connection.
pub(crate) fn stream_over(
    stream: &mut TcpStream,
    text: &str,
    generation: Duration,
    usage: serde_json::Value,
) {
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
    );
    let _ = stream.flush();
    let chars: Vec<char> = text.chars().collect();
    let size = chars.len().div_ceil(PACED_PIECES).max(1);
    for piece in chars.chunks(size) {
        std::thread::sleep(generation / u32::try_from(PACED_PIECES).unwrap_or(1));
        let delta: String = piece.iter().collect();
        let chunk = serde_json::json!({"choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]});
        if write!(stream, "data: {chunk}\n\n").is_err() || stream.flush().is_err() {
            return;
        }
    }
    let stop = serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]});
    let _ = write!(stream, "data: {stop}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
    let _ = stream.flush();
}

/// The usage frame a streamed reply ends with, as brain sends it: the prompt
/// at [`PROMPT_BYTES_PER_TOKEN`] bytes a token and the reply at
/// [`CHARS_PER_CAPPED_TOKEN`] characters a token, so a reply cut at its cap
/// reports exactly the cap.
pub(crate) fn usage_chunk(seen: &Seen, reply: &str) -> serde_json::Value {
    let prompt: usize = seen.messages.iter().map(|(_, text)| text.len()).sum();
    let prompt = prompt.div_ceil(PROMPT_BYTES_PER_TOKEN);
    let completion = reply.chars().count().div_ceil(CHARS_PER_CAPPED_TOKEN);
    serde_json::json!({
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    })
}
