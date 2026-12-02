// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that covers
// long documents section by section within the context of the model at
// hand, for its clients. If your team needs expertise in synthetic task
// generation with small local models, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Windows sized to the generator model's context.
//!
//! A request carries the kind's brief, the reply's schema and the sections of
//! its window; a model whose context cannot hold them refuses the request.
//! [`ModelTaskGenerator::shown_windows`] sizes each window to what the
//! context leaves after the brief, the room a reply needs and the room the
//! repairs a reply may be sent back for take: fewer sections
//! than `sections_per_request` when they do not fit, and a section longer
//! than the whole room cut at paragraph and sentence ends
//! ([`crate::sections::Section::cut`]). The cut sections are ranges of the
//! same text, so what a task cites still resolves against the whole document.
//!
//! A repair resends the malformed reply only as an excerpt of at most
//! [`REPAIR_EXCERPT_BYTES`], so each repair reserves that and its correction,
//! not a whole reply. The reply a request may write is the room one task
//! takes for each task asked for, at most a share of the context; where the
//! request would not fit beside it, fewer tasks are asked for, down to one,
//! and only a context that cannot hold the request beside the reply of one
//! task is refused.

use schemars::schema_for;

use super::corrections::max_corrections_bytes;
use super::generate_error::GenerateError;
use super::generator::{brief, prompt_text, shown, ModelTaskGenerator, SourceText};
use super::kind::TaskKind;
use super::propose::REPAIR_EXCERPT_BYTES;
use super::reply::Reply;
use super::windows::windows_within;
use super::{GenerationPolicy, MAX_LISTED_CHARS, MAX_LISTED_INSTRUCTIONS, REPLY_TOKENS_PER_TASK};

/// Tokens a server keeps for the reply at the least: a request whose input
/// leaves less is refused by the client before it is sent.
const MIN_REPLY_TOKENS: usize = 256;

/// The share of the usable context, as a divisor, kept for the reply at most: a
/// reply cut off by the end of the context is malformed, so the input leaves
/// room for it; but a small context is not all reply. The room one task's
/// reply takes is kept whatever the share.
const REPLY_SHARE: usize = 4;

/// The client's estimate of a request is a quarter of its bytes in tokens,
/// with a tenth over; this many bytes cost one token under both.
const BYTES_PER_TOKEN_NUM: usize = 40;
const BYTES_PER_TOKEN_DEN: usize = 11;

/// What the client and the call add around the brief and the sections: the
/// role, the instruction to answer in the schema's shape, and the message
/// framing. Counted in bytes.
const CALL_FRAMING_BYTES: usize = 1024;

/// What one section costs beside its text: its position and the JSON around
/// it, indented.
const SECTION_FRAMING_BYTES: usize = 96;

/// What the correction a repair turn appends takes at the most: the client's
/// fixed words and the parse error it quotes.
const REPAIR_CORRECTION_BYTES: usize = 512;

/// The least room, beside its framing, a window must have to be worth a
/// request: where the brief, the reply and the repairs leave less, the context
/// is too small, not the document cut into pieces no task can be written from.
const MIN_WINDOW_BYTES: usize = 2048;

/// The bytes the JSON string form of `text` takes, quotes excluded.
fn escaped_len(text: &str) -> usize {
    serde_json::to_string(text).map_or(text.len() * 6, |s| s.len() - 2)
}

impl ModelTaskGenerator {
    /// The tokens a reply may take in a request over a context of `context`
    /// tokens: the share of the usable context a reply is given, and no more
    /// than the policy's output cap when it states one - but never less than
    /// one task takes.
    fn reply_room(&self, context: usize) -> usize {
        let usable = context.saturating_sub(MIN_REPLY_TOKENS);
        let share = (usable / REPLY_SHARE).max(REPLY_TOKENS_PER_TASK as usize);
        self.policy.max_output_tokens.map_or(share, |stated| {
            usize::try_from(stated).unwrap_or(usize::MAX).min(share)
        })
    }

    /// The tokens a reply asking for `tasks` tasks may take: the room the
    /// context leaves it when the policy states a cap, else what the tasks
    /// need. `tasks` is at most what [`Self::reply_room`] holds at
    /// [`REPLY_TOKENS_PER_TASK`] each.
    fn reply_tokens(&self, context: usize, tasks: usize) -> usize {
        let room = self.reply_room(context);
        match self.policy.max_output_tokens {
            Some(_) => room,
            None => (REPLY_TOKENS_PER_TASK as usize)
                .saturating_mul(tasks)
                .min(room),
        }
    }

    /// The tokens of reasoning a request over `context` tokens may take beside
    /// its reply: the policy's allowance, at most the share of the usable
    /// context a reply is given.
    fn reasoning_room(&self, context: usize) -> usize {
        usize::try_from(self.policy.reasoning_tokens)
            .unwrap_or(usize::MAX)
            .min(context.saturating_sub(MIN_REPLY_TOKENS) / REPLY_SHARE)
    }

    /// This generator asking for no more tasks, and no longer a reply, than a
    /// request over `context_tokens` leaves room for, so that the prompt its
    /// windows are sized to and the reply it asks for together fit the
    /// context (see [`Self::fitted`]). A context that is not known leaves the
    /// policy as it is.
    #[must_use]
    pub fn with_context(mut self, context_tokens: Option<u32>) -> Self {
        self.context_tokens = context_tokens;
        self
    }

    /// What a request is sent back with for repair: each repair the policy
    /// allows keeps an excerpt of the malformed reply, at its longest, and a
    /// correction in the thread the next turn is asked over.
    fn repair_bytes(&self, reply_tokens: usize) -> usize {
        let reply_bytes = reply_tokens * BYTES_PER_TOKEN_NUM / BYTES_PER_TOKEN_DEN;
        self.policy.repairs as usize
            * (reply_bytes.min(REPAIR_EXCERPT_BYTES) + REPAIR_CORRECTION_BYTES)
    }

    /// This generator as a request of `kinds` over `source` is sent: asking
    /// for the most tasks, up to the policy's, whose reply fits the context
    /// beside the brief, the repairs and the least window worth a request,
    /// and for no longer a reply than those tasks need, with the reasoning the
    /// policy allows beside it. A context too small to hold that is given
    /// less reasoning, half as much at a time, before it is given fewer
    /// tasks than the policy asks. Returns it with the bytes a window of
    /// sections may take. Fails when not even one task's reply fits.
    pub(super) fn fitted(
        &self,
        source: &SourceText,
        kinds: &[&TaskKind],
        context: usize,
    ) -> Result<(Self, usize), GenerateError> {
        let mut reasoning = self.reasoning_room(context);
        loop {
            match self.fitted_with(source, kinds, context, reasoning) {
                Err(GenerateError::ContextTooSmall { .. }) if reasoning > 0 => reasoning /= 2,
                fitted => return fitted,
            }
        }
    }

    /// [`Self::fitted`] with `reasoning` tokens of reasoning allowed beside
    /// the reply.
    fn fitted_with(
        &self,
        source: &SourceText,
        kinds: &[&TaskKind],
        context: usize,
        reasoning: usize,
    ) -> Result<(Self, usize), GenerateError> {
        let usable = context.saturating_sub(MIN_REPLY_TOKENS);
        let least = SECTION_FRAMING_BYTES + MIN_WINDOW_BYTES;
        let mut smallest = 0;
        // A reply is asked for as many tasks as it has room for at the least
        // a task takes: a reply asked for more tasks than that is cut mid-task.
        let holds = (self.reply_room(context) / REPLY_TOKENS_PER_TASK as usize).max(1);
        for tasks in (1..=self.policy.tasks_per_request.min(holds)).rev() {
            let answer = self.reply_tokens(context, tasks);
            let reply = answer.saturating_add(reasoning);
            let mut fitted = self.clone();
            fitted.policy = GenerationPolicy {
                tasks_per_request: tasks,
                max_output_tokens: Some(u64::try_from(reply).unwrap_or(u64::MAX)),
                // Already in the reply's cap.
                reasoning_tokens: 0,
                ..self.policy
            };
            let input_bytes =
                usable.saturating_sub(reply) * BYTES_PER_TOKEN_NUM / BYTES_PER_TOKEN_DEN;
            // A repair resends an excerpt of the answer, never the reasoning.
            let fixed = fitted.fixed_request_bytes(source, kinds) + fitted.repair_bytes(answer);
            if input_bytes > fixed + least {
                return Ok((fitted, input_bytes - fixed));
            }
            smallest = (fixed + least) * BYTES_PER_TOKEN_DEN / BYTES_PER_TOKEN_NUM
                + reply
                + MIN_REPLY_TOKENS;
        }
        Err(GenerateError::ContextTooSmall {
            context_tokens: context,
            needed_tokens: smallest,
        })
    }

    /// What every request of `kinds` over `source` carries whatever its
    /// window: the brief at its longest (with every instruction it may list
    /// as already written and the most corrections it may carry after
    /// refusals), the reply's schema and the call's framing.
    fn fixed_request_bytes(&self, source: &SourceText, kinds: &[&TaskKind]) -> usize {
        let written = vec!["x".repeat(MAX_LISTED_CHARS); MAX_LISTED_INSTRUCTIONS];
        let mut bare = source.clone();
        bare.sections.clear();
        let schema = serde_json::to_string(&schema_for!(Reply)).map_or(0, |s| s.len());
        let longest = kinds
            .iter()
            .map(|kind| {
                let brief = brief(
                    kind,
                    self.policy.tasks_per_request,
                    &[],
                    source.identity.author.as_deref(),
                    &written,
                );
                prompt_text(&brief, &shown(&bare)).len()
            })
            .max()
            .unwrap_or(0);
        longest + max_corrections_bytes() + schema + CALL_FRAMING_BYTES
    }

    /// The windows `source` is shown through, one request per kind each: at
    /// most `per_request` sections and the policy's `window_bytes`, `cap`
    /// windows sampled from the first to the last (see [`windows_within`]); and, when the model's context is known,
    /// each small enough that a request over it fits `context_tokens`
    /// together with the reply it asks for.
    ///
    /// A section too long for any window is cut (see the module
    /// documentation), so every part of the source is shown. Fails when the
    /// context cannot hold the brief and a minimal window.
    pub fn shown_windows(
        &self,
        source: &SourceText,
        kinds: &[&TaskKind],
        per_request: usize,
        cap: Option<usize>,
        context_tokens: Option<u32>,
    ) -> Result<Vec<SourceText>, GenerateError> {
        let escaped_size = |source: &SourceText, at: usize| {
            escaped_len(source.section_text(at).unwrap_or_default()) + SECTION_FRAMING_BYTES
        };
        let Some(context) = context_tokens else {
            let sizes: Vec<usize> = (0..source.sections.len())
                .map(|at| escaped_size(source, at))
                .collect();
            return windows_within(&sizes, per_request, self.policy.window_bytes, cap)
                .into_iter()
                .map(|range| source.clone().select(&range.collect::<Vec<_>>()))
                .collect();
        };
        let (_, room) = self.fitted(source, kinds, context as usize)?;
        let fitted = source.cut_to(room - SECTION_FRAMING_BYTES);
        let sizes: Vec<usize> = (0..fitted.sections.len())
            .map(|at| escaped_size(&fitted, at))
            .collect();
        // The window a model is shown is small by default, whatever its
        // context would hold; a section over it is shown alone.
        windows_within(&sizes, per_request, room.min(self.policy.window_bytes), cap)
            .into_iter()
            .map(|range| fitted.clone().select(&range.collect::<Vec<_>>()))
            .collect()
    }
}

impl SourceText {
    /// The same text with every section whose JSON-escaped text takes more
    /// than `limit` bytes cut into pieces that do not.
    fn cut_to(&self, limit: usize) -> Self {
        let mut cut = self.clone();
        cut.sections = self
            .sections
            .iter()
            .flat_map(|section| {
                let mut max = limit;
                loop {
                    let pieces = section.cut(&self.text, max);
                    let fits = pieces.iter().all(|piece| {
                        escaped_len(piece.text(&self.text).unwrap_or_default()) <= limit
                    });
                    if fits || max <= 1 {
                        break pieces;
                    }
                    // Escapes made a piece larger than its bytes.
                    max = max * 3 / 4;
                }
            })
            .collect();
        cut
    }
}
