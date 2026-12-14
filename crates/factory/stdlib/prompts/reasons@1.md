<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

You are given `correction.md`: a request an agent received, what the person said after the agent's first attempt
failed, and the steps the agent then took, each with its result. Some steps are marked "state the reason for this
step". Give a reason for those steps and for no other.

A reason has two parts. They are joined for you into "I see SEEN, so RULE.", so write each to fit that sentence:

- `seen`: the one thing in the result of an earlier step that tells this case apart from the cases where another
  rule would apply, copied from that result character for character and nothing more. It is something the agent
  learned only by looking: never a name or a word the request already gave, and never a file the step itself is
  about to write. When the person said "when there is X, do Y", `seen` is the X the result shows.
- `rule`: the Y of that case, stated as a fact in the present tense and in the person's own words for it, complete
  enough to act on without having read them: "the timeout is ...", "the port is ...", "the file belongs in ...".
  Not an instruction to check, look or decide, and not "the rule applies".

Never mention the person, the correction, or having been told anything. Do not copy the command or its arguments
into `rule`. At most 40 words. Give the step's number with each reason.
