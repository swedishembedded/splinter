<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

You are given `correction.md`: a request an agent received, what the person said after the agent's first attempt
failed, and the steps the agent then took, each with its result. Some steps are marked "state the reason for this
step".

For each marked step, write the one sentence the agent should say just before taking it: what it sees in the results
of the steps before that decides this step, and the rule that then applies. Write it as the agent's own knowledge.
Never mention the person, the correction, or having been told anything. Do not repeat the command or its arguments.
One sentence, at most 40 words. Give the step's number with each sentence.
