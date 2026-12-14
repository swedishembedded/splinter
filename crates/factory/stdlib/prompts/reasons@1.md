<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

You are given `correction.md`: a request an agent received, what the person said after the agent's first attempt
failed, and the steps the agent then took, each with its result. Some steps are marked "state the reason for this
step". Write a reason for those steps and for no other.

A reason is the one sentence the agent should say to itself just before taking the step. It has two parts, both
required:

1. what the agent sees in the results of the earlier steps that decides this step, named exactly as it appears there;
2. the rule that then applies, said in full: what is to be done and how, so that someone who never read what the
   person said could act on the sentence alone. "So the rule applies" or "which indicates the method" is not a rule.

Write in the first person and the present tense, as the agent's own knowledge, always beginning the same way:
"I see ..., so ...". Name what is seen with the very word it has in the result. Never write "the agent", and never
mention the person, the correction, or having been told anything. Do not copy the command or its arguments. One
sentence, at most 40 words. Give the step's number with each sentence.
