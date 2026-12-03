<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# minimind: a tiny model from random weights to a tool-using agent

Scope: `samples/minimind`, one idempotent, resumable command that trains a tiny model from random weights to an agent solving elementary workspace tool-use tasks, through brain's HTTP API, sven and bench's sealed examination.

## Status

Built (`samples/minimind/README.md`): the stage ledger with proportionate
invalidation (`samples/minimind/src/ledger/`), agent episodes under sven's
compact profile, training records from recorded model calls, the from-scratch
model seam over brain's `init_model`, `pretrain` and `full_train`
(`crates/model/src/scratch.rs`), packed run directories, probe panels, the
skills generator and bench's sealed examination of every checkpoint.

Measured (default profile, 81 min from random init): retrieval rises with
pretraining tokens (0 to 19 of 24 over 197M tokens); probes pretrained 6,
fine-tuned 5, improved 4 of 12; the sealed exam stays near zero on every
tier and no verdict has promoted. A long fine-tune undoes pretraining; brain's
`full_train` of an Ouro from scratch degrades context use, so chat stages
train as text.

## Needs a GPU run or hardware

- GRPO as a selectable improvement method; the teacher's effect alone; a
  capacity step once the regime holds.
