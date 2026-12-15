<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Release, serve and roll back

A candidate becomes the policy only through a release decision, and there are two places a
decision lives.

A recipe of the [learning factory](learning-factory.md) decides inside its run: its `evaluation`
stages measure each candidate, and its `promotion` stage records every decision and the gates each
candidate met and, with `promote: true`, promotes the best candidate that meets them all. The
decision is the run's release product (`release.json`, with the champion's adapter, or a full
candidate's checkpoint, copied beside it); a later recipe trains from it by naming `champion:RUN`
([learning factory](learning-factory.md)). It enters the release store below only when it is admitted
([below](#admit-a-runs-release)). A release
that promoted a candidate names what trained it in `trained_from`: the candidate's training stage,
the dataset stage it read and that dataset's product digest, so `splinter_sdk::query::release` (and
the workbench's models view) leads from the release to the dataset's records, and
`query::supervised_step` from a record to the trace step, tool calls and grade of the trial it came
from. A release made before releases recorded `trained_from` reads as naming none. A run's release of a
promoted candidate leaves Splinter by the same commands as the release store's: `release export`, `release merge`
and `publish model` take the run directory (the release `champion:RUN` names) or `RUN#STAGE` in place of a
release id ([below](#a-runs-release)).

[Knowledge absorption](../reference/cli.md#splinter-absorb) (`absorb`, `consolidate`) releases through the release
store of the state root: its gate writes a release manifest and moves an alias, and `release list`
and `rollback` work on that store. The checks themselves are in the
[evaluation reference](../reference/evaluation.md#where-a-release-is-decided) and the reasoning in
[release policy](../concepts/release-policy.md).

```bash
splinter report runs/knowledge   # a factory run's evaluations and its release decision
splinter release list            # the release store: every release with its parent and aliases
splinter release list --lineage  # each release with what it came from, as lineage --up walks it
splinter release admit runs/knowledge --alias default   # a run's release into the store (below)
splinter rollback default        # move an alias back (below)
splinter release export default --out exports/default   # a directory plain brain serves
splinter release merge default --out merged/default     # folded into its base by brain
splinter release export default --out exports/q8 --gguf Q8_0   # one quantized GGUF, through brain
splinter publish model default --repo OWNER/NAME --token-file ~/.cache/huggingface/token
```

`publish model` puts a release in a private Hugging Face model repository with a card generated from its
evidence (an adapter with its manifest, or a full candidate's checkpoint with `checkpoint-manifest.json`, as the
export below writes them); public only with `--public`, a licence (the base's own from its model metadata, recorded with the
release, unless `--license` names another) and approval
([storage reference](../reference/storage.md#a-release-in-a-model-repository)).

A factory candidate that does not meet its gates is not promoted, and `report` names each gate it
failed. The run's own `report.md` ends in a `Release` section that lists, for each candidate, every gate
with its decision and the reason (the sign test's counts, the unpaired share against
`max_unpaired_share`, the retention margin), read from `release.json`. An absorption that does not pass its gate makes no release, and the alias stays.
A promotion that names a project capability (`capability: NAME`) also holds each candidate to that capability's
acceptance criteria and retention limits, each requirement recorded with its evidence and listed in the report; a
candidate that fails one is not promoted ([evaluation reference](../reference/evaluation.md#capabilities)). A
promotion that does not require a target improvement (`requires: [retention]`) is held to the retention limits alone.
`splinter capability evaluate CAPABILITY --candidate RUN#STAGE --promote` writes such a promotion with the evaluations
it reads, with no recipe written by hand ([evaluation guide](evaluation.md#evaluate-a-candidate-on-its-capability-and-promote-it)).

## What a release is


A release is written once. Its manifest is kept in the experience database
(`<state>/expdb`) in canonical JSON - the base model and
its digest, the adapter digest, the parent release, the candidate, the new
datasets, the replay sample and the rehearsal with their digests, the training record
(brain's included), every gate number with the anchor suite's version and
digest, and `created_at` - and names the adapter file, which stays where the candidate
was kept, by content address under `<state>/artifacts/`. The manifest's
digest is the release id. An alias is a pointer in the same database that moves only
from the champion the gate measured against; `<state>/serving/<name>.json` is the manifest a
server follows for it, rewritten whenever it moves. `release
list` shows every release with its parent and aliases.

## Admit a run's release

`splinter release admit RUN --alias ALIAS` (or `RUN#STAGE`) takes a factory run's release of a promoted
adapter into the release store: the adapter is kept under its digest, the manifest's gate is the run's
promotion (`kind: factory`: the run, the release stage, the digest `champion:RUN` pins, the promoted
candidate's method, trainer, seed and parameters, the dataset stage with its product and what it was
built from, and the run's record of every evaluation of the candidate as written), and the alias moves
to it from the release it pointed at, so `rollback` moves back along it and a server following the alias
swaps onto it. A run measures only what its recipe asked for, so the manifest states no training
summary: a step count, record count or difference the run did not measure is absent, never `0`. The
release is restricted unless `--unrestricted` is given and its dataset's terms allow every use. The
release is named by the run's record, so admitting the same release again stores nothing new (it moves
the alias only when a process that admitted it died before it did). A run whose dataset read a
withdrawn session file, or came under a withdrawn grant, is refused; a release admitted before the
withdrawal is flagged by `release list` and listed by `withdraw affected`, like any other. A full
candidate's checkpoint is a directory of files and a release in the store is one file, so a run that
promoted a full candidate is refused here and leaves the run by `release export` or `publish model`.
`release list` names the run each admitted release came from. `splinter_sdk::release::admit::admit`
takes the same request (`AdmitRequest { run, alias, distribution }`).

Manifests are written as `splinter-release-v5`; a `splinter-release-v4` manifest (written before a run's
release could be stored) is still read as it was written and verifies against its id.

## Roll back

`splinter rollback ALIAS` moves an alias back to the release its current one was trained from;
`--to RELEASE` (an id or a unique prefix of its digits) names another earlier release: one the alias
pointed at before, or one its current release descends from. A release the alias never had is
refused, and so is one whose artifact is missing or no longer hashes to the digest it was released
under. The plan (from, to and the verified artifact) is shown first and the alias moves only on
approval: `--yes`, or `y` at a terminal; otherwise nothing moves and the command exits 2. A rollback
is one more move of the alias, so its whole history is kept (`moved` and `history` in `--json`), and
the manifest a server follows is rewritten as for any move. `splinter_sdk::release::rollback` takes
the same request (`RollbackRequest { alias, to, approved }`).

## Serve a release without Splinter

An adapter belongs to one base model. To serve a release without
Splinter, name that base - the manifest's `base_model` and `base_digest`
say which checkpoint it is - and the release's adapter, as the serve check
does:

```bash
brain serve --openai --checkpoint <base checkpoint> --adapter-manifest <state>/serving/<alias>.json
```

brain serves the adapter on that one Qwen3 base, as the model
`brain/qwen3`, and refuses to start when the base's digest is not the one
the adapter records.

`splinter release export RELEASE --out DIR` (an alias, an id or a unique prefix) writes an adapter
release as a directory that needs nothing of Splinter: `adapter.safetensors` (the adapter, checked
against the digest it was released under), `adapter-manifest.json` (the adapter, named relative to the
manifest, and its digest, for `--adapter-manifest`), `release.json` (the release's id and manifest:
base model and digest, parent, candidate, datasets, training, terms), `evaluation.json` (the gate it
passed, with every number) and a `README.md`. The files are written beside `DIR` and renamed into
place together, so an export that is interrupted never leaves a partial directory there; run it again
and it completes. `DIR` must be new or empty, or already hold this release's whole export (its adapter
hashing to the released digest), which is left as it is. Plain brain serves it under the adapter's
card id:

```bash
brain serve --openai --checkpoint <base checkpoint> --serve-adapters exports/default
```

A run's release of a full candidate (`method: full`, every weight trained; [training](training.md#full-fine-tune))
is exported the same way as the model brain loads on its own: the checkpoint's files at their places, each checked
against the digest the release recorded, and `checkpoint-manifest.json` naming every file with its SHA-256 (the
manifest's own SHA-256 is the export's digest, printed with it), beside `release.json`, `evaluation.json` and the
`README.md`. Plain brain serves the directory as a model:

```bash
brain serve --openai --checkpoint exports/vim
```

A single-file full checkpoint of the release store (a consolidation) is a base, served with `--checkpoint`, and is
not exported.

## Merge into the base

`splinter release merge RELEASE --out DIR` folds an adapter release into the base its generation sits
on through brain's `merge` job; brain installs the merged checkpoint in its model store. The weights
are checked against the digest brain reports, and `DIR/merged.json` relates the checkpoint to its
release, candidate, base and adapter. `merged.json` is written last: a `DIR` without it is an
interrupted merge, which the same command carries on (following brain's job when brain still holds it,
never asking for a second), and a `DIR` with it is answered from the record, its weights checked,
without merging again. What brain's merge job answered is kept in `DIR` before brain forgets the job, so a
merge whose job ended before `merged.json` was written adopts the checkpoint installed under its name, its weights
checked against the digest brain reported, instead of merging again. A full candidate's release holds every weight
already and is not merged.

## One quantized GGUF

`splinter release export RELEASE --out DIR --gguf TIER` writes a release as one quantized GGUF a runtime loads on
its own, through brain's `export` job (the conversion `brain quantize` runs; brain needs its artifact store): an
adapter release merged into its base by brain first as `release merge` does (into `DIR/merge`) and the merged
checkpoint exported; a full candidate's release, which needs no merge, published to brain's artifact store as a
manifest of its checkpoint's files and exported from that manifest's digest. The file is fetched into `DIR` and
checked against the digest brain reported, and `DIR/exported.json` relates it to the release, its candidate and the
merge and its weights' digest (or the checkpoint's manifest digest), with brain's account of the file (its tier,
architecture, tensors and how many were quantized). `TIER` is one brain's export takes: `Q8_0`, `Q4_0`, `Q4_1`,
`Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` or `Q8_K`. `exported.json` is written last: a `DIR` without it
is carried on by the same command (a recorded merge is not merged again; brain's export job is followed, or answered
from what it made, never asked for twice), and a `DIR` with it is answered from the record, the file checked. Another
release or tier is another directory. The workbench's Models view offers it as Export it as one quantized GGUF
(`:release-gguf TIER DIR`).

```bash
splinter release export default --out exports/default-q4 --gguf Q4_K
```

## A run's release

A name that is an existing directory, or holds a `#`, names a run's release: the run's champion's release (its
`outputs.release`, its only release, or its newest promotion) or the release stage `STAGE` of `RUN#STAGE`. It is
read like the store's: the champion's adapter (verified against the digest `release.json` records) with the base
its champion names and the digest brain reported training on, or a full candidate's checkpoint (every file verified
against the digest `release.json` records) with the base it was trained from, the promoted candidate's
method and parameters, every evaluation of it as the release judged it, and the terms of the dataset it was
trained on (unknown when it stated none; the release is made for unrestricted distribution only when those terms
allow it). An export's `release.json` holds the run's `release.json` with the run, the stage and the candidate's
record, and `evaluation.json` the evaluations of the promoted candidate; a merge folds the adapter into that base
in the model store. A release that promoted nothing keeps an earlier champion and holds no adapter of its own: it
is refused, and the release that promoted it is the one to name.

```bash
splinter release export runs/vim --out exports/vim
splinter release merge 'runs/vim#release-g2' --out merged/vim
splinter publish model runs/vim --repo OWNER/NAME --token-file ~/.cache/huggingface/token
```

To keep a running server on whatever an alias points at, give it the
manifest the release store rewrites whenever the alias moves (a release, a
rollback) instead of an adapter file:

```bash
brain serve --openai --checkpoint <base checkpoint> --adapter-manifest <state>/serving/default.json
```

The manifest names the adapter the alias points at and its digest, and is
replaced atomically; the server swaps onto the new adapter once the file
hashes to the digest and binds to its base, and keeps the one it has when it
does not. An alias at a full checkpoint names no adapter, so its manifest is
withdrawn.
