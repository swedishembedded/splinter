<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Distribution: immutable bundles on the Hugging Face Hub

Scope: publishing experience sets, datasets, candidates and signed aggregate verdicts as immutable, versioned bundles of private Hugging Face dataset repositories (`splinter publish`, `splinter_pipelines::hub`, `splinter-hub`) and ingesting them back at a pinned revision (`splinter experiences ingest-hf`).

## Status

Built and verified with a real publish and ingest (2026-11-19): `splinter-hub`
(a dataset-repository client with verified streaming download, LFS single and
multipart upload, JSON-lines commits); one tagged commit per bundle
(`splinter-<20 hex of the contents' SHA-256>`), republishing a no-op; the
repository's `private` flag read back before any upload; a typed `Withheld`
screen that refuses sealed, item-level and unsigned material before anything
is sent; `ingest-hf REPO@REVISION` resolving to a commit, hashing every file
and writing only through the stores' APIs. Specs in `hub_bundle`. Releases
go to model repositories too (`publish model`, `hub_model`): private by
default, public only on approval.

## Not started (outside this release)

- Release lineage in a bundle (releases, aliases, replayed records), so a
  candidate that continues a release can be published.
- Streaming the basic LFS transfer (it reads the whole file into memory).
- A signed manifest (today trust rests on the private repository and the
  pinned commit).
