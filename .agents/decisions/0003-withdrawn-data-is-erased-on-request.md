<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 0003: Withdrawn data is erased on request

## Status

Accepted.

## Context

A withdrawal (`splinter withdraw grant|session|source`) is an appended
record: every dataset built after it leaves the withdrawn data out, and a
dataset or release that holds it is flagged and never trained on or
continued. Nothing already stored changes, because two laws forbid it: an
experience is immutable, and stored state is content-addressed, so a stored
id must keep naming the same bytes. The bytes of a withdrawn session stay on
disk: in the source that copied it, in the experiences taken in from it, in
the records files of the datasets built from them, and in every database
snapshot a dataset pins.

A customer who withdraws consent (SE-SPEC-COMMERCIAL-001, SPL-008 and the
deletion requirement of section 12.6) is owed more than exclusion: the
stored copies of what they withdrew are to be deleted. This decision removes
one capability for one case: reading a withdrawn record back after it was
erased.

## Decision

`splinter withdraw erase` erases what every recorded withdrawal covers. Without
`--apply` it only lists what would be erased; with it, it erases.

What is erased, physically (no file under the state root holds it after the
command returns):

- The stored session bytes: every source a withdrawal covers (by its id, or
  by the grant its terms name), its record and the content of its parts.
- The derived experiences: every experience whose intake statement is under
  a withdrawn grant or names a withdrawn session file, or whose evidence is
  in a withdrawn source; its record, its graph (the attempt and every record
  of it, which hold the messages), and every annotation of it (evaluations
  of an erased record go with it).
- The dataset shards: the records file of every dataset that held such an
  experience or a withdrawn source's content.

A blob that an erased record names but a surviving record also reaches
(identical content is stored once) is kept, and counted. Every database pin
is moved to the head after the erasure, so a dataset's pinned snapshot
reads everything it read before except what was erased; the replaced files
are deleted at once, and a database in the packed layout is repacked, which
copies only what is live.

What is kept:

- The withdrawal records themselves.
- Lineage metadata without content: a dataset's manifest (experience ids,
  source digests, counts, terms), a release's manifest, the lineage graph's
  nodes, record ids and content ids in index files. An erased artifact
  (a dataset's records file, a release's adapter) is written off in the loss
  ledger with the reason, so every later use of it is refused with its
  digest, and verification does not report it as missing.

Releases trained on withdrawn data are flagged (`release list`), never
continued, and their artifacts are deleted on request (written off like a
dataset's records file). Nothing is unlearned and nothing claims to be: a model
trained on the data is left behind, not edited; the way on is a model trained
from the base on a dataset built after the withdrawal.

Archives taken before the erasure (`splinter state archive`) and copies
outside the state root are outside what the command can reach; it says so
in its report.

## Consequences

The immutability law keeps one stated exception: an erased experience is
gone, not rewritten, and its id names nothing afterwards. A read of an
erased experience, source or artifact fails as not found (or, for an
artifact, as written off). A dataset whose records file was erased cannot be
trained on; it is rebuilt, which leaves the withdrawn data out.

The erasure takes records out of the database files one segment and one
blob pack at a time, publishing the rewritten files in one manifest, so a
crash leaves either the old files or the new ones. It must not run beside
another process that compacts the same database (a compaction can copy an
erased record back; the command scans again and fails if one persists) and,
for a packed database, beside any process using the state at all, as `state
pack` requires.
