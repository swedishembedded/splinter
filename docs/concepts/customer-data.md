<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Learning from customer executions

Splinter can improve a model from the executions a host ran for its customers: the agent's session, the run's
verification and the customer's review. This page says what is available, what it is limited to, and what happens when
a customer takes their data back. The commands are in [agent sessions](../guides/agent-sessions.md).

## What is available

- **Consent travels with the record.** A host writes a usage record into each execution's trajectory when the execution
  happens (`extra.sven.usage_record`: `training` and the `terms` reference that granted it, optionally `owner_ref`,
  `scope` and `expires_at`). A session with no record is never trained on; a record that refuses training, cannot be
  read, or allows training without naming its terms is not trained on either. Nothing about consent is assumed or
  reconstructed later.
- **Training fails closed.** Every dataset takes the most restrictive terms of what it holds, and `model.train` and the
  dataset stores refuse data whose terms do not allow training, including consent past its `expires_at`. Documents,
  repositories and commands an operator adds keep their own rule: with no stated policy they can be trained on, and a
  release made from them stays restricted.
- **Customer records are redacted.** Secrets are removed from a session that carries a usage record whether or not
  redaction was asked for, and personal data in what was said and done is replaced by typed placeholders. The record keeps
  the detectors' version and the counts of what was replaced.
- **Tenants are kept apart by state root.** `splinter tenancy tenant OWNER-REF` makes a state root take in one owner's
  data only; `splinter tenancy shared` makes it take in only what may improve the shared model.
- **Outcomes become evidence.** The gates a run passed and the customer's acceptance or rejection are two separate verdicts
  on the execution, and each correction the customer made labels the step it corrects.
- **Lineage answers "what holds it".** `splinter withdraw affected grant GRANT-REF` lists every dataset, candidate and
  release made from a grant's data, whether or not it has been withdrawn.

## Limits

- Splinter does not keep the originals. It stores a redacted copy pinned to the original by the SHA-256 of its bytes; the
  host keeps the execution as it happened.
- The personal-data detectors find structure (check digits, known prefixes, address shapes), not every way a person can
  be described. Treat them as a filter, not as proof that nothing personal remains.
- A model trained on customer data is evaluated and released like any other: only on held-out evidence, and a release
  can be held to examiner-signed verdicts. A result is not claimed until it is measured.
- Outcome records are read by `experiences ingest-sessions`; the factory's `dataset.sessions` stage reads the session
  and its usage record but not the summary or the review.

## Taking data back

`splinter withdraw grant GRANT-REF` (or `session FILE`, or `source ID`) records a withdrawal. From then on:

- every dataset built leaves out what the withdrawal names and counts it as `withdrawn`;
- training refuses a dataset built before the withdrawal that still holds such records, and refuses to continue a release
  trained on one; `release list` marks such a release, and the way on is a dataset built again and training from the
  base model;
- what was built before stays as it was until it is erased (below): a withdrawal is a record beside the data, never an
  edit of a stored experience, dataset or release.

`splinter withdraw erase` lists what every withdrawal covers that is still stored: the sources that copied a withdrawn
session, the experiences taken in under it (or grounded in a withdrawn source), the datasets whose records file holds
either, and the releases trained on such data. With `--apply` it erases the sources, the experiences (with their graph
and annotations) and those records files physically: afterwards no file under the state root holds what the session
said. A blob a surviving record also holds (identical content is stored once) is kept. The withdrawals stay, and so does
lineage metadata without content (a dataset's or release's manifest, record ids); an erased records file is written off,
so a dataset built from it can no longer be trained on and is rebuilt instead. Releases are listed and left in place.
Archives taken before, exports and published models are outside the state root and keep what they hold. Run it with
nothing else using the state: a database in the packed layout is repacked, as `splinter state pack` does. Each erasure
records what it took out as lineage metadata without content (the ids of the erased sources and experiences, the grant
terms, session digests and part content digests they were matched by), so `withdraw affected` answers after an erasure
exactly as before it, and `release list` still flags a release trained on them.

`splinter release delete-artifact RELEASE` says which artifact (an adapter or a checkpoint) of a flagged release it
would delete, which candidates have the same file and which aliases point at the release; with `--apply` it deletes the
file and writes it off as erased, so every later use of it is refused with its digest. It is refused for a release that
holds no withdrawn data. The release's manifest stays: `release list` shows it as flagged with its artifact deleted, and
it keeps its place in the lineage. A server following an alias that points at it can no longer load it; move the alias
first (`splinter rollback ALIAS`).

**Splinter does not unlearn.** A model that was trained on withdrawn data still holds what it learned from it; no
operation on its weights takes that back, and Splinter never claims one does. Withdrawn data leaves the models only when
they are replaced by a model trained from the base on datasets that no longer hold it, which is what the refusals above
lead to. Erasing the stored data does not change that: it removes the copies, not what a model learned from them.
