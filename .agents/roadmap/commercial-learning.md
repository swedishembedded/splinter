<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Commercial learning: consent-bound intake, fail-closed training, withdrawal

Scope: what a session or execution record may be learned from - the consent a grant recorded (owner, scope, expiry, grant reference), the terms a session is taken in under, the refusal to train on data whose terms do not allow it, and the withdrawal record that keeps a withdrawn source or grant out of every dataset built afterwards (SE-SPEC-COMMERCIAL-001: SPL-001, SPL-003, SPL-007, SPL-008).

## Status

Built:

- **Consent in terms.** `splinter_core::terms::Terms` carries an optional
  `consent` (`Consent`: `grant_ref`, `owner_ref`, `scope` of `shared` or
  `tenant_only`, `expires_at`). Combining terms keeps the strictest scope, the
  earliest expiry, and the grant and owner only when every part names the
  same one; a part that states no consent counts as `tenant_only`. Terms with
  no consent serialize exactly as before, so no stored source changes its id.
  `Terms::permits_at` refuses training once the consent has expired.
- **Terms on session intake.** The usage record a session's producer files in
  `extra.sven.usage_record` (`training: true|false`, `terms` as the grant
  reference, and optionally `owner_ref`, `scope`, `expires_at`; absent means
  owner-only and no expiry) is read by
  `splinter_core::session_grant::usage_terms`; an unreadable record, or an
  allowance with no `terms`, refuses the session. A session
  with no record is `unknown`. The operator states their own sessions with
  `--usage-policy` on `session add`, `absorb` and `experiences
  ingest-sessions` and `usage_policy` on `dataset.sessions`; a policy only
  narrows a record. `session add` sets `Source.terms`; `ingest-sessions`
  states them in an `Intake` annotation on every experience (an experience
  carries no source); `dataset.sessions` sets `DatasetProduct.terms` and
  `sources` (the digest of each session file). Datasets take the most
  restrictive terms of their sessions; a stored session or observed
  experience with no stated terms is read as unknown.
- **Fail closed.** `store_dataset` (a dataset to train on) and `model.train`
  (the dataset and each replayed dataset) refuse data whose stated terms do
  not allow training, naming the terms and how to state them
  (`splinter_core::terms::training_refusal`). Unknown terms refuse only when
  they come under a consent, which every recorded session's do
  (`session_grant::unstated_session`); data no source states terms for (tasks a
  campaign generated itself) is not refused.
- **Withdrawal.** `splinter withdraw grant|session|source|list` records a
  `Withdrawal` (`splinter_core::withdrawal`; a document in the experience
  database's workspace, never rewritten). A dataset built from the experience
  database leaves out every experience whose intake statement is under a
  withdrawn grant or names a withdrawn session file, or whose evidence is in
  a withdrawn source, and counts them as the `withdrawn` exclusion. A
  `dataset.sessions` stage takes `withdrawn_grants` and `withdrawn_sessions`
  and does the same. A withdrawal removes nothing already built: earlier
  datasets and models keep what they hold.

- **Tenant separation.** `splinter tenancy tenant OWNER-REF|shared` stores the
  rule a state root takes data in under (`splinter_core::consent::Admission`,
  a pointer in the root); `session add`, `absorb` and `experiences
  ingest-sessions` check it for every session and refuse one the root does not
  admit. It is set once. A root with no rule admits anything.

Decisions taken here:

- The reader follows the record sven writes (`UsageRecord` in sven's
  harness: `training` as a boolean, `terms` as the grant reference), not its
  types; its spec is built from sven's own test literal. The earlier draft
  shape (`extra.sven.usage`, `training: allowed|denied`, `grant_ref`) was never
  produced, so every real session read as unrecorded and was refused training
  until the reader followed the producer.
- A document or repository with no stated policy is an unread licence:
  unknown terms with no consent. As before it stops an unrestricted release
  and not training (a forbidden document is rejected at intake). Making an
  unlabelled document corpus fail closed would break every first-run recipe
  and is the owner's decision, not taken here.

## Finish for release

- Factory runs take withdrawals as stage parameters; the controller is not
  given the state root, so a recipe cannot read the withdrawal record on its
  own. Giving `Services` the withdrawal record removes the parameters.
- A dataset made before a withdrawal can be found by its grant only through
  the sources it names (`DatasetProduct.sources` for `dataset.sessions`); the
  index from a grant to the datasets, candidates and releases made from it
  (SPL-008, and deletion lineage) is not built.
- `dataset.sessions` reads session files and has no state root, so it does not
  check the root's rule.
- Not started: redaction for customer-marked records, outcome and feedback
  intake, deletion lineage and retrain-from-base.
