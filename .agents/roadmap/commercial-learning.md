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
- **Grant lineage (SPL-008).** `splinter_pipelines::lineage::affected` (CLI
  `splinter withdraw affected grant|session|source`) walks the lineage graph
  down from every stored source and observed experience a grant, session file
  or source covers and lists the datasets, candidates and releases made from
  them, withdrawn or not. Derived from the stores on every call, so it holds
  for datasets made before any withdrawal (`splinter-pipelines/it`
  `commercial_lineage`).
- **Customer redaction (SPL-004).** A session carrying a host's usage record
  is a customer's: `splinter_knowledge::capture::read_session` (the one reader
  `session add`, `experiences ingest-sessions`, `absorb` and the factory's
  session stages share) removes its secrets whatever the reader asked and runs
  `splinter_data::pii::Scrubber` over what was said and done (messages,
  reasoning, call arguments, results, notes; structural fields are left, a
  timestamp has a phone number's shape). The detectors' version and counts are
  recorded as `PiiScrub` in the source's origin and in each observed
  experience's intake statement; the usage record itself is never rewritten.
  Canaries (a key, an email, a personal number, a phone number) are shown absent
  from the stored parts (`splinter-knowledge/it` `customer_scrub`) and from a
  dataset built through intake (`observed_intake`). Redaction stays opt-in for
  sessions with no record.
- **Outcome and feedback intake (SPL-005, SPL-006).** An execution directory
  (`trajectory.json` with `summary.json`, `feedback.json`, `trace.jsonl`,
  `audit.jsonl` beside it; `splinter_core::host_review`) taken in by
  `experiences ingest-sessions` adds a `host/verification` verdict from the
  gates (citing the trace and audit log by digest), a separate
  `host/acceptance` verdict from the customer's decision (the review period's
  auto-acceptance abstains), and a `host/correction` bad label with the
  correction on each corrected step, mapped from the session's step id to its
  stretch (`splinter-pipelines/it` `host_review`). This is the structured
  correction source for customer data; the DX-3 judge for a person's
  unstructured later turns stays open in `developer-experience.md`. The
  factory's sessions input reads the same records
  (`splinter_knowledge::capture::host_review`, through
  `splinter_factory::session_files::read_session`): `dataset.sessions` puts
  the verdicts and correction labels on its experiences, so a corrected action
  is not trained on, never reads the summary or review as a session, and
  leaves out a session whose review cannot be read as `review_unreadable`
  (`splinter-factory/it` `sessions_review`).
- **Held withdrawn data (deletion lineage).** `splinter_pipelines::withdrawals::Held`
  walks up from a dataset (its experiences' intake statements and evidence,
  its source contents) or a release (its datasets, rehearsal, parent and
  replayed releases) to what a withdrawal names. `train` refuses a dataset
  that holds withdrawn data and refuses to continue a policy pinned to a
  release that does, naming it and the way on (a dataset built again,
  training from the base); `release list` flags such a release
  (`holds_withdrawn`). Nothing is unlearned or claimed to be
  (`splinter-pipelines/it` `commercial_lineage`).
- **Signed-only promotion (SPL-012).** A `promotion` with `require_signed:
  true` counts an evaluation of a required purpose only as a protected
  plan's verified, signed verdict; an unprotected plan's result leaves the
  candidate `unsigned` (`splinter-factory` release spec). The examiner may
  answer with bench's release verdict (`bench.release/1`): it verifies as the
  candidate's absolute verdict (its configuration's adapter is the
  candidate, no predecessor is compared, `holds` is the outcome, the level is
  the criterion's), so a protected plan can run one of bench's commercial
  suites (`commercial-leads`, `market-research`, `document-extraction`,
  `knowledge-refinement`, `specifications`, `engineering-delivery`) through its
  `exam.<suite>` operator (`splinter-eval/it` `promotion_gate`). A release
  verdict carries no paired gain, so it decides a target or transfer purpose;
  a retention purpose it measures stays inconclusive.
- **Cost per candidate.** `splinter_factory::query::costs` (CLI `splinter
  query costs RUN`) reports, for each candidate an evaluation measured, its
  training stage's devices (device-seconds, wall time) and its arm of every
  evaluation summed (trials, tokens, provider cost, seconds), the input of a
  product's contribution calculation; a total any trial did not record is
  absent, and a protected evaluation's trials stay the examiner's
  (`splinter-factory/it` `candidate_costs`). Pricing device-seconds is the
  host's.
- **Factory releases in the release store (SPL-013).** `splinter release
  admit RUN --alias ALIAS` (`splinter_pipelines::release::admit`) keeps a
  run's promoted adapter as an artifact and stores a `splinter-release-v5`
  manifest whose gate is `ReleaseGate::Factory` (the run's promotion as
  `release.json` records it: run, stage, pinned record digest, method,
  trainer, seed, parameters, dataset stage, product and sources, every
  evaluation entry as written) and whose `training` is absent: a factory
  run states no `TrainingSummary`, so nothing it did not measure becomes a
  number. The alias moves by compare-and-set, so `rollback` and the served
  manifest cover it; admitting again stores nothing new. A run trained on a
  withdrawn session or grant is refused; one admitted earlier is flagged by
  `release list`, found by `withdraw affected` and not continued
  (`splinter-pipelines/it` `factory_release`). Stored-state contract: v4
  manifests are read as written (their shape is v5's with a training
  summary and no factory gate, which the reader checks) and verify against
  their id; only v5 is written (`splinter-orchestrator/it` `releases`). A
  full candidate (a checkpoint directory) is refused: the store keeps one
  file per release.
- **Erasure of withdrawn data (SPL-008, section 12.6).** Decision
  `.agents/decisions/0003-withdrawn-data-is-erased-on-request.md`.
  `splinter withdraw erase [--apply]` (`splinter_pipelines::erasure`) lists,
  then erases, what every withdrawal covers: the covered sources (session
  copies and their part content), the experiences taken in under it or
  grounded in such a source (entity, graph projection, attempt and every
  record of it, and the evaluations of those), and the records files of the
  datasets that held them (deleted and written off as erased, manifests
  kept). The database primitive is `splinter_expdb::Database::erase`: every
  segment and blob pack holding an erased record or an entry only erased
  records reach is rewritten without it in one manifest, a blob a surviving
  record reaches is kept, every pin is moved to the head, history is
  checkpointed and the replaced files are deleted at once; a packed database
  is then repacked (`Workspace::erase`). Shown: the erased record and its own
  blob are in no file on disk, a shared blob and a pinned snapshot still read,
  verification is sound (`splinter-expdb/it` `erasure`); the withdrawn
  customer's words are in no file under the state root, the other grant's
  session, experience and source read, the dataset manifest stays, the
  release stays listed and flagged, erasing again finds nothing
  (`splinter-pipelines/it` `erasure`). Each erasure stores an
  `ErasureRecord` (`splinter_core::withdrawal`: the erased sources' ids,
  terms and part content digests, the erased experiences' ids, intake
  digests and terms and evidence sources; no content) beside the
  withdrawals before it erases, and lineage reads it: `withdraw affected`
  lists the same sources, experiences, datasets, candidates and releases
  after the erasure as before, by grant and by source.
- **Deleting a flagged release's artifact (section 12.6).** `splinter
  release delete-artifact RELEASE [--apply]`
  (`splinter_pipelines::erasure::delete_artifact`) says which artifact of a
  release that holds withdrawn data it would delete, the candidates with the
  same file and the aliases pointing at it; with `--apply` it deletes the
  file and writes it off as erased. Refused for a release that holds none,
  or when a release that holds none keeps the same artifact. `release list`
  and lineage read manifests and candidate records only (a written-off
  artifact is listed as deleted, not an error); the report states that
  nothing is unlearned (`splinter-pipelines/it` `erasure`).
- **Factory runs know the withdrawals.** `Services::withdrawals` carries the
  state root's withdrawal record into a run's controller (`splinter_sdk::
  factory::withdrawals_of`, given by `carry_out` and `play`). A
  `dataset.sessions` stage leaves out every session it covers, and the
  sessions covered are part of its identity, so a new withdrawal of one of
  them rebuilds the dataset and an unrelated one changes nothing; `model.train`
  refuses a dataset (and a rehearsed one) whose sources or grant a withdrawal
  covers, including one a repository's own operator built from a withdrawn
  session file; the run refuses a `champion:RUN` whose release's dataset does,
  whether served or continued (`splinter-factory/it` `sessions_terms`).
- **Improvement selection before training (section 12.4).** `improve` has
  a retrieval arm (`InterventionSpec::Retrieval`, `kind = "retrieval"`):
  `solving::solve_tasks` takes per-task passages (`SolveRequest::passages`,
  shown before the instruction, in a workspace through
  `WorkOptions::passages`), and `SolveArms` gives each task what retrieval
  over the arm's sources finds for its own instruction, the library's
  making its one-time cost. The arms that train nothing are measured before
  any trained candidate, and the report's `training`
  (`splinter_core::improvement::TrainingPrecondition`) is permitted only when
  a harness or retrieval arm was measured and the rule over the arms that
  train nothing changes nothing; `improve --decision FILE` writes it as a
  `splinter.improvement-decision/1` file, and a `model.train` stage's
  `improvement: FILE` (pinned with the run's inputs) refuses the recipe at
  resolve unless it permits training (`splinter-pipelines/it` `improve`,
  `splinter-factory/it` `improvement_precondition`).
- **Manual page.** `docs/concepts/customer-data.md`: availability, limits,
  deletion behaviour and the statement that nothing is unlearned.

Decisions taken here:

- The reader follows the record sven writes (`UsageRecord` in sven's
  harness: `training` as a boolean, `terms` as the grant reference), not its
  types; its spec is built from sven's own test literal. The earlier draft
  shape (`extra.sven.usage`, `training: allowed|denied`, `grant_ref`) was never
  produced, so every real session read as unrecorded and was refused training
  until the reader followed the producer.
- Consent applies to recorded sessions only (coordinator decision,
  2026-12-15). A document, repository or command an operator adds with no
  stated policy keeps training as before: it is an unread licence, unknown
  terms with no consent, which stops an unrestricted release and not
  training (a forbidden document is still rejected at intake). Only a
  session, whose producer can state consent when the execution happens, is
  refused training while its terms are unknown.

## Test status

- Four `splinter` specs that failed after sessions began stating terms were
  run on the commit before (`1687e5ad`) under the same shared-node load, with
  `TMPDIR` on a scratch directory outside any git repository: the
  `tui_journey` pty journeys fail there too (seven of them, the demo screen
  not shown in time) and so does `documents_cli`'s killed-run resume (the run
  did not reach the student in 120 s). At the current head the killed-run
  resume passes run alone (500 s) and fails under load. They are timing
  failures of a loaded node, not of the change.
- `jobs_cli`'s wall-clock spec passed on both commits; its margin (15 s
  against a 30 s sleeper) was too thin for a loaded node, so the sleeper now
  sleeps 600 s and the bound is judged against half of that.
- The `timeline_*` specs of `splinter-pipelines` need a `brain` binary on
  `PATH` and fail with that message without one.

## Finish for release

- `dataset.sessions` still takes `withdrawn_grants` and `withdrawn_sessions`
  beside the record its controller is given; removing them is removing a
  recipe parameter, which needs a decision record first.
- `affected` covers the state root's stores. A factory run's own datasets
  and releases are found through `DatasetProduct.sources` (the session files)
  only; the factory's run index does not feed the lineage graph.
- The factory stage records the scrub, the number of reviewed sessions and
  corrections that named no kept step in no product field.
- `dataset.sessions` reads session files and has no state root, so it does not
  check the root's rule.
- Erasure does not reach replay or rehearsal sample files of a training
  run, or a factory run's own products (its dataset under the run
  directory). `release delete-artifact` deletes the artifact in the release
  store; other commands that read a release's file (`release export`,
  `merge`, `rollback` to it) refuse it as written off.
- A recipe naming `champion:RUN` reads the run, not the release store, so a
  champion is held to the withdrawals its controller knows, not to the
  store's `Held` walk.
- A full candidate's release cannot be admitted to the release store, which
  keeps one file per release; it leaves the run by export or publication.
- Improvement selection: the decision file names the capability and task
  set it was measured on, and `model.train` does not check that they are
  the recipe's (a recipe's datasets name no capability). `improve` runs in
  the state root, not as factory stages: one intervention interface and one
  execution path for both is SC-2 in `engineering-cleanup.md`.
- A recipe for each bench suite (protected plans on `exam.<suite>` with
  `require_signed: true`) belongs to the recipe repository that holds the
  operators; no suite has a sealed exam or a met criterion yet (bench's
  ledger), so none is written here.
