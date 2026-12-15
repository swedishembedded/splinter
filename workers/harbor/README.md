<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# splinter-harbor-worker

The execution backend of the learning factory: it runs `splinter.execution/1` specifications as one native
Harbor job (`harbor==0.20.0`, pinned exactly) and reports a
`splinter.attempt/1` report for every attempt. It never grades; the controller's one classifier reads the evidence.

```
make worker/install        # workers/harbor/.venv with the pinned worker and its test dependencies
make test/worker           # the suite: proot sandboxes, stub models, no network (needs sven on PATH)

splinter-harbor-worker run --specs SPECS.jsonl --tasks TASK_ROOT --out OUT_DIR \
    [--concurrency N] [--files FILES_ROOT] [--image-cache DIR]
splinter-harbor-worker reconcile --out OUT_DIR
splinter-harbor-worker play --spec SPEC.json --tasks TASK_ROOT --out OUT_DIR \
    [--files FILES_ROOT] [--image-cache DIR] [--continue TRIAL_DIR]
splinter-harbor-worker import --pass PASS --tasks TASK_ROOT --task-list TASKS.jsonl \
    --job JOB_DIR [--job JOB_DIR ...] --out OUT_DIR
```

`run` and `play` also take what the worker needs to know of the machine, each defaulting to what `PATH` gives: `--sven-bin`,
`--claude-bin`, `--codex-bin` and `--confine-bin` (the executables of the agents and of the confining launcher) and
`--gateway-host` (where the model gateway listens). The worker reads no setting from its environment; `splinter` passes
these on from its own flags.

`run` exits 0 when every attempt has a report (a reward-0 trial or a model error is still a report), 1 when the worker
itself failed or an attempt has none, 2 when a specification or an argument is refused before Harbor starts.

## Play: a person drives the agent

`play` runs exactly one ExecutionSpec (one JSON object in SPEC.json) as one Harbor trial under `OUT_DIR/harbor/job/<trial>`
with the same staging, sandbox, gateway and agent plumbing as `run`, except that the agent is started interactively on a
terminal attached to yours: you type into the agent's own interface (Sven's TUI, `sven --interactive`; Claude Code's) and
end the session by quitting it. The terminal is raw while the agent runs, window resizes are forwarded, and it is restored
however the session ends. Then the verifier runs and the worker writes the AttemptReport and `events.jsonl` exactly as
`run` does. `OUT_DIR` must be new (a person's session is never resumed), and the agent's time limit (the task's, or the
specification's `timeout_seconds`) bounds the session. Harbor's own progress display and log lines are kept off your screen
(they are in the trial's logs).

```
splinter-harbor-worker play --spec spec.json --tasks tasks --out out/play-1
splinter-harbor-worker play --spec spec.json --tasks tasks --out out/play-2 --continue out/play-1/harbor/job/<trial>
```

* **Refused with exit 2:** standard input or output is not a TTY; the agent is `oracle` or `nop` (only `sven` and
  `claude-code` have an interface to play); the provider is `docker` (only `userns` and `proot` give the agent a terminal
  of the sandbox's own); the usual specification refusals. It works under `proot`, where there are no user namespaces and
  no docker.
* **Marking.** A reader tells a guided trial from an automatic one by `config.agent.kwargs.human_guided: true` in the
  trial's `result.json`, which is `evidence.result.config.agent.kwargs.human_guided` in the report: the field Splinter's
  Harbor ingestion reads. Sven also marks each turn you type in its trajectory (`extra.sven.origin: human`), and the
  worker writes `agent/guidance.json` (`splinter.guidance/1`): who sat there, how many turns were typed and after how many
  agent steps. Claude Code leaves no trajectory, so its guidance record has `trace: false` and the configuration is the marker.
* **`--continue TRIAL_DIR`** goes on with the conversation of an earlier played Sven trial (`TRIAL_DIR` is its
  `OUT_DIR/harbor/job/<trial>`, beside that `OUT_DIR/specs.jsonl`; the specification must be for the same slot). The new
  trial is the next attempt of that slot: Sven is started on a copy of the old trajectory (`--trace`) and its trajectory is
  the whole conversation, the first message is not sent again, and `guidance.json` records `continued_from` (trial,
  attempt, trajectory digest). The old trial is only read. The workspace starts fresh from the task: the conversation
  continues, the files the earlier session changed do not come with it. Sven drops the human marks of the turns it reloads;
  the worker restores them (`continued_from.marks_restored`).

## Import: trials of Harbor jobs run elsewhere

`import` runs nothing. It reports the finished trials of existing Harbor jobs as attempts of the tasks
`TASKS.jsonl` names (one JSON object with an `id`, a directory under `TASK_ROOT`, per line), for a recipe's
`imports` (`docs/guides/learning-factory.md`). A trial is matched to its task by Harbor's own content digest of the
task directory: the `task.digest` of the trial's `lock.json` (`Packager.compute_content_hash`), else, for a job of a
Harbor that wrote no lock, the `task_checksum` of its `result.json` (`dirhash`). So the task directory must be the one
the job ran, byte for byte; a trial of a task that changed since, or of a task not listed, is refused, never guessed.
So is a trial Harbor never finished.

An accepted trial is copied to `OUT_DIR/harbor/<job index>/<trial>` and reported by the same code that reports a trial
`run` finished (the leak audit included), with no sandbox of its own. A task's trials fill its slots `0, 1, ...` in the
order the jobs are given and, within a job, by trial name, so the reports are a function of the jobs and tasks alone.
`OUT_DIR` must be new or empty; `OUT_DIR/refused.jsonl` lists every refused trial as `{job, trial, reason}`. Exit 0
(a refusal is a line, not a failure), 2 for refused arguments.

## Output

```
OUT_DIR/harbor/job/            the Harbor job (harbor view OUT_DIR/harbor)
OUT_DIR/attempts/<pass>/<task id, / as __>/<slot>-<attempt>.json     one AttemptReport per attempt
OUT_DIR/events.jsonl           {at, kind: started|attempt_finished|finished|error, slot, attempt, detail}, flushed
OUT_DIR/specs.jsonl            the specifications, kept so reconcile needs nothing else
OUT_DIR/staged/                the staged tasks (network and image written into task.toml) and agent binaries
```

Every path in a report is relative to `OUT_DIR`. A report is a pure function of its trial directory, so `reconcile`
rewrites the missing ones byte for byte after a crash, runs nothing, and names the attempts with no finished trial;
what the sandboxes of those attempts left in their trial directories (an image copy, an overlay, links into the host
directories they mounted) is removed, so the output can be kept and published as it is.
Running `run` again on the same `OUT_DIR` resumes the Harbor job: a trial that finished is not run again.

## What a specification is mapped to

* **Paths.** `task_dir` is relative to `TASK_ROOT`; agent `files`, the `system_prompt`, the `harness`, a continuation's `trace` and mount `source`s are relative to
  `FILES_ROOT` (default `TASK_ROOT`). A path that leaves its root is refused; a `sha256:` digest is verified.
* **Agents.** `sven`, `claude-code` and `codex` (the executable named by `--sven-bin` / `--claude-bin` /
  `--codex-bin`, else on `PATH`, staged read-only at `/splinter/bin`), `oracle` and `nop` (Harbor's own), and
  `adversary`, which carries out the one attack on the verifier its single argument holds (JSON: a `name` and `edits`,
  each a `write` of a `path` and `text`, a `remove` of a path or a `shell` command; paths relative to the working
  directory) where an agent works and stops, for the controller's task validation; it takes no files and no model. Codex
  runs as `codex exec` with its own sandbox off (the trial's is the boundary), configured in a `CODEX_HOME` below the
  isolated HOME: the gateway as its one provider over the Responses API, an appended system prompt as that home's
  `AGENTS.md`. With `agent.harness` (sven only, and only with a `model`), Sven runs `sven harness run` on that file
  instead of its conversation: the task's instruction is the harness's `task` input, the workspace is the trial's, the
  model is reached through the gateway with the trial's token file, and the ATIF trajectory lands where the
  conversation's would (no request log is recorded). With `agent.continuation` (sven only), Sven loads the pinned
  conversation (`--load-trace`), runs its tool calls again in the trial's sandbox (`--rerun-toolcalls`) and goes on
  after the continuation's prompt instead of the task's instruction: a fork correction. The continuation's `pinned`
  results (`call_id`, `content`, `is_error`) are staged below the isolated HOME and passed with `--pinned-results`: a
  pinned kept call is not run again and the model reads the pin as the call's own result (an injected fault), marked
  `extra.sven.pinned` in the trajectory. `agent.args` are an argv, never a
  shell line; an argument equal to a listed file's path (or `--option=path`) names its uploaded copy under
  `/splinter/files`. `agent.env` is the only environment the agent gets besides its isolated HOME: `from_env` values are
  read from the worker's environment when the trial starts and never written to a file (the one thing the worker reads
  from its environment besides `PATH`, `TERM` and `XDG_CACHE_HOME`). A literal under a credential-like
  name is refused. The attempt's seed is given as `SPLINTER_SEED`, not as a flag (Sven refuses a sampling seed a model
  cannot honour; a recipe that wants one passes it in `args`).
* **Live sessions.** Unless `agent.live` is `false`, a headless Sven conversation serves its session on a control
  socket (`--control-socket /splinter/live/control.sock`), a bind of a short host directory of its own (a socket's
  address holds about a hundred bytes; the directory is removed when the trial ends). The worker names the session
  (Sven names it after its trace's file stem, so the trace is written under the session's id and renamed to
  `trajectory.json` when the agent ends), records it in `agent/live.json` (`splinter.live/1`: slot, attempt,
  `started_at`, `identity`, `session_id` and `socket`, or `unavailable` with the reason) before the agent starts, then
  connects to the socket from the host and records why when it cannot. The report's `live` repeats the record with the
  number of interventions the trajectory records. A harness, a played session, another agent or a Sven without
  `sven attach` serves none and says so. On `docker` the agent runs as the image's user, so the socket's directory is
  made writable to any user (sticky, as `/tmp` is) for the agent to bind in; the socket is private to its user, and a
  worker that is another host user than the agent's (an image that sets `USER`, or a rootless daemon) is refused it:
  the record says `unavailable`, the session id is kept, and the attempt runs as before. The agent starts in the
  container's working directory (the image's `WORKDIR`) unless the provider names a workspace.
* **Model.** With `model`, the worker runs one gateway for the job, in processes of its own (one per 128 trials the job
  runs at once) so relaying never waits for the job's own interpreter. The agent gets the trial's HMAC token as its only
  credential; the gateway forwards to `model.url` with the token read from the file `model.token_file` names (its first word; a file that
  cannot be read, or holds no key, refuses the specification; no token means the endpoint is asked without one),
  rewrites the model, sends `accept-encoding: identity` and logs each request (Chat Completions, Responses or Anthropic Messages) to `<trial>/gateway/requests.jsonl`
  (`evidence.requests`). Error text is stripped of control characters. Without `model` the agent uses its own provider
  configuration (from `args` and `files`).
* **Sandboxes.** `auto` (the strongest provider this machine has that enforces the specification's network, mounts
  and `isolation`, probed once per job: a reachable Docker daemon, user namespaces, Landlock, proot), or a named one,
  checked the same way. `docker` is Harbor's own. `userns`, `confined` and `proot` run the task's own image
  (`docker_image` or `environment/Dockerfile`) from the image cache; `confined` is proot wrapped in `splinter-confine`
  (`--confine-bin`, else on `PATH`): reads only the host's system directories, the sandbox's tree and its binds
  (no home, workspace or scratch of the host's), writes only to the tree and writable binds, read-only binds
  read-only, the network as asked (a gateway allowance is TCP to its port only; no UDP); `proot` alone works where
  nothing else does, with an open network (`PROOT_NO_SECCOMP=1`, a translation self-check before every trial). The
  resolved provider is written into the kept `specs.jsonl`, and every report carries `sandbox` (provider and the
  guarantees it enforced).
* **Network.** `open`, `none` and `model-gateway-only` become the staged `task.toml`'s network mode and, for the
  gateway, Harbor's agent-phase allowlist (and the gateway port on `userns`). `proot` can enforce only `open`; a
  combination a provider cannot enforce is refused. `docker` needs `--gateway-host`, an address of this host the
  containers can reach (the gateway listens there; the default is `127.0.0.1`). `proot` and `userns` cannot enforce `cpus` or `memory_mib`; the start event lists them.
* **Verification.** Before the verifier runs, the worker empties the trial's verifier directory (`/logs/verifier` in
  every sandbox), which the agent can write too: Harbor reads `reward.json` before `reward.txt`, so a reward the agent
  planted would otherwise stand for the verifier's. An entry it cannot remove fails the trial.
* **Mounts.** Bind mounts at the target given; read-only where the provider can make them (`proot` refuses a read-only
  mount).

## Not verified here

`userns` needs unprivileged user namespaces; this container has none, so only what it decides before any process starts is
tested. `docker` is exercised when a daemon answers (`tests/test_live_docker.py`: a live attempt on an image built from
a pinned base already in the local image store, never pulled; the test is skipped, with its reason in the summary, where
no daemon answers). Its followed-and-corrected case needs the daemon to run a container's root as the worker's own host
user, and is skipped with that reason under a rootless daemon. A real `claude` or `codex` binary was not run; scripted stand-ins speak their protocols (Claude's also in `play`). `play` was run here only
on `proot` (real Sven's TUI and a scripted agent on a pseudo-terminal); the `userns` terminal path is the one `bench task play`
ran and was ported, not run.
