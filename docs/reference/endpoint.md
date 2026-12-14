<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Status endpoint

A run's controller (`splinter run --serve-status`, `splinter resume --serve-status`), or a whole project
(`splinter project serve`), can be read over HTTP: the same JSON the [query verbs](query.md) print with
`--json`, for a reader on another host than the controller's and for a platform that follows a project from
outside. The endpoint is read-only: every route is a `GET`, and control stays with the command-line verbs.

## Serving

```bash
splinter run recipes/learn.yaml --out runs/learn --serve-status
splinter resume runs/learn --serve-status 0.0.0.0:7480 --allow-plaintext-status
splinter project serve --listen 127.0.0.1:7481
```

`--serve-status` binds loopback on a free port when given no address. The request is recorded in the run
(`state/endpoint.json`), so every later controller of the run serves it too, including one
`splinter project recover` restarts; `splinter resume RUN --no-serve-status` forgets it. While a controller
serves it, the record also holds the address it answers on, the host and the process.

Each endpoint has a bearer token, generated when it starts: a run's is written to `state/endpoint.token` in
the run, readable by its owner only (`0600`); a project's to the file `project serve` prints. Whoever can read
that file can read the endpoint. The endpoint speaks no TLS, so an address beyond loopback is refused unless
plaintext is allowed explicitly (`--allow-plaintext-status`, `--allow-plaintext`): the token and the answers
then cross the network in the clear, which is for a cluster's private network, not a public one.

A request without the token is refused with `401`. A request head over 8 KiB is refused with `431`, one with a
body with `413`, a method other than `GET` with `405`; more than 16 requests at once are refused with `503`,
and more than 20 a second on average (bursts of 40) with `429`. Every refusal is `{"error": "..."}`.

## Routes, version 1

Every route is under `/v1`; `GET /v1` answers `{"api": "splinter.endpoint/v1", "scope": "run" | "project",
"routes": [...]}`. A project's run is named by `run=`, its path relative to the project directory exactly as
`GET /v1/project` lists it, and looked up among the project's runs, never opened as a path; a run endpoint takes
no `run` (or `run=.`). Stage keys and trace paths are confined to the run by the queries themselves.

| Route | Parameters | Answers |
|---|---|---|
| `/v1/project` | | the project as `splinter project status --json` (a project endpoint only) |
| `/v1/run` | `run` | the run's summary, one entry of `query runs` |
| `/v1/run/stages` | `run` | its stages, as `query stages` |
| `/v1/run/trials` | `run`, `stage`, `filter`, `page`, `page_size` | an attempt stage's trials by page, as `query trials` |
| `/v1/run/trial` | `run`, `stage`, `slot`, `attempt`, `page`, `page_size` | one trial with its trace's steps, as `query trial` |
| `/v1/run/progress` | `run`, `stage`, `page`, `page_size` | a training stage's progress, as `query progress` |
| `/v1/run/events` | `run`, `since`, `limit` | the event log from line `since`, as `query events` |

A version only grows: a field or a route is added within `v1`; renaming or removing one is a new version under
a new prefix.

## Reading it

The workbench (`splinter tui`) reads a run through its endpoint when the run records one and its controller
runs on another host; anything else reads the run's files or, on the controller's host, its database. A script
reads it with the token:

```bash
curl -H "Authorization: Bearer $(cat runs/learn/state/endpoint.token)" "http://$ADDRESS/v1/run/stages"
```
