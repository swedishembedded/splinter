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
splinter resume runs/learn --serve-status 0.0.0.0:7480
splinter project serve --listen 127.0.0.1:7481
```

`--serve-status` binds loopback on a free port when given no address. The request is recorded in the run
(`state/endpoint.json`), so every later controller of the run serves it too, including one
`splinter project recover` restarts; `splinter resume RUN --no-serve-status` forgets it. While a controller
serves it, the record also holds the address it answers on, the host, the process and whether it serves TLS.

Each endpoint has a bearer token, generated when it starts: a run's is written to `state/endpoint.token` in
the run, readable by its owner only (`0600`); a project's to the file `project serve` prints. Whoever can read
that file can read the endpoint.

## TLS beyond loopback

On loopback the endpoint answers plain HTTP. At any other address it serves TLS: each time it starts it makes a
certificate authority of its own, issues its server certificate under it (for the host name its controller
gives and the bound address, unless that is unspecified such as `0.0.0.0`), and discards the authority's key at
once, so no other certificate can ever chain to it; the authority is also constrained to those names. The
server's key is held in memory only. The authority's certificate, which holds no secret, is published beside
the token: `state/endpoint.ca.pem` in a run, `project-endpoint.ca.pem` beside a project's token. A reader
verifies the endpoint against that certificate and nothing else; the workbench and `Client::of_run` refuse to
read an endpoint whose record says TLS without it, never falling back to plaintext. A restarted controller
makes a new authority and token, so a reader reads both again from the files; an endpoint served in plaintext
removes the authority an earlier one left, so there is never a certificate to trust for an endpoint that has none.

```bash
curl --cacert runs/learn/state/endpoint.ca.pem \
  -H "Authorization: Bearer $(cat runs/learn/state/endpoint.token)" "https://$HOST:7480/v1/run/stages"
```

`--allow-plaintext-status` (run, resume) and `--allow-plaintext` (`project serve`) serve plain HTTP beyond
loopback instead: the token and the answers then cross the network in the clear, which is for a cluster's
private network, not a public one. `splinter export` leaves the token, the authority and the record out.

## Limits

A request without the token is refused with `401`. A request head over 8 KiB is refused with `431`, one not
sent within 10 seconds with `408`, one with a body with `413`, a method other than `GET` with `405`; more than 16 requests at once are refused with `503`,
and more than 20 a second on average (bursts of 40) with `429`. Every refusal is `{"error": "..."}`. Over TLS
the handshake counts toward those 10 seconds, and a connection over the limit of requests
at once is closed without an answer.

## Routes, version 1

Every route is under `/v1`; `GET /v1` answers `{"api": "splinter.endpoint/v1", "scope": "run" | "project",
"routes": [...]}`. A project's run is named by `run=`, its path relative to the project directory exactly as
`GET /v1/project` lists it, and looked up among the project's runs, never opened as a path; a run endpoint takes
no `run` (or `run=.`). Stage keys and trace paths are confined to the run by the queries themselves, and a
sealed stage (a protected evaluation, or a stage under one) is refused with `403` by every route that reads its
items (`trials`, `trial`, `progress`, `records`).

| Route | Parameters | Answers |
|---|---|---|
| `/v1/project` | | the project as `splinter project status --json` (a project endpoint only) |
| `/v1/run` | `run` | the run's summary, one entry of `query runs` |
| `/v1/run/stages` | `run` | its stages, as `query stages`, each saying whether it is `sealed` and `interactive` |
| `/v1/run/trials` | `run`, `stage`, `filter`, `page`, `page_size` | an attempt stage's trials by page, as `query trials` |
| `/v1/run/trial` | `run`, `stage`, `slot`, `attempt`, `page`, `page_size` | one trial with its trace's steps, as `query trial` |
| `/v1/run/progress` | `run`, `stage`, `page`, `page_size` | a training stage's progress with its checkpoints and selected step, as `query progress` |
| `/v1/run/records` | `run`, `stage`, `split`, `page`, `page_size` | a dataset stage's records (`split` is `train`, the default, or `validation`) by page, each with its provenance, as `query records` |
| `/v1/run/compute` | `run` | what the run records of where it ran, as `query compute`; `jobs` is absent with why: the jobs that ran a controller are the state root's records, read locally |
| `/v1/run/events` | `run`, `since`, `limit` | the event log from line `since`, as `query events` |
| `/v1/run/attempts` | `run` | the attempts running now with where each stands, as `splinter attempts live`: `state` is `running`, `idle` or `live` (its session answers), `gone` (it cannot be reached; the attempt has no result, so it is not a success) or `unavailable` (it never served a session), the last two with a `reason` |
| `/v1/run/attempt` | `run`, `name` | one running attempt (`stage/task#slot.attempt`) read now: its session's transcript (messages, tool calls with their results, errors), state, tokens and corrections counted, `incomplete` when events were lost; `409` with the reason when its session cannot be reached, `404` when no such attempt runs |

The two attempt routes read a running attempt's session on the controller's host through `sven attach --events`, which
only reads: each request takes in the session's history and what follows until the session is quiet for a moment, two
seconds have passed or 4096 events were taken, and answers the transcript the last 200 entries of which it holds. A reader
that wants to follow the attempt asks again. The endpoint offers no way to send a correction or to attach: those stay with
`splinter attempts correct` and `splinter attempts attach` on the host the attempt runs on. A stage under a protected
evaluation never serves a live session, and is not listed or read by these routes either.

A version only grows: a field or a route is added within `v1`; renaming or removing one is a new version under
a new prefix.

## Reading it

The workbench (`splinter tui`) reads a run through its endpoint when the run records one and its controller
runs on another host (its stages, trials, conversations, curves, events, dataset records, running attempts, which
the Attempts view follows live but cannot correct or attach to from there, and, for `:compute`,
what the run recorded beside the jobs of the reader's own state root); anything else reads the run's files or,
on the controller's host, its database. A script
reads a loopback endpoint with the token:

```bash
curl -H "Authorization: Bearer $(cat runs/learn/state/endpoint.token)" "http://$ADDRESS/v1/run/stages"
```
