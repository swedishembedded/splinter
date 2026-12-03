<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Distributed jobs

Scope: Submitting work that runs outside the controller and reconciling it after a restart - the immutable job specification, the launcher seam, a cluster simulated as local processes, and the durable record a controller observes (`splinter-core::job`, `splinter-sandbox::job`, `splinter-store::jobs`, `splinter-orchestrator::jobs`).

## Status

Built and tested with real processes (`crates/sandbox/tests/it/jobs.rs`,
`distributed_plan.rs`): a job is a content-addressed value (`JobSpec`:
program, nodes x ranks x accelerators, inputs, outputs, wall clock, retries);
`LocalLauncher` starts detached ranks once and finds them again after the
controller restarts; submission is idempotent and updates are fenced by
compare-and-set; attempts, leases and retries reconcile after a restart; a
Slurm launcher (`--job-launcher slurm` with `--slurm-sbatch/-squeue/-scancel`
and `--slurm-arg`) is tested against stand-in scheduler programs. Decisions:
job metadata lives in the experience database and bulk files stay
content-addressed files; a job is identified by its specification digest,
never a scheduler id.

## Finish for release

- [ ] `--job-launcher slurm` registers a plan's ranks on the loopback: rank
  0's node is not known at submission. Resolve it from the allocation when the
  ranks start.

## Needs a GPU run or hardware

- A run on a real Slurm cluster.

## Not started (outside this release)

- A Kubernetes adapter.
- Artifact storage backends beyond a filesystem (an object store needs a fetch
  path brain can read).
