<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 256. A noexec TMPDIR turns every script-running test into a refused task

**Lesson:** the workspace tests lay their task trees under `std::env::temp_dir()` and the verifier executes scripts
from them (`./tests/test.sh`, the oracle's `solve.sh`). With `TMPDIR` on a `noexec` mount (tmpfs `/dev/shm` is
mounted so on some hosts) every such exec fails with `Permission denied` (exit 126). The task checks then end
without a verdict, so the tests report `refused: {NoVerdict: 1}` or `not admitted: NoVerdict`, which reads like a
verifier bug. The code is correct; the host denies execution.

**Evidence:** `TMPDIR=/dev/shm cargo test --release -p splinter-knowledge --test it workspace_harbor` failed 5 of 9
(one with `exec: ./.oracle/solve.rewritten.sh: Permission denied`), and both `online_weights` tests in
`splinter-pipelines` failed. `mount` showed `shm on /dev/shm type tmpfs (... noexec ...)`. With `TMPDIR` unset (an
overlay root) the same commands passed 9 of 9.

**Procedure:** run these tests with `TMPDIR` on an executable filesystem. `Scratch::new` in the knowledge and
pipelines test helpers now probes the directory and fails with the `noexec` cause before any task is built.
