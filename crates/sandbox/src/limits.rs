// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements bounded execution of model-written code for
// its clients. If your team needs expertise in agent sandboxing, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The limits every code call in a sandbox runs under. They are part of an
//! environment's snapshot: changing any of them changes the environment.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::process::ResourceLimits;

/// The default wall-clock time of one call, in milliseconds.
pub const DEFAULT_WALL_TIME_MS: u64 = 10_000;

/// The default CPU time of one call, in seconds.
pub const DEFAULT_CPU_SECONDS: u64 = 5;

/// The default memory of one call, in bytes: its address space in the
/// process sandbox, its container's memory in the container sandbox.
pub const DEFAULT_MEMORY_BYTES: u64 = 1024 * 1024 * 1024;

/// The default size of the largest file one call may write, in bytes.
pub const DEFAULT_FILE_SIZE_BYTES: u64 = 16 * 1024 * 1024;

/// The default process (and thread) limit of one call.
pub const DEFAULT_MAX_PROCESSES: u64 = 1024;

/// The default cap on each output stream of one call, in bytes. Past it the
/// middle of the stream is elided and its head and tail are kept.
pub const DEFAULT_OUTPUT_CAP_BYTES: u64 = 64 * 1024;

/// What one code call may use. The defaults are the `DEFAULT_*` constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Wall-clock time before the call is killed and reported timed out.
    pub wall_time_ms: u64,
    /// CPU time; a call that spends it is killed and reported timed out.
    pub cpu_seconds: u64,
    /// Memory: the address space of each process in the process sandbox
    /// (`RLIMIT_AS`), the container's memory (swap included) in the
    /// container sandbox.
    pub memory_bytes: u64,
    /// The largest file a call may write (`RLIMIT_FSIZE`); in the container
    /// sandbox also the size of its writable scratch directory.
    pub file_size_bytes: u64,
    /// Processes and threads of one call; `None` is no limit. The container
    /// sandbox enforces it as `--pids-limit`. The process sandbox can only
    /// use `RLIMIT_NPROC`, which counts every process and thread of the
    /// user, so it sets that limit to the number of tasks the user runs when
    /// the call starts plus this budget (only where the sandbox was given one): a fork bomb is stopped at the
    /// budget, and other processes the user starts during the call spend it
    /// too.
    pub max_processes: Option<u64>,
    /// The most memory the whole call (every process of it together) may
    /// hold resident, in bytes; `None` is no bound. The process sandbox
    /// enforces it (see [`ResourceLimits::tree_memory_bytes`]); it is part of
    /// an environment's snapshot only when set, so environments made without
    /// one keep their identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree_memory_bytes: Option<u64>,
    /// The most bytes kept of each of standard output and standard error.
    pub output_cap_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            wall_time_ms: DEFAULT_WALL_TIME_MS,
            cpu_seconds: DEFAULT_CPU_SECONDS,
            memory_bytes: DEFAULT_MEMORY_BYTES,
            file_size_bytes: DEFAULT_FILE_SIZE_BYTES,
            max_processes: Some(DEFAULT_MAX_PROCESSES),
            tree_memory_bytes: None,
            output_cap_bytes: DEFAULT_OUTPUT_CAP_BYTES,
        }
    }
}

impl Limits {
    /// The wall-clock time as a duration.
    #[must_use]
    pub fn wall_time(&self) -> Duration {
        Duration::from_millis(self.wall_time_ms)
    }

    /// The output cap as a buffer size, saturating on a platform whose
    /// `usize` is narrower than the cap.
    #[must_use]
    pub fn output_cap(&self) -> usize {
        usize::try_from(self.output_cap_bytes).unwrap_or(usize::MAX)
    }

    /// The kernel limits a directly run process gets.
    #[must_use]
    pub fn resources(&self) -> ResourceLimits {
        ResourceLimits {
            cpu_seconds: self.cpu_seconds,
            address_space_bytes: self.memory_bytes,
            file_size_bytes: self.file_size_bytes,
            max_processes: self.max_processes,
            tree_memory_bytes: self.tree_memory_bytes,
        }
    }
}

/// The most bytes kept of each output stream of one workspace command, when
/// the command line names none: the verbose report of a project's whole test
/// suite runs to hundreds of KiB (115 KiB for sqlglot's 1301 tests). A run
/// holds at most two streams of this size in memory (2 MiB), against the
/// gigabytes its tree and test process already use, so concurrent runs are
/// not made unsafe by it.
pub const WORKSPACE_OUTPUT_CAP_BYTES: u64 = 1024 * 1024;

/// The longest one command of a workspace may run, in milliseconds: a
/// project's whole test suite, or a build, is one command.
pub const WORKSPACE_WALL_TIME_MS: u64 = 600_000;

/// The CPU time one command of a workspace may use, in seconds.
pub const WORKSPACE_CPU_SECONDS: u64 = 580;

/// The memory one command of a workspace may use, in bytes: address space
/// in the process sandbox, which a compiler maps generously.
pub const WORKSPACE_MEMORY_BYTES: u64 = 32 * 1024 * 1024 * 1024;

/// The most memory the processes of one command of a workspace may hold
/// resident together, in bytes, in the process sandbox. The address space
/// limit binds each process alone; a test command that starts many
/// interpreters (a mutant that leaks in each) is bounded only by this, and a
/// command that passes it is killed and reported as stopped by a limit. It
/// is part of the environment record of the tasks made from now on.
pub const WORKSPACE_TREE_MEMORY_BYTES: u64 = 24 * 1024 * 1024 * 1024;

/// The largest file one command of a workspace may write, in bytes.
pub const WORKSPACE_FILE_SIZE_BYTES: u64 = 1024 * 1024 * 1024;

/// What a workspace's commands run under: [`Limits::default`] raised to the
/// size of a project's own test suite and its report, with each output
/// stream kept up to `output_cap_bytes`.
///
/// `memory_bytes` bounds the address space of each process of a command;
/// `None` keeps [`WORKSPACE_MEMORY_BYTES`]. The bound is part of the
/// environment record, so only a run that names one changes the record of
/// the tasks it makes.
#[must_use]
pub fn workspace_limits(output_cap_bytes: u64, memory_bytes: Option<u64>) -> Limits {
    Limits {
        wall_time_ms: WORKSPACE_WALL_TIME_MS,
        cpu_seconds: WORKSPACE_CPU_SECONDS,
        memory_bytes: memory_bytes.unwrap_or(WORKSPACE_MEMORY_BYTES),
        file_size_bytes: WORKSPACE_FILE_SIZE_BYTES,
        output_cap_bytes,
        ..Limits::default()
    }
}

/// [`workspace_limits`] for the process sandbox, which also bounds the memory
/// of the whole command: by `tree_memory` when one is named (`Some(0)` names
/// none, which is the environment identity of every task made before the
/// bound existed), else by `memory_bytes` when one is named (so one figure
/// bounds each process and their sum), else by [`WORKSPACE_TREE_MEMORY_BYTES`].
#[must_use]
pub fn process_workspace_limits(
    output_cap_bytes: u64,
    memory_bytes: Option<u64>,
    tree_memory: Option<u64>,
) -> Limits {
    let tree_memory_bytes = match tree_memory {
        Some(0) => None,
        Some(bytes) => Some(bytes),
        None => Some(memory_bytes.unwrap_or(WORKSPACE_TREE_MEMORY_BYTES)),
    };
    Limits {
        tree_memory_bytes,
        ..workspace_limits(output_cap_bytes, memory_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_memory_bound_changes_the_limits_and_none_keeps_the_recorded_default() {
        let default = workspace_limits(1 << 20, None);
        assert_eq!(default.memory_bytes, WORKSPACE_MEMORY_BYTES);
        let bounded = workspace_limits(1 << 20, Some(8 << 30));
        assert_eq!(bounded.memory_bytes, 8 << 30);
        assert_eq!(
            Limits {
                memory_bytes: WORKSPACE_MEMORY_BYTES,
                ..bounded
            },
            default
        );
    }

    #[test]
    fn the_process_sandbox_also_bounds_the_whole_command() {
        let default = process_workspace_limits(1 << 20, None, None);
        assert_eq!(default.tree_memory_bytes, Some(WORKSPACE_TREE_MEMORY_BYTES));
        assert_eq!(default.memory_bytes, WORKSPACE_MEMORY_BYTES);
        let named = process_workspace_limits(1 << 20, Some(8 << 30), None);
        assert_eq!(named.tree_memory_bytes, Some(8 << 30));
        assert_eq!(named.memory_bytes, 8 << 30);
        // A container has its own memory limit and records no such bound.
        assert_eq!(workspace_limits(1 << 20, None).tree_memory_bytes, None);
    }

    /// Tasks stored before the whole-command bound name an environment without
    /// it; a run that names no bound (`Some(0)`) offers exactly that one, so
    /// those tasks can still be solved, and a figure names its own bound.
    #[test]
    fn no_whole_command_bound_offers_the_environment_of_tasks_made_before_it() {
        let before = process_workspace_limits(1 << 20, None, Some(0));
        assert_eq!(before, workspace_limits(1 << 20, None));
        let named = process_workspace_limits(1 << 20, None, Some(4 << 30));
        assert_eq!(named.tree_memory_bytes, Some(4 << 30));
        assert_eq!(named.memory_bytes, WORKSPACE_MEMORY_BYTES);
    }
}
