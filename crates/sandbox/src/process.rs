// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements bounded, supervised execution of untrusted
// programs for its clients. If your team needs expertise in process
// supervision or agent sandboxing, you can procure our services by sending
// an email to info@swedishembedded.com.

//! One bounded run of a program: the process-running core every caller in
//! Splinter shares (a command capture, a sandboxed code call, a runtime's
//! version probe).
//!
//! The program runs directly (no shell) with exactly the environment it is
//! given, in its own process group, with its standard input either closed
//! or fed from bytes the caller supplies. Each output stream is kept up to
//! a cap and read to its end past it, so the program never blocks on a
//! full pipe; a stream cut at the cap is reported as truncated. A run that
//! outlives its timeout is timed out. Either way, once the run ends its
//! whole process group is killed, and so is every descendant of the program
//! still linked to it by parent (a process that moved to a session or group of
//! its own is found that way). What a run cannot stop is a process that was
//! orphaned before the end (its parent exited first): this bounds a run, it
//! does not confine one.
//!
//! [`ResourceLimits`], when given, are applied with `setrlimit` in the
//! child between `fork` and `exec`, so they bind the program and everything
//! it starts.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::landlock::Confinement;
use crate::namespace::{enter_private_proc, Need};

pub mod tagged;

/// The `PATH` of a call unless the caller passes its own through the
/// allowlist; also where runtimes are looked up.
pub const DEFAULT_SEARCH_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

/// The `LANG` of a call unless the caller passes its own.
pub const DEFAULT_LANG: &str = "C.UTF-8";

/// The `TERM` of a call unless the caller passes its own: no colour, no
/// cursor control, so output is plain text.
pub const DEFAULT_TERM: &str = "dumb";

/// How long a killed run's output may take to close before the run gives
/// up on it.
const KILL_GRACE: Duration = Duration::from_secs(2);

/// How often a running program is checked for having finished.
const POLL: Duration = Duration::from_millis(10);

/// How often the memory a run holds is measured, when it is bounded. Each
/// measurement reads a few files per process of the run.
const MEMORY_POLL: Duration = Duration::from_millis(100);

/// The first wait between looks at a run that has not ended.
const FIRST_POLL: Duration = Duration::from_micros(100);

/// Kernel resource limits for a run, each applied as both the soft and the
/// hard limit except the CPU time, whose hard limit is one second above the
/// soft one so the program is sent `SIGXCPU` before `SIGKILL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLimits {
    /// CPU time, in seconds (`RLIMIT_CPU`), per process.
    pub cpu_seconds: u64,
    /// Virtual address space, in bytes (`RLIMIT_AS`), per process.
    pub address_space_bytes: u64,
    /// The largest file a process may write, in bytes (`RLIMIT_FSIZE`).
    pub file_size_bytes: u64,
    /// How many processes and threads the run may start beyond the ones its
    /// user already has when it starts (`RLIMIT_NPROC`, which the kernel
    /// checks against all of the user's tasks, so the limit set is that
    /// count plus this budget). A run that spends it fails to fork with
    /// `EAGAIN`; other processes of the user starting meanwhile spend it too.
    pub max_processes: Option<u64>,
    /// The most memory the whole run may hold resident at once, in bytes,
    /// summed over the program and every descendant (anonymous pages: the
    /// shared libraries every process maps are not counted per process).
    /// `RLIMIT_AS` binds each process on its own, so a test command that
    /// starts many interpreters is bounded by none of them; this bound is
    /// enforced by the supervisor, which polls the run and kills it when the
    /// sum passes the bound ([`ProcessOutput::memory_exceeded`]).
    pub tree_memory_bytes: Option<u64>,
}

/// The processes and threads the calling user runs now, counted from
/// `/proc`: the base a run's process budget is added to.
fn user_task_count() -> u64 {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: `getuid` takes no arguments and cannot fail.
    let uid = unsafe { libc::getuid() };
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .bytes()
                .all(|b| b.is_ascii_digit())
        })
        .filter(|e| e.metadata().is_ok_and(|m| m.uid() == uid))
        .map(|e| std::fs::read_dir(e.path().join("task")).map_or(1, |tasks| tasks.count() as u64))
        .sum()
}

impl ResourceLimits {
    /// Applies the limits to the calling process, plus a zero core-file
    /// size so a program killed by a limit leaves no core dump behind.
    ///
    /// Only async-signal-safe calls (`setrlimit`), so it may run in a child
    /// between `fork` and `exec`.
    fn apply(&self) -> std::io::Result<()> {
        let cpu_hard = self.cpu_seconds.saturating_add(1);
        let processes = self
            .max_processes
            .map(|total| (libc::RLIMIT_NPROC, total, total));
        for (resource, soft, hard) in processes.into_iter().chain([
            (libc::RLIMIT_CPU, self.cpu_seconds, cpu_hard),
            (
                libc::RLIMIT_AS,
                self.address_space_bytes,
                self.address_space_bytes,
            ),
            (
                libc::RLIMIT_FSIZE,
                self.file_size_bytes,
                self.file_size_bytes,
            ),
            (libc::RLIMIT_CORE, 0, 0),
        ]) {
            let limit = libc::rlimit {
                rlim_cur: soft,
                rlim_max: hard,
            };
            // SAFETY: `setrlimit` reads the struct it is handed and changes
            // only this process's limits.
            if unsafe { libc::setrlimit(resource, &limit) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

/// Asks the kernel to kill the calling process (a child between `fork` and
/// `exec`) when its parent, the supervisor `supervisor`, ends.
///
/// The signal is tied to the thread that started the child and is cleared by
/// `exec` of a set-uid program only; a supervisor that died before the request
/// took effect is detected by its parent id having changed.
fn die_with_supervisor(supervisor: u32) -> std::io::Result<()> {
    // SAFETY: `prctl` and `getppid` take and return plain integers.
    unsafe {
        if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if libc::getppid() as u32 != supervisor {
            return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
        }
    }
    Ok(())
}

/// One run of a program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessSpec {
    /// The program and its arguments; the program is looked up on the
    /// `PATH` in [`ProcessSpec::env`] when it has no `/`.
    pub argv: Vec<String>,
    /// The working directory.
    pub cwd: PathBuf,
    /// The complete environment of the run; nothing else is inherited.
    pub env: BTreeMap<String, String>,
    /// What the program reads on its standard input; `None` closes it.
    pub stdin: Option<Vec<u8>>,
    /// How long the run may take before its process group is killed.
    pub timeout: Duration,
    /// The most bytes kept of each output stream (head and tail; see
    /// [`Stream`]), plus a short marker line when the middle is elided.
    pub output_cap: usize,
    /// Kernel limits applied to the program, when set.
    pub resources: Option<ResourceLimits>,
    /// The only paths the program may reach, when set; the run fails where
    /// the kernel cannot confine it.
    pub confinement: Option<Confinement>,
}

impl ProcessSpec {
    /// A run of `argv` in `cwd` with environment `env`, standard input
    /// closed and no resource limits.
    #[must_use]
    pub fn new(
        argv: Vec<String>,
        cwd: impl Into<PathBuf>,
        env: BTreeMap<String, String>,
        timeout: Duration,
        output_cap: usize,
    ) -> Self {
        Self {
            argv,
            cwd: cwd.into(),
            env,
            stdin: None,
            timeout,
            output_cap,
            resources: None,
            confinement: None,
        }
    }
}

/// One output stream as captured: at most the cap, kept as a head and a
/// tail with a marker line between them when the program wrote more.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stream {
    /// The bytes kept, the marker line included.
    pub bytes: Vec<u8>,
    /// Whether the program wrote more than was kept.
    pub truncated: bool,
    /// How many bytes the marker line says were left out of the middle.
    pub elided_bytes: u64,
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessOutput {
    /// Standard output.
    pub stdout: Stream,
    /// Standard error.
    pub stderr: Stream,
    /// The exit code, when the program exited rather than being killed.
    pub exit_code: Option<i32>,
    /// The signal that ended the program, when one did.
    pub signal: Option<i32>,
    /// Whether the timeout ended the run. A program that exits on time
    /// but leaves a process holding its output open is timed out too.
    pub timed_out: bool,
    /// Whether the run was killed because the memory it held passed
    /// [`ResourceLimits::tree_memory_bytes`].
    pub memory_exceeded: bool,
}

/// Why a run could not be carried out. A program that fails, or is killed
/// at its timeout, is an outcome ([`ProcessOutput`]), not an error.
#[derive(Debug, thiserror::Error)]
pub enum ProcessError {
    /// A run with no program.
    #[error("the command to run is empty")]
    EmptyArgv,
    /// A timeout of zero.
    #[error("the timeout must be longer than zero")]
    ZeroTimeout,
    /// The program could not be started.
    #[error("cannot start {program:?}: {source}")]
    Spawn {
        /// The program.
        program: String,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The program could not be confined to its paths.
    #[error("cannot confine {program:?} to its paths: {source}")]
    Confine {
        /// The program.
        program: String,
        /// The underlying error.
        source: std::io::Error,
    },
    /// Waiting for the program, or reading its output, failed.
    #[error("running {program:?}: {source}")]
    Wait {
        /// The program.
        program: String,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The program's output stayed open after it and its process group
    /// were killed: a process it started left the group and holds it.
    #[error("the output of {program:?} stayed open after its process group was killed")]
    OutputNotClosed {
        /// The program.
        program: String,
    },
}

/// The variables of `parent` (the caller's environment, as the caller reads
/// it) whose names are in `allowlist`; everything else is dropped.
#[must_use]
pub fn environment_from(
    parent: impl IntoIterator<Item = (String, String)>,
    allowlist: &[&str],
) -> BTreeMap<String, String> {
    parent
        .into_iter()
        .filter(|(name, _)| allowlist.contains(&name.as_str()))
        .collect()
}

/// Reads `reader` to its end, keeping at most `cap` bytes: all of it when it
/// fits, otherwise the first and last halves of the cap with a marker line
/// between them that says how many bytes were elided.
///
/// The end of a test runner's output is where its summary and the
/// failures it lists are, and the start is where its per-test lines begin, so
/// both are kept; memory is bounded by `cap` whatever the program writes.
fn read_bounded(mut reader: impl Read, cap: usize) -> std::io::Result<Stream> {
    let head_cap = cap / 2;
    let tail_cap = cap - head_cap;
    let mut head = Vec::new();
    let mut tail = std::collections::VecDeque::new();
    let mut dropped = 0_u64;
    let mut buf = [0u8; 8192];
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let chunk = &buf[..n];
        let into_head = (head_cap - head.len()).min(n);
        head.extend_from_slice(&chunk[..into_head]);
        tail.extend(&chunk[into_head..]);
        if tail.len() > tail_cap {
            let excess = tail.len() - tail_cap;
            tail.drain(..excess);
            dropped += excess as u64;
        }
    }
    let tail: Vec<u8> = tail.into();
    if dropped == 0 {
        head.extend_from_slice(&tail);
        return Ok(Stream {
            bytes: head,
            truncated: false,
            elided_bytes: 0,
        });
    }
    // Cut between lines, so the reader of the text sees whole lines only;
    // output with no line end in reach is cut at a character boundary
    // instead, so text never reads as binary for a split character.
    let head_end = head
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or_else(|| complete_prefix(&head), |at| at + 1);
    let tail_start = tail.iter().position(|b| *b == b'\n').map_or_else(
        || tail.iter().take_while(|b| (**b & 0xC0) == 0x80).count(),
        |at| at + 1,
    );
    let elided_bytes = dropped + (head.len() - head_end) as u64 + tail_start as u64;
    let mut bytes = head[..head_end].to_vec();
    bytes.extend_from_slice(format!("[... {elided_bytes} bytes elided ...]\n").as_bytes());
    bytes.extend_from_slice(&tail[tail_start..]);
    Ok(Stream {
        bytes,
        truncated: true,
        elided_bytes,
    })
}

/// The length of the longest prefix of `bytes` that does not end inside a
/// multi-byte character.
fn complete_prefix(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        _ => bytes.len(),
    }
}

fn reader(stream: impl Read + Send + 'static, cap: usize) -> JoinHandle<std::io::Result<Stream>> {
    std::thread::spawn(move || read_bounded(stream, cap))
}

/// Feeds `bytes` to the program's standard input and closes it. A program
/// that exits (or is killed) without reading it all closes the pipe, which
/// is not an error of the run.
fn writer(mut stdin: impl Write + Send + 'static, bytes: Vec<u8>) {
    std::thread::spawn(move || {
        let _ = stdin.write_all(&bytes);
    });
}

/// Whether the child has exited, without reaping it: while it is an
/// unreaped zombie its process id, and so its process group id, cannot be
/// reused, which is what makes [`kill_group`] safe after it exits.
fn has_exited(child: &Child) -> std::io::Result<bool> {
    let pid = libc::id_t::from(child.id());
    loop {
        // SAFETY: an all-zero `siginfo_t` is a valid value of the plain C
        // struct `waitid` fills in.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: `waitid` writes only into `info`; `WNOWAIT` leaves the
        // child waitable, so `Child::wait` still reaps it.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc == 0 {
            // SAFETY: `waitid` succeeded, so `info` holds a child-state
            // record, whose `si_pid` is zero when no child has changed state.
            return Ok(unsafe { info.si_pid() } != 0);
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Every process that descends from `root` by parent links, read from
/// `/proc` (none where it is not mounted). A descendant that left the run's
/// process group (`setsid`, `timeout`) is found this way as long as the chain
/// of parents to `root` is unbroken.
///
/// The kernel lists each task's children (`/proc/<pid>/task/<tid>/children`),
/// so the walk reads only the processes of the tree. Reading every process's
/// `stat` to find the tree instead made every command pay for every process
/// of a shared host, and a test that runs thousands of commands took over an
/// hour (see knowledge entry 074). A kernel built without that file gets the
/// full scan.
fn descendants(root: libc::pid_t) -> Vec<libc::pid_t> {
    let mut found = Vec::new();
    let mut frontier = vec![root];
    while let Some(parent) = frontier.pop() {
        match children_of(parent) {
            Some(children) => {
                found.extend(&children);
                frontier.extend(children);
            }
            None => return descendants_by_scan(root),
        }
    }
    found
}

/// The processes whose parent is `pid`, as the kernel lists them. Empty for a
/// process that is gone; `None` when the kernel does not provide the list.
fn children_of(pid: libc::pid_t) -> Option<Vec<libc::pid_t>> {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return Some(Vec::new());
    };
    let mut children = Vec::new();
    for task in tasks.flatten() {
        match std::fs::read_to_string(task.path().join("children")) {
            Ok(list) => children.extend(
                list.split_whitespace()
                    .filter_map(|child| child.parse::<libc::pid_t>().ok()),
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && task.path().exists() => {
                return None;
            }
            // The thread ended while it was being read.
            Err(_) => {}
        }
    }
    Some(children)
}

/// [`descendants`] for a kernel that does not list children: every process's
/// parent is read from `/proc/<pid>/stat`.
fn descendants_by_scan(root: libc::pid_t) -> Vec<libc::pid_t> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut children: std::collections::HashMap<libc::pid_t, Vec<libc::pid_t>> = Default::default();
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<libc::pid_t>().ok())
        else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        // `pid (comm) state ppid ...`: the name may hold spaces and
        // parentheses, so the fields are read after the last `)`.
        let parent = stat
            .rsplit_once(") ")
            .and_then(|(_, rest)| rest.split_whitespace().nth(1))
            .and_then(|field| field.parse::<libc::pid_t>().ok());
        if let Some(parent) = parent {
            children.entry(parent).or_default().push(pid);
        }
    }
    let mut found = Vec::new();
    let mut frontier = vec![root];
    while let Some(parent) = frontier.pop() {
        for &child in children.get(&parent).into_iter().flatten() {
            found.push(child);
            frontier.push(child);
        }
    }
    found
}

/// The anonymous memory the process `root` and all its descendants hold
/// resident, in bytes: per process the resident pages of `statm` less the
/// ones that map a file (the shared libraries of every interpreter are one
/// copy, not one per process).
fn tree_resident_bytes(root: libc::pid_t) -> u64 {
    // SAFETY: `sysconf` takes a plain integer.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096);
    std::iter::once(root)
        .chain(descendants(root))
        .filter_map(|pid| std::fs::read_to_string(format!("/proc/{pid}/statm")).ok())
        .map(|statm| {
            let mut fields = statm.split_whitespace().skip(1);
            let mut next = || fields.next().and_then(|f| f.parse::<u64>().ok());
            let (resident, shared) = (next().unwrap_or(0), next().unwrap_or(0));
            resident.saturating_sub(shared) * page
        })
        .sum()
}

/// Kills `child`'s whole process group (it was spawned leading one, with
/// `process_group(0)`) and every descendant of its leader, so
/// a process it started cannot keep running, or keep its output open, past
/// the run, even one that moved to a session or group of its own.
///
/// The descendants are listed before anything is killed, and the group
/// (leader included) is killed first: killing a leader's children first would
/// let it finish on its own and be recorded as exited, not killed.
pub fn kill_group(child: &Child) {
    let Ok(group) = libc::pid_t::try_from(child.id()) else {
        return;
    };
    let descendants = descendants(group);
    // SAFETY: `killpg` takes plain integers and only sends a signal.
    // `group` is the process group the child leads (it was spawned with
    // `process_group(0)`), and the child is not reaped yet, so the id still
    // names that group; an error (no member left) leaves nothing to do.
    unsafe {
        libc::killpg(group, libc::SIGKILL);
    }
    for pid in descendants {
        // SAFETY: `kill` takes plain integers and only sends a signal; a
        // process that is already gone is an error with nothing to do.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
}

/// Runs `spec` to its end, or to its timeout.
pub fn run(spec: &ProcessSpec) -> Result<ProcessOutput, ProcessError> {
    let Some(program) = spec.argv.first() else {
        return Err(ProcessError::EmptyArgv);
    };
    if spec.timeout.is_zero() {
        return Err(ProcessError::ZeroTimeout);
    }
    let mut command = Command::new(program);
    command
        .args(&spec.argv[1..])
        .current_dir(&spec.cwd)
        .env_clear()
        .envs(&spec.env)
        .stdin(if spec.stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    // Without a pid namespace of its own, a process that leaves the group
    // and is orphaned is found again by the run's tag (`tagged`).
    let tag = (!crate::namespace::available()).then(tagged::token);
    if let Some(token) = &tag {
        command.env(tagged::TOKEN_VAR, token);
    }
    if let Some(mut resources) = spec.resources {
        resources.max_processes = resources
            .max_processes
            .map(|budget| budget.saturating_add(user_task_count()));
        // SAFETY: the closure runs in the child between fork and exec and
        // makes only async-signal-safe calls (`setrlimit`), touching no
        // memory shared with the parent.
        unsafe {
            command.pre_exec(move || resources.apply());
        }
    }

    // The leader dies with the supervisor (a crash, a kill, a restart of the
    // machine's job): nothing the supervisor can no longer wait for may run on.
    let supervisor = std::process::id();
    // SAFETY: the closure makes only async-signal-safe calls (`prctl`,
    // `getppid`) and touches no memory shared with the parent.
    unsafe {
        command.pre_exec(move || die_with_supervisor(supervisor));
    }

    // Built here, where it may allocate; the child only enforces it.
    if spec.confinement.is_none() {
        // SAFETY: the closure makes only system calls and allocates nothing.
        unsafe {
            command.pre_exec(|| enter_private_proc(Need::IfAvailable));
        }
    }
    if let Some(confinement) = &spec.confinement {
        let prepared = confinement
            .prepare()
            .map_err(|source| ProcessError::Confine {
                program: program.clone(),
                source,
            })?;
        // SAFETY: the closure makes only system calls (`prctl`, `seccomp`,
        // `landlock_*`) and allocates nothing; it owns the ruleset, which
        // lives as long as the command.
        unsafe {
            command.pre_exec(move || prepared.enforce());
        }
    }

    let started = Instant::now();
    let watchdog = tag.as_deref().and_then(tagged::Watchdog::start);
    let mut child = command.spawn().map_err(|source| ProcessError::Spawn {
        program: program.clone(),
        source,
    })?;
    if let (Some(stdin), Some(bytes)) = (child.stdin.take(), spec.stdin.clone()) {
        writer(stdin, bytes);
    }
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        unreachable!("both output streams were configured as pipes")
    };
    let readers = [
        reader(stdout, spec.output_cap),
        reader(stderr, spec.output_cap),
    ];
    let failed = |source| ProcessError::Wait {
        program: program.clone(),
        source,
    };

    let deadline = started + spec.timeout;
    let mut exited = false;
    let mut timed_out = false;
    let mut memory_exceeded = false;
    let memory_bound = spec.resources.and_then(|r| r.tree_memory_bytes);
    let leader = libc::pid_t::try_from(child.id()).ok();
    let mut next_memory_check = started + MEMORY_POLL;
    // A command that ends at once (most of a campaign's git and test
    // commands) must not wait a whole `POLL` to be noticed: the wait starts
    // short and doubles up to `POLL`.
    let mut wait = FIRST_POLL;
    loop {
        if !exited {
            exited = has_exited(&child).map_err(failed)?;
        }
        if exited && readers.iter().all(JoinHandle::is_finished) {
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            timed_out = true;
            break;
        }
        if let (Some(bound), Some(leader), false) = (memory_bound, leader, exited) {
            if now >= next_memory_check {
                if tree_resident_bytes(leader) > bound {
                    memory_exceeded = true;
                    break;
                }
                next_memory_check = now + MEMORY_POLL;
            }
        }
        std::thread::sleep(wait.min(deadline - now));
        wait = (wait * 2).min(POLL);
    }
    // The leader is not reaped yet, so the group id is still its own.
    kill_group(&child);
    let status = child.wait().map_err(failed)?;
    if let Some(token) = &tag {
        tagged::kill_tagged(token);
    }
    if let Some(watchdog) = watchdog {
        watchdog.stop();
    }
    let grace = Instant::now() + KILL_GRACE;
    while !readers.iter().all(JoinHandle::is_finished) {
        if Instant::now() >= grace {
            // The reader threads are left to finish when the process that
            // holds the pipe does.
            return Err(ProcessError::OutputNotClosed {
                program: program.clone(),
            });
        }
        std::thread::sleep(POLL);
    }
    let [stdout, stderr] = readers.map(|handle| {
        handle
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    });
    Ok(ProcessOutput {
        stdout: stdout.map_err(failed)?,
        stderr: stderr.map_err(failed)?,
        exit_code: status.code(),
        signal: status.signal(),
        timed_out,
        memory_exceeded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    /// The processes below a root are found through the kernel's lists as the
    /// full scan finds them, a grandchild in a session of its own included.
    #[test]
    fn descendants_are_the_same_listed_by_the_kernel_or_found_by_scan() {
        let mut leader = Command::new("sh")
            .args(["-c", "setsid sleep 30 & sleep 30 & wait"])
            .stdout(Stdio::null())
            .spawn()
            .expect("a shell starts");
        let root = libc::pid_t::try_from(leader.id()).unwrap();
        let mut listed = Vec::new();
        for _ in 0..200 {
            listed = descendants(root);
            if listed.len() >= 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        let mut scanned = descendants_by_scan(root);
        listed.sort_unstable();
        scanned.sort_unstable();
        let _ = leader.kill();
        for pid in &listed {
            // SAFETY: plain signal to a process this test started.
            unsafe { libc::kill(*pid, libc::SIGKILL) };
        }
        let _ = leader.wait();
        assert!(listed.len() >= 2, "{listed:?}");
        assert_eq!(listed, scanned);
    }
}
