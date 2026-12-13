// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements restart-safe controllers whose leases hold
// for as long as their work runs, for its clients. If your team needs
// expertise in durable workflow control then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The controller's heartbeat: a stage may run for longer than one lease (a
//! training job runs for hours), so while a controller lives its lease is
//! renewed through its fence every third of the lease. Without it a second
//! controller would take a lapsed lease from a live one and both would
//! compute the same stage.
//!
//! A renewal that fails is tried again, sooner each time it is not, until
//! one succeeds or the lease the last one granted has lapsed. A lease that
//! lapsed, or that another controller took, is lost: the heartbeat ends and
//! says why ([`Heartbeat::lost`]), and the controller stops its run rather
//! than compute without a lease.

use std::path::Path;
use std::sync::{mpsc, Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use splinter_store::factory::runstate::{Fence, RunState, RunStateError};

use splinter_core::clock::unix_now;

use super::RunError;

/// The first pause before a failed renewal is tried again; each further
/// failure doubles it, up to the renewal period.
const FIRST_RETRY: Duration = Duration::from_millis(50);

/// The heartbeat of one controller's lease; stopped when dropped.
pub(crate) struct Heartbeat {
    stop: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
    lost: Arc<OnceLock<String>>,
}

impl Heartbeat {
    /// Starts renewing `fence` on the run state of `run` for `lease_secs`
    /// seconds at a time.
    pub(crate) fn start(run: &Path, fence: Fence, lease_secs: u64) -> Result<Self, RunError> {
        // A connection of its own: the controller's is not shared across
        // threads.
        let state = RunState::open(run)?;
        Self::beating(
            move || state.renew(&fence, lease_secs, unix_now()),
            Duration::from_secs(lease_secs),
        )
        .map_err(|e| RunError::Io {
            path: run.to_path_buf(),
            message: format!("start the lease heartbeat: {e}"),
        })
    }

    /// Renews a lease of `lease` by `renew` every third of it, from now.
    fn beating(
        mut renew: impl FnMut() -> Result<(), RunStateError> + Send + 'static,
        lease: Duration,
    ) -> std::io::Result<Self> {
        let (stop, stopped) = mpsc::channel::<()>();
        let lost = Arc::new(OnceLock::new());
        let losing = Arc::clone(&lost);
        let period = (lease / 3).max(Duration::from_millis(50));
        let thread = std::thread::Builder::new()
            .name("splinter-lease".into())
            .spawn(move || {
                // The lease the controller was just granted lapses then.
                let mut lapses = Instant::now() + lease;
                while let Err(mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(period) {
                    match renewed(&mut renew, lapses, period, &stopped) {
                        Ok(true) => lapses = Instant::now() + lease,
                        Ok(false) => return,
                        Err(why) => {
                            let _ = losing.set(why);
                            return;
                        }
                    }
                }
            })?;
        Ok(Self {
            stop: Some(stop),
            thread: Some(thread),
            lost,
        })
    }

    /// Why the lease was lost, once it was: the run must stop.
    pub(crate) fn lost(&self) -> Option<&str> {
        self.lost.get().map(String::as_str)
    }

    /// A view of why the lease was lost, for a check the controller makes
    /// from its computations.
    pub(crate) fn losses(&self) -> Arc<OnceLock<String>> {
        Arc::clone(&self.lost)
    }
}

/// One renewal, tried again after a failure until it succeeds or the lease
/// lapses at `lapses`: `Ok(true)` renewed, `Ok(false)` the heartbeat was
/// stopped meanwhile, `Err` why the lease is lost.
fn renewed(
    renew: &mut impl FnMut() -> Result<(), RunStateError>,
    lapses: Instant,
    period: Duration,
    stopped: &mpsc::Receiver<()>,
) -> Result<bool, String> {
    let mut pause = FIRST_RETRY.min(period);
    loop {
        let why = match renew() {
            Ok(()) => return Ok(true),
            Err(e @ RunStateError::StaleFence { .. }) => {
                return Err(format!("another controller took the lease: {e}"));
            }
            Err(e) => e,
        };
        let left = lapses.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(format!(
                "the lease lapsed while its renewal kept failing: {why}"
            ));
        }
        if let Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) =
            stopped.recv_timeout(pause.min(left))
        {
            return Ok(false);
        }
        // A renewal after the lapse would renew a lease the controller
        // already went without.
        if Instant::now() >= lapses {
            return Err(format!(
                "the lease lapsed while its renewal kept failing: {why}"
            ));
        }
        pause = (pause * 2).min(period);
    }
}

impl Drop for Heartbeat {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A run's controller lease as a reader that is not its controller sees it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LeaseStatus {
    /// Who holds (or last held) it: `host:pid@pidns:start`.
    pub owner: String,
    /// Its fencing token.
    pub token: u64,
    /// When it lapses (or lapsed), in Unix seconds.
    pub expires_at: u64,
    /// Whether a controller may still hold it: it has not lapsed, and its
    /// holder is not provably gone (a process of this host and pid namespace
    /// that no longer runs).
    pub live: bool,
}

/// The controller lease of the run in `run` as of `now` (Unix seconds),
/// judged by a reader on the host `host` (the name its controllers give
/// [`controller_owner`]), read without writing anything; `None` when no
/// controller ever took it.
///
/// # Errors
/// The run state cannot be read.
pub fn lease_status(run: &Path, host: &str, now: u64) -> Result<Option<LeaseStatus>, RunError> {
    let Some(state) = RunState::open_read_only(run)? else {
        return Ok(None);
    };
    let me = controller_owner(host);
    Ok(state.lease()?.map(|lease| LeaseStatus {
        live: lease.expires_at > now && !holder_gone(&me, &lease.owner),
        owner: lease.owner,
        token: lease.token,
        expires_at: lease.expires_at,
    }))
}

/// This controller's name on a lease: `host:pid@pidns:start`, the host the
/// caller names, this process, the pid namespace it is numbered in and when
/// it started (clock ticks since boot): what a later controller needs to
/// prove the holder gone (`holder_gone`). Where `/proc` cannot say, the
/// namespace and start are `?` and no takeover is ever judged.
#[must_use]
pub fn controller_owner(host: &str) -> String {
    let pid = std::process::id();
    let (namespace, start) = (pid_namespace(), start_of(pid));
    format!(
        "{host}:{pid}@{}:{}",
        namespace.as_deref().unwrap_or("?"),
        start.map_or_else(|| "?".to_owned(), |s| s.to_string())
    )
}

/// The pid namespace this process is numbered in (`pid:[INODE]`).
fn pid_namespace() -> Option<String> {
    std::fs::read_link("/proc/self/ns/pid")
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
}

/// When process `pid` of this namespace started, in clock ticks since boot
/// (field 22 of `/proc/PID/stat`); `None` when there is no such process.
fn start_of(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The command name is parenthesised and may hold spaces: fields count
    // from after its closing parenthesis (field 3 onwards).
    let after = stat.rsplit_once(')')?.1;
    after.split_whitespace().nth(19)?.parse().ok()
}

/// A lease owner's parts: host, pid, pid namespace, start.
fn parts(owner: &str) -> Option<(&str, u32, &str, &str)> {
    let (host, rest) = owner.rsplit_once(':').and_then(|(head, start)| {
        let (host_pid, namespace) = head.split_once('@')?;
        let (host, pid) = host_pid.rsplit_once(':')?;
        Some((host, (pid, namespace, start)))
    })?;
    let (pid, namespace, start) = rest;
    Some((host, pid.parse().ok()?, namespace, start))
}

/// Whether the lease `holder` is provably a controller of this host that no
/// longer runs, judged by this controller `owner`: the same host and pid
/// namespace, and its pid either gone or now another process (its start
/// differs). Anything less (another namespace, a start `/proc` could not
/// read, an owner of another form) is not proof: the lease is waited out.
pub(crate) fn holder_gone(owner: &str, holder: &str) -> bool {
    holder_gone_by(owner, holder, &|pid| start_of(pid))
}

fn holder_gone_by(owner: &str, holder: &str, start: &dyn Fn(u32) -> Option<u64>) -> bool {
    let (Some(mine), Some(theirs)) = (parts(owner), parts(holder)) else {
        return false;
    };
    let (host, pid, namespace, started) = theirs;
    if host != mine.0 || namespace != mine.2 || namespace == "?" || started == "?" {
        return false;
    }
    match start(pid) {
        None => true,
        Some(now) => started.parse::<u64>().is_ok_and(|then| then != now),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    const LEASE: Duration = Duration::from_millis(900);

    /// Waits until the heartbeat says the lease is lost, bounded by a stall
    /// no heartbeat that reports takes.
    fn lost_within(beat: &Heartbeat, at_most: Duration) -> Option<String> {
        let began = Instant::now();
        while beat.lost().is_none() && began.elapsed() < at_most {
            std::thread::sleep(Duration::from_millis(10));
        }
        beat.lost().map(str::to_owned)
    }

    /// A renewal that fails and then succeeds again is retried in time: the
    /// lease is kept and renewing goes on.
    #[test]
    fn a_renewal_that_fails_for_a_while_is_retried_and_the_lease_kept() {
        let (asked, renewed) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (asking, renewing) = (Arc::clone(&asked), Arc::clone(&renewed));
        let beat = Heartbeat::beating(
            move || {
                // The first renewal fails three times over.
                if (1..=3).contains(&asking.fetch_add(1, Ordering::SeqCst)) {
                    return Err(RunStateError::Corrupt("disk I/O error".into()));
                }
                renewing.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            LEASE,
        )
        .unwrap();
        let began = Instant::now();
        while renewed.load(Ordering::SeqCst) < 3 && began.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(renewed.load(Ordering::SeqCst) >= 3, "renewing went on");
        assert_eq!(beat.lost(), None);
    }

    /// A renewal that keeps failing loses the lease once it lapses, and
    /// says why; it is never renewed after the lapse.
    #[test]
    fn a_renewal_that_keeps_failing_loses_the_lease_when_it_lapses() {
        let began = Instant::now();
        let beat = Heartbeat::beating(
            || Err(RunStateError::Corrupt("disk I/O error".into())),
            LEASE,
        )
        .unwrap();
        let why = lost_within(&beat, Duration::from_secs(60)).expect("the lease is lost");
        assert!(began.elapsed() >= LEASE, "lost before it lapsed: {why}");
        assert!(
            why.contains("lapsed") && why.contains("disk I/O error"),
            "{why}"
        );
    }

    /// A lease another controller took is lost at the first renewal, not
    /// tried again.
    #[test]
    fn a_lease_another_controller_took_is_lost_without_retrying() {
        let beat = Heartbeat::beating(
            || {
                Err(RunStateError::StaleFence {
                    presented: 1,
                    owner: "first".into(),
                    current: 2,
                })
            },
            LEASE,
        )
        .unwrap();
        let why = lost_within(&beat, Duration::from_secs(60)).expect("the lease is lost");
        assert!(why.contains("another controller took the lease"), "{why}");
    }

    /// A holder is taken over only when it is provably gone: the same host
    /// and namespace with its pid absent or reused; another namespace, an
    /// unreadable start or a foreign owner is waited out.
    #[test]
    fn a_holder_is_taken_over_only_when_provably_gone() {
        let me = "node:10@pid:[7]:500";
        let alive = |pid: u32| (pid == 42).then_some(900);
        assert!(
            !holder_gone_by(me, "node:42@pid:[7]:900", &alive),
            "the same process runs"
        );
        assert!(
            holder_gone_by(me, "node:42@pid:[7]:100", &alive),
            "its pid is another process now"
        );
        assert!(
            holder_gone_by(me, "node:43@pid:[7]:100", &alive),
            "its pid is gone"
        );
        assert!(
            !holder_gone_by(me, "node:43@pid:[9]:100", &alive),
            "another namespace: not ours to judge"
        );
        assert!(
            !holder_gone_by(me, "other:43@pid:[7]:100", &alive),
            "another host"
        );
        assert!(
            !holder_gone_by(me, "node:43@?:?", &alive),
            "nothing to prove it by"
        );
        assert!(
            !holder_gone_by(me, "node:43", &alive),
            "an owner of another form"
        );
        assert!(!holder_gone_by("node:10@?:?", "node:43@?:?", &alive));
    }

    /// This process's own name proves it alive to itself.
    #[test]
    fn this_controller_is_never_judged_gone() {
        let me = controller_owner("node");
        assert!(!holder_gone(&me, &me), "{me}");
    }
}
