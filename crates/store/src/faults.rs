// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements crash-safe storage proven by killing it at
// every durability boundary, for its clients. If your team needs expertise in
// fault injection for storage systems then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The durability boundaries of the store's writes, for crash tests.
//!
//! A write that must survive a crash is a sequence of steps that each leave
//! the disk in a state recovery must handle (a blob synced, a temporary file
//! renamed into place, an intent recorded, a manifest committed). Each step's
//! end calls `boundary`. In an ordinary build it does nothing and compiles
//! away. Built with the `fault-injection` feature (the store's own tests are),
//! a test can record the boundaries an operation passes and then, in a child
//! process, end that process at any one of them, as a crash would: no
//! destructor runs and no cleanup follows. The test then reopens the store and
//! checks what survived.
//!
//! A full disk is the other failure every write must survive. Each write
//! that takes space on the disk (a blob's bytes, a file written then
//! renamed, the run state's commit, its event line and status file) calls
//! `space` first. In an ordinary build it does nothing; with the feature a
//! test can fill the disk at the write reached `at`-th, and that write and
//! every later one fail with `ENOSPC`, as on a disk that ran out of space,
//! until the test frees it again.

use std::io;

/// The end of a durability step named `name`.
#[inline]
pub(crate) fn boundary(name: &'static str) {
    #[cfg(feature = "fault-injection")]
    injection::reach(name);
    #[cfg(not(feature = "fault-injection"))]
    let _ = name;
}

/// The end of a durability step named `name` of a crate above the store
/// (an export written, a record committed), for the same crash tests: like
/// the store's own steps, it does nothing unless built with the
/// `fault-injection` feature.
#[inline]
pub fn crash_point(name: &'static str) {
    boundary(name);
}

/// A write named `name` that takes space on the disk: `ENOSPC` when a test
/// filled the disk, so the caller fails as it would on a full one.
#[inline]
pub(crate) fn space(name: &'static str) -> io::Result<()> {
    #[cfg(feature = "fault-injection")]
    return injection::write(name);
    #[cfg(not(feature = "fault-injection"))]
    {
        let _ = name;
        Ok(())
    }
}

/// Recording and arming boundaries, per thread (tests run side by side).
#[cfg(feature = "fault-injection")]
pub mod injection {
    use std::cell::RefCell;
    use std::io;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// The exit status of a process ended at a boundary.
    pub const CRASHED: i32 = 86;

    #[derive(Default)]
    struct State {
        seen: Vec<&'static str>,
        crash_at: Option<usize>,
        /// The writes that took space, in order.
        writes: Vec<&'static str>,
        /// From which write (counted in `writes`) the disk is full.
        full_from: Option<usize>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::default();
    }

    /// The boundaries of every thread of the process, once
    /// [`record_process`] or [`arm_process`] is called: a controller's stages
    /// run on threads of their own. Only a process that is itself a crash
    /// probe sets it, as every test thread of the process shares it.
    static PROCESS: Mutex<Option<State>> = Mutex::new(None);

    /// Records the boundaries every thread of the process reaches from now,
    /// in the order reached, without ending it.
    pub fn record_process() {
        *process() = Some(State::default());
    }

    /// Ends the process, with status [`CRASHED`] and the boundary's name on
    /// stderr, at the boundary reached `at`-th (from zero) on any thread
    /// after this call.
    pub fn arm_process(at: usize) {
        *process() = Some(State {
            crash_at: Some(at),
            ..State::default()
        });
    }

    /// Fills the disk for every thread of the process: the write reached
    /// `at`-th (from zero) on any thread after this call, and every later
    /// one, fails with `ENOSPC` until [`free_disk`].
    pub fn fill_disk_process(at: usize) {
        *process() = Some(State {
            full_from: Some(at),
            ..State::default()
        });
    }

    /// The writes that took space on every thread since
    /// [`record_process`] or [`fill_disk_process`], in order.
    #[must_use]
    pub fn writes_process() -> Vec<&'static str> {
        process()
            .as_ref()
            .map(|s| s.writes.clone())
            .unwrap_or_default()
    }

    /// The boundaries every thread passed since [`record_process`] or
    /// [`arm_process`], in order.
    #[must_use]
    pub fn seen_process() -> Vec<&'static str> {
        process()
            .as_ref()
            .map(|s| s.seen.clone())
            .unwrap_or_default()
    }

    fn process() -> MutexGuard<'static, Option<State>> {
        PROCESS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Forgets the boundaries seen and disarms.
    pub fn reset() {
        STATE.with(|s| *s.borrow_mut() = State::default());
    }

    /// Ends the process, with status [`CRASHED`], at the boundary reached
    /// `at`-th (from zero) after this call.
    pub fn arm(at: usize) {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.seen.clear();
            s.crash_at = Some(at);
        });
    }

    /// The boundaries passed since the last [`reset`] or [`arm`], in order.
    #[must_use]
    pub fn seen() -> Vec<&'static str> {
        STATE.with(|s| s.borrow().seen.clone())
    }

    /// Fills the disk for this thread: the write reached `at`-th (from
    /// zero) after this call, and every later one, fails with `ENOSPC`
    /// until [`free_disk`].
    pub fn fill_disk(at: usize) {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.writes.clear();
            s.full_from = Some(at);
        });
    }

    /// Frees the disk [`fill_disk`] or [`fill_disk_process`] filled; the
    /// writes seen are kept.
    pub fn free_disk() {
        if let Some(state) = process().as_mut() {
            state.full_from = None;
        }
        STATE.with(|s| s.borrow_mut().full_from = None);
    }

    /// The writes that took space since the last [`reset`] or
    /// [`fill_disk`], in order.
    #[must_use]
    pub fn writes() -> Vec<&'static str> {
        STATE.with(|s| s.borrow().writes.clone())
    }

    pub(crate) fn write(name: &'static str) -> io::Result<()> {
        let full = |state: &mut State| {
            let at = state.writes.len();
            state.writes.push(name);
            state.full_from.is_some_and(|from| at >= from)
        };
        let full = match process().as_mut() {
            Some(state) => full(state),
            None => STATE.with(|s| full(&mut s.borrow_mut())),
        };
        if full {
            Err(io::Error::from_raw_os_error(libc::ENOSPC))
        } else {
            Ok(())
        }
    }

    pub(crate) fn reach(name: &'static str) {
        if let Some(state) = process().as_mut() {
            let at = state.seen.len();
            state.seen.push(name);
            if state.crash_at == Some(at) {
                eprintln!("crashed at boundary {at}: {name}");
                std::process::exit(CRASHED);
            }
            return;
        }
        let crash = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let at = s.seen.len();
            s.seen.push(name);
            s.crash_at == Some(at)
        });
        if crash {
            // A crash: nothing after this step runs, not even destructors.
            std::process::exit(CRASHED);
        }
    }
}
