// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces whose expensive reads run only
// while someone looks at their result, for its clients. If your team needs
// expertise in responsive data tooling, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The readers: one thread per subscription, running only while a view on
//! screen subscribes to it, each delivering over one bounded channel to the
//! thread that owns the state.
//!
//! A list (runs, stages, trials, events, a training stage's curves, a run's
//! observation) is read again every [`REFRESH`], what reads the whole
//! project (its status, the job records, the inventory of its tasks) every
//! [`PROJECT_REFRESH`], each delivered only when it changed; a conversation is read
//! once, part by part, so the first steps show while the rest is read. A
//! reader whose subscription ends stops at its next check; one whose
//! delivery would block waits for room, never for longer than its
//! subscription lasts.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, SendTimeoutError, Sender};
use splinter_app::read::ProjectSource;
use splinter_app::{Subscription, Update};

/// How often a list is read again.
pub const REFRESH: Duration = Duration::from_secs(2);
/// How often what reads the whole project (its status, every run's
/// observation, the job records) is read again.
pub const PROJECT_REFRESH: Duration = Duration::from_secs(5);
/// How often the records of a snapshot are read again: a snapshot never
/// changes, and each read verifies it against its files, so it is read
/// again only to notice that it went.
pub const SNAPSHOT_REFRESH: Duration = Duration::from_secs(60);
/// How often a followed live session is read again.
pub const LIVE_REFRESH: Duration = Duration::from_millis(250);
/// How many steps of a conversation one part holds.
pub const PART: usize = 64;
/// How many events of a run are read.
pub const EVENTS: usize = 2000;
/// How many updates wait for the state's thread at most.
const QUEUE: usize = 64;
/// How often a waiting reader checks that it is still wanted.
const CHECK: Duration = Duration::from_millis(50);

/// The running readers.
pub struct Readers {
    source: Arc<dyn ProjectSource>,
    updates: Sender<Update>,
    running: BTreeMap<Subscription, Arc<AtomicBool>>,
}

impl Readers {
    /// Readers over `source`, and where their updates arrive.
    #[must_use]
    pub fn new(source: Arc<dyn ProjectSource>) -> (Self, Receiver<Update>) {
        let (updates, arrive) = bounded(QUEUE);
        (
            Self {
                source,
                updates,
                running: BTreeMap::new(),
            },
            arrive,
        )
    }

    /// Runs exactly the readers of `wanted`.
    pub fn subscribe(&mut self, wanted: &BTreeSet<Subscription>) {
        self.running.retain(|sub, stop| {
            let keep = wanted.contains(sub);
            if !keep {
                stop.store(true, Ordering::Relaxed);
            }
            keep
        });
        for sub in wanted {
            if !self.running.contains_key(sub) {
                let stop = Arc::new(AtomicBool::new(false));
                let (source, updates, flag) = (
                    Arc::clone(&self.source),
                    self.updates.clone(),
                    Arc::clone(&stop),
                );
                let task = sub.clone();
                let started = std::thread::Builder::new()
                    .name("splinter-tui-reader".into())
                    .spawn(move || read(&task, source.as_ref(), &updates, &flag));
                if started.is_ok() {
                    self.running.insert(sub.clone(), stop);
                }
            }
        }
    }

    /// Reads `sub` again now when its reader runs: the running reader is
    /// stopped (a read it has under way is never delivered) and a new one
    /// starts, which reads at once. Nothing when no view subscribes to it.
    pub fn reread(&mut self, sub: &Subscription) {
        if let Some(stop) = self.running.remove(sub) {
            stop.store(true, Ordering::Relaxed);
            let wanted: BTreeSet<Subscription> =
                self.running.keys().cloned().chain([sub.clone()]).collect();
            self.subscribe(&wanted);
        }
    }

    /// How many readers run.
    #[must_use]
    pub fn len(&self) -> usize {
        self.running.len()
    }

    /// Whether none runs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.running.is_empty()
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        for stop in self.running.values() {
            stop.store(true, Ordering::Relaxed);
        }
    }
}

/// Delivers `update` unless the reader was stopped first; false when it
/// should end.
fn deliver(updates: &Sender<Update>, stop: &AtomicBool, mut update: Update) -> bool {
    loop {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        match updates.send_timeout(update, CHECK) {
            Ok(()) => return true,
            Err(SendTimeoutError::Timeout(back)) => update = back,
            Err(SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}

/// Waits `for_` unless stopped first; false when stopped.
fn pause(stop: &AtomicBool, for_: Duration) -> bool {
    let until = Instant::now() + for_;
    while Instant::now() < until {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        std::thread::sleep(CHECK.min(until.saturating_duration_since(Instant::now())));
    }
    !stop.load(Ordering::Relaxed)
}

/// How often `sub` is read again.
fn refresh(sub: &Subscription) -> Duration {
    match sub {
        Subscription::Overview
        | Subscription::Jobs
        | Subscription::Inventory
        | Subscription::Snapshots
        | Subscription::Capabilities
        | Subscription::Trajectories(_) => PROJECT_REFRESH,
        Subscription::Curation => PROJECT_REFRESH,
        Subscription::SnapshotRecords(_) => SNAPSHOT_REFRESH,
        // A followed session is shown as it goes.
        Subscription::Live(_) => LIVE_REFRESH,
        _ => REFRESH,
    }
}

fn read(
    sub: &Subscription,
    source: &dyn ProjectSource,
    updates: &Sender<Update>,
    stop: &AtomicBool,
) {
    if let Subscription::Conversation(key) = sub {
        let mut from = 0;
        loop {
            let update = match source.conversation(key, from, PART) {
                Ok(page) => {
                    let read = page.steps.len();
                    let total = page.total;
                    let update = Update::ConversationPart {
                        key: key.clone(),
                        from,
                        steps: page.steps,
                        total,
                    };
                    if !deliver(updates, stop, update) {
                        return;
                    }
                    from += read;
                    if read == 0 || from >= total {
                        return;
                    }
                    continue;
                }
                Err(e) => Update::ConversationFailed(key.clone(), e),
            };
            deliver(updates, stop, update);
            return;
        }
    }
    let mut last: Option<Update> = None;
    loop {
        let update = match sub {
            Subscription::Runs => Update::Runs(source.runs()),
            Subscription::Stages(run) => Update::Stages(run.clone(), source.stages(run)),
            Subscription::Trials(run, stage) => {
                Update::Trials(run.clone(), stage.clone(), source.trials(run, stage))
            }
            Subscription::Events(run) => Update::Events(run.clone(), source.events(run, EVENTS)),
            Subscription::Training(run, stage) => {
                Update::Training(run.clone(), stage.clone(), source.training(run, stage))
            }
            Subscription::Overview => Update::Overview(source.overview()),
            Subscription::Observation(run) => {
                Update::Observation(run.clone(), source.observation(run))
            }
            Subscription::Jobs => Update::Jobs(source.jobs()),
            Subscription::Datasets(run) => Update::Datasets(run.clone(), source.datasets(run)),
            Subscription::Records(at) => Update::Records(at.clone(), source.records(at)),
            Subscription::TrialRecords(key) => {
                Update::TrialRecords(key.clone(), source.trial_records(key))
            }
            Subscription::Snapshots => Update::Snapshots(source.snapshots()),
            Subscription::SnapshotRecords(at) => {
                Update::SnapshotRecords(at.clone(), source.snapshot_records(at))
            }
            Subscription::Inventory => Update::Inventory(source.inventory()),
            Subscription::Capabilities => Update::Capabilities(source.capabilities()),
            Subscription::Trajectories(at) => {
                Update::Trajectories(at.clone(), source.trajectories(at))
            }
            Subscription::Attempts => Update::Attempts(source.attempts()),
            Subscription::Live(key) => Update::Live(key.clone(), source.live(key)),
            Subscription::Curation => Update::Curation(source.curation()),
            Subscription::Refinement(key) => {
                Update::Refinement(key.clone(), source.refinement(key))
            }
            Subscription::Conversation(_) => return,
        };
        if last.as_ref() != Some(&update) {
            if !deliver(updates, stop, update.clone()) {
                return;
            }
            last = Some(update);
        }
        if !pause(stop, refresh(sub)) {
            return;
        }
    }
}
