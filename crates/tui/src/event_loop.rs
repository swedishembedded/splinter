// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interactive tools whose input never waits
// for data or for the terminal, for its clients. If your team needs
// expertise in event-driven interface design, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The event loop: the one thread that owns the state and the model.
//!
//! Input is drained before data; a key is reduced and drawn at once, while
//! the readers' updates are applied as they come and shown at most once a
//! [`FRAME`]. Nothing is drawn while the terminal's writer is still busy
//! with earlier frames, so a stalled terminal costs frames, never input.
//! The effects the reducer asks for (the readers to run, a suspension, a
//! request of the project, the terminal handed to `splinter play`, the end)
//! are performed here and nowhere else; a request runs on the control
//! thread ([`Controls`]) and its outcome comes back as an event.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, never, select, Receiver};
use splinter_app::control::{Outcome, ProjectControl, Request};
use splinter_app::model::RunId;
use splinter_app::read::ProjectSource;
use splinter_app::{reduce, Effect, Event, Model, State};

use crate::controls::Controls;
use crate::hits::HitMap;
use crate::mouse::MouseTracker;
use crate::readers::Readers;
use crate::render::render;
use crate::terminal::{spawn_input, Input, InputGate, Term};

/// Data changes are shown at most once per frame; input at once.
pub const FRAME: Duration = Duration::from_millis(50);
/// How long the loop sleeps with nothing to do (status messages expire on
/// the tick).
const TICK: Duration = Duration::from_millis(500);
/// The most input events reduced before anything is drawn.
const INPUT_BATCH: usize = 64;

/// Whether the model's changes are reduced now.
fn data_due(changed: bool, since_frame: Duration) -> bool {
    changed && since_frame >= FRAME
}

/// Whether a changed state is drawn now: at once after input, else once a
/// frame, and only when the terminal takes a frame (asked last).
fn draw_due(
    dirty: bool,
    urgent: bool,
    since_frame: Duration,
    ready: impl FnOnce() -> bool,
) -> bool {
    dirty && (urgent || since_frame >= FRAME) && ready()
}

/// How long to wait for the next event: the tick, and no longer than the
/// next frame while something waits to be shown.
fn wait_for(waiting: bool, since_frame: Duration) -> Duration {
    if waiting {
        FRAME
            .saturating_sub(since_frame)
            .max(Duration::from_millis(5))
    } else {
        TICK
    }
}

/// SIGTERM, SIGHUP and SIGINT end the session (the terminal is given back
/// by the loop's own exit).
fn spawn_signals() -> Receiver<i32> {
    let (tx, rx) = bounded(4);
    let signals = signal_hook::iterator::Signals::new([
        signal_hook::consts::SIGTERM,
        signal_hook::consts::SIGHUP,
        signal_hook::consts::SIGINT,
    ]);
    match signals {
        Ok(mut signals) => {
            let spawned = std::thread::Builder::new()
                .name("splinter-tui-signals".into())
                .spawn(move || {
                    for signal in signals.forever() {
                        let _ = tx.try_send(signal);
                    }
                });
            if spawned.is_err() {
                return never();
            }
            rx
        }
        Err(_) => never(),
    }
}

/// What the loop owns.
struct Loop {
    /// First, so the terminal is given back before anything else stops.
    term: Term,
    state: State,
    model: Model,
    readers: Readers,
    hits: HitMap,
    mouse: MouseTracker,
    effects: Vec<Effect>,
    last_frame: Instant,
    /// Updates were applied since the model was last reduced.
    changed: bool,
    /// Input arrived since the last frame: draw without waiting for one.
    urgent: bool,
    /// What performs requests of the project, when the session may make
    /// them.
    control: Option<(Arc<dyn ProjectControl>, Controls)>,
    /// Holds the input thread while the terminal is handed over.
    gate: Arc<InputGate>,
    /// The signals that end the session; those a played session raised on
    /// its terminal are dropped when it ends.
    signals: Receiver<i32>,
    /// Outcomes reduced as events before the next input.
    outcomes: Vec<Outcome>,
}

impl Loop {
    fn input(&mut self, input: Input) -> Option<Event> {
        self.urgent = true;
        match input {
            Input::Key(key) => Some(Event::Key(key)),
            Input::Mouse(raw) => self
                .mouse
                .translate(raw, &self.hits, Instant::now())
                .map(Event::Mouse),
            Input::Resize(width, height) => {
                let _ = self.term.resized();
                Some(Event::Resize { width, height })
            }
        }
    }

    fn reduce(&mut self, event: Event) {
        reduce(
            &mut self.state,
            &self.model,
            event,
            Instant::now(),
            &mut self.effects,
        );
    }

    /// Reduces the events and performs their effects; true ends the loop.
    fn handle(&mut self, events: Vec<Event>) -> io::Result<bool> {
        let mut end = false;
        for event in events {
            self.reduce(event);
            end |= self.perform()?;
        }
        Ok(end)
    }

    /// Performs the effects asked for; true ends the loop.
    fn perform(&mut self) -> io::Result<bool> {
        let mut end = false;
        for effect in std::mem::take(&mut self.effects) {
            match effect {
                Effect::Subscribe(wanted) => {
                    self.readers.subscribe(&wanted);
                    self.model.retain(&wanted);
                }
                Effect::Reread(sub) => self.readers.reread(&sub),
                Effect::Suspend => {
                    self.term.suspend()?;
                    self.state.dirty = true;
                    self.urgent = true;
                }
                Effect::Quit => end = true,
                Effect::Control(request) => self.submit(request),
                Effect::Play { run, stage, task } => self.play(&run, &stage, &task)?,
                Effect::Attach { run, attempt } => self.attach(&run, &attempt)?,
            }
        }
        Ok(end)
    }

    /// Hands `request` to the control thread, or answers it as refused.
    fn submit(&mut self, request: Request) {
        let refused = match &self.control {
            Some((_, controls)) => controls.submit(request).err(),
            None => Some(request),
        };
        if let Some(request) = refused {
            self.outcomes.push(Outcome::Failed {
                what: request.what(),
                error: "this session cannot act on the project".into(),
            });
        }
    }

    /// Hands the terminal to `splinter play` for one session, takes it
    /// back, then continues the run as a detached job so the session
    /// reaches what depends on it.
    fn play(&mut self, run: &RunId, stage: &str, task: &str) -> io::Result<()> {
        let command = match &self.control {
            Some((control, _)) => control.play_command(run, stage, task),
            None => Err("this session cannot act on the project".into()),
        };
        let what = format!("playing {task}");
        let Some(status) = self.hand_over(command, &what)? else {
            return Ok(());
        };
        let outcome = match status {
            Ok(status) if status.success() => {
                self.submit(Request::Resume { run: run.clone() });
                Outcome::Done(format!("played {task}; continuing {}", run.0))
            }
            Ok(status) => Outcome::Failed {
                what,
                error: format!("splinter play ended with {status}"),
            },
            Err(error) => Outcome::Failed { what, error },
        };
        self.outcomes.push(outcome);
        Ok(())
    }

    /// Hands the terminal to a running attempt's session in sven's own
    /// interface (`splinter attempts attach`) and takes it back when the
    /// person detaches; the attempt goes on.
    fn attach(&mut self, run: &RunId, attempt: &str) -> io::Result<()> {
        let command = match &self.control {
            Some((control, _)) => control.attach_command(run, attempt),
            None => Err("this session cannot act on the project".into()),
        };
        let what = format!("attaching to {attempt}");
        let Some(status) = self.hand_over(command, &what)? else {
            return Ok(());
        };
        self.outcomes.push(match status {
            Ok(status) if status.success() => {
                Outcome::Done(format!("detached from {attempt}; it goes on"))
            }
            Ok(status) => Outcome::Failed {
                what,
                error: format!("splinter attempts attach ended with {status}"),
            },
            Err(error) => Outcome::Failed { what, error },
        });
        Ok(())
    }

    /// Runs `command` on the terminal, holding the workbench's input until
    /// it ends; `None` when there was no command to run (its refusal is an
    /// outcome already), else how it ended or why it could not start.
    fn hand_over(
        &mut self,
        command: Result<Vec<String>, String>,
        what: &str,
    ) -> io::Result<Option<Result<std::process::ExitStatus, String>>> {
        let command = command.and_then(|command| {
            if command.is_empty() {
                Err("no command does it".to_owned())
            } else {
                Ok(command)
            }
        });
        let command = match command {
            Ok(command) => command,
            Err(error) => {
                self.outcomes.push(Outcome::Failed {
                    what: what.to_owned(),
                    error,
                });
                return Ok(None);
            }
        };
        self.gate.hold();
        let ended = self.term.hand_over(|| {
            std::process::Command::new(&command[0])
                .args(&command[1..])
                .status()
        });
        self.gate.release();
        // An interrupt typed into the handed-over session is the session's.
        while self.signals.try_recv().is_ok() {}
        self.state.dirty = true;
        self.urgent = true;
        Ok(Some(ended?.map_err(|e| format!("{}: {e}", command[0]))))
    }

    /// Reduces the model's changes and draws a changed state when due.
    fn show(&mut self) -> io::Result<bool> {
        let since = self.last_frame.elapsed();
        let mut end = false;
        if data_due(self.changed, since) {
            self.changed = false;
            self.reduce(Event::Data);
            end = self.perform()?;
        }
        if draw_due(self.state.dirty, self.urgent, since, || self.term.ready()) {
            let (state, model, hits) = (&self.state, &self.model, &mut self.hits);
            if self.term.draw(|frame| render(frame, state, model, hits))? {
                self.state.dirty = false;
                self.urgent = false;
                self.last_frame = Instant::now();
            }
        }
        Ok(end)
    }
}

/// Runs the workbench over `source` on this terminal until it is quit,
/// acting on the project through `control` (none: every action is refused,
/// as in a read-only session).
///
/// # Errors
/// The terminal cannot be taken or drawn on.
pub fn run(
    source: Arc<dyn ProjectSource>,
    control: Option<Arc<dyn ProjectControl>>,
    mouse: bool,
    read_only: bool,
) -> io::Result<()> {
    let signals = spawn_signals();
    let term = Term::start(mouse)?;
    let stop = Arc::new(AtomicBool::new(false));
    let gate = Arc::new(InputGate::default());
    let input = spawn_input(Arc::clone(&stop), Arc::clone(&gate));
    let (readers, updates) = Readers::new(source);
    let read_only = read_only || control.is_none();
    let (control, outcomes) = match control {
        Some(control) => {
            let (controls, outcomes) = Controls::new(Arc::clone(&control));
            (Some((control, controls)), outcomes)
        }
        None => (None, never()),
    };
    let mut l = Loop {
        term,
        state: State::new(read_only),
        model: Model::default(),
        readers,
        hits: HitMap::default(),
        mouse: MouseTracker::default(),
        effects: Vec::new(),
        last_frame: Instant::now()
            .checked_sub(FRAME)
            .unwrap_or_else(Instant::now),
        changed: false,
        urgent: true,
        control,
        gate,
        signals: signals.clone(),
        outcomes: Vec::new(),
    };
    let (width, height) = l.term.size();
    l.reduce(Event::Resize { width, height });
    let result = l.perform().and_then(|_| loop {
        let mut events: Vec<Event> = l.outcomes.drain(..).map(Event::Controlled).collect();
        for raw in input.try_iter().take(INPUT_BATCH) {
            events.extend(l.input(raw));
        }
        if events.is_empty() {
            if l.show()? {
                break Ok(());
            }
            let timeout = wait_for(l.changed || l.state.dirty, l.last_frame.elapsed());
            select! {
                recv(input) -> raw => match raw {
                    Ok(raw) => events.extend(l.input(raw)),
                    Err(_) => break Ok(()),
                },
                recv(updates) -> update => if let Ok(update) = update {
                    l.model.apply(update);
                    // Whatever else arrived meanwhile is shown in the same frame.
                    while let Ok(more) = updates.try_recv() {
                        l.model.apply(more);
                    }
                    l.changed = true;
                },
                recv(outcomes) -> outcome => if let Ok(outcome) = outcome {
                    l.urgent = true;
                    events.push(Event::Controlled(outcome));
                },
                recv(signals) -> _ => break Ok(()),
                default(timeout) => events.push(Event::Tick),
            }
        }
        if l.handle(events)? {
            break Ok(());
        }
    });
    stop.store(true, Ordering::Relaxed);
    drop(l);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn data_is_shown_at_most_once_a_frame_and_input_at_once() {
        assert!(data_due(true, FRAME));
        assert!(!data_due(true, FRAME - MS));
        assert!(!data_due(false, FRAME * 4));
        let ready = || true;
        assert!(draw_due(true, true, Duration::ZERO, ready));
        assert!(!draw_due(true, false, FRAME - MS, ready));
        assert!(draw_due(true, false, FRAME, ready));
        assert!(!draw_due(false, true, FRAME, ready));
    }

    #[test]
    fn nothing_is_drawn_while_the_terminal_writer_is_busy() {
        assert!(!draw_due(true, true, FRAME * 10, || false));
        // The terminal is asked only when there is something to draw.
        assert!(!draw_due(false, true, FRAME, || panic!("asked")));
    }

    #[test]
    fn the_loop_sleeps_to_the_tick_or_to_the_next_frame() {
        assert_eq!(wait_for(false, Duration::ZERO), TICK);
        assert_eq!(wait_for(true, Duration::ZERO), FRAME);
        assert_eq!(wait_for(true, FRAME * 3), MS * 5);
    }
}
