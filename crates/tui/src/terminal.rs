// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces that stay responsive
// over a stalled SSH session and always give the terminal back, for its
// clients. If your team needs expertise in robust terminal software, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The real terminal.
//!
//! - Keys and the mouse are read on a thread of their own (from the
//!   controlling terminal, so a redirected standard input does not take the
//!   keyboard away) and delivered over a bounded channel: pointer motion is
//!   dropped when the channel is full, a key never is.
//! - Frames are written by a writer thread with room for two. When the
//!   terminal stops reading (a stalled SSH session, a paused multiplexer
//!   pane) [`Term::ready`] says so, the event loop draws nothing, and the
//!   next frame is drawn whole once the writer caught up: nothing else ever
//!   waits for the terminal.
//! - The terminal is restored on exit, on a panic and around a suspension
//!   (Ctrl+Z), and the cursor position is never asked of it.

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use crossterm::event::{
    self, Event as RawEvent, KeyCode as RawKey, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent,
    MouseEventKind,
};
use crossterm::{cursor, execute, terminal};
use ratatui::backend::{Backend, ClearType, CrosstermBackend, WindowSize};
use ratatui::buffer::Cell;
use ratatui::layout::{Position, Size};
use ratatui::{Frame, Terminal};
use splinter_app::input::{Key, KeyCode};

/// What the input thread delivers.
#[derive(Clone, Debug)]
pub enum Input {
    /// A key.
    Key(Key),
    /// The mouse.
    Mouse(MouseEvent),
    /// The terminal's new size.
    Resize(u16, u16),
}

/// How many input events wait at most.
const INPUT_QUEUE: usize = 512;
/// How many frames wait for the terminal at most.
const FRAME_QUEUE: usize = 2;

/// A key as the workbench names it; `None` for a release or a key it does
/// not use.
#[must_use]
pub fn key(event: KeyEvent) -> Option<Key> {
    if event.kind == KeyEventKind::Release {
        return None;
    }
    let ctrl = event.modifiers.contains(KeyModifiers::CONTROL);
    let alt = event.modifiers.contains(KeyModifiers::ALT);
    let code = match event.code {
        RawKey::Char(c) => KeyCode::Char(if ctrl { c.to_ascii_lowercase() } else { c }),
        RawKey::Enter => KeyCode::Enter,
        RawKey::Esc => KeyCode::Esc,
        RawKey::Backspace => KeyCode::Backspace,
        RawKey::Tab => KeyCode::Tab,
        RawKey::BackTab => KeyCode::BackTab,
        RawKey::Up => KeyCode::Up,
        RawKey::Down => KeyCode::Down,
        RawKey::Left => KeyCode::Left,
        RawKey::Right => KeyCode::Right,
        RawKey::Home => KeyCode::Home,
        RawKey::End => KeyCode::End,
        RawKey::PageUp => KeyCode::PageUp,
        RawKey::PageDown => KeyCode::PageDown,
        RawKey::Delete => KeyCode::Delete,
        RawKey::F(n) => KeyCode::F(n),
        _ => return None,
    };
    let shift = event.modifiers.contains(KeyModifiers::SHIFT)
        && !matches!(code, KeyCode::Char(_) | KeyCode::BackTab);
    Some(Key {
        code,
        ctrl,
        alt,
        shift,
    })
}

/// How the input thread is held while another program reads the terminal.
#[derive(Debug, Default)]
pub struct InputGate {
    /// Asked to stop reading.
    held: AtomicBool,
    /// Not reading, and will not until let go.
    parked: AtomicBool,
}

impl InputGate {
    /// Stops the input thread reading the terminal and returns once it has
    /// (at most [`DRAIN`]), so a program the terminal is handed to gets
    /// every key.
    pub fn hold(&self) {
        self.held.store(true, Ordering::SeqCst);
        let until = Instant::now() + DRAIN;
        while !self.parked.load(Ordering::SeqCst) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Lets the input thread read again.
    pub fn release(&self) {
        self.held.store(false, Ordering::SeqCst);
    }
}

/// Starts the input thread; it ends when `stop` is set or nobody reads, and
/// reads nothing while `gate` holds it.
#[must_use]
pub fn spawn_input(stop: Arc<AtomicBool>, gate: Arc<InputGate>) -> Receiver<Input> {
    let (tx, rx) = bounded(INPUT_QUEUE);
    // A thread that cannot start drops its sender with its closure, and the
    // event loop sees the input end.
    let _ = std::thread::Builder::new()
        .name("splinter-tui-input".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if gate.held.load(Ordering::SeqCst) {
                    gate.parked.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                gate.parked.store(false, Ordering::SeqCst);
                // Polled, so the thread notices a stop, a suspension and a
                // hold.
                match event::poll(Duration::from_millis(100)) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(_) => break,
                }
                let input = match event::read() {
                    Ok(RawEvent::Key(k)) => key(k).map(Input::Key),
                    Ok(RawEvent::Mouse(m)) => Some(Input::Mouse(m)),
                    Ok(RawEvent::Resize(w, h)) => Some(Input::Resize(w, h)),
                    Ok(_) => None,
                    Err(_) => break,
                };
                let Some(input) = input else { continue };
                let motion = matches!(&input, Input::Mouse(m) if matches!(m.kind, MouseEventKind::Moved | MouseEventKind::Drag(_)));
                let sent = if motion {
                    !matches!(tx.try_send(input), Err(TrySendError::Disconnected(_)))
                } else {
                    tx.send(input).is_ok()
                };
                if !sent {
                    break;
                }
            }
        });
    rx
}

/// How long the terminal is given to take the frames in flight before it
/// is restored.
const DRAIN: Duration = Duration::from_secs(1);

/// A `Write` that hands each complete frame to the writer thread.
struct FrameWriter {
    buffer: Vec<u8>,
    frames: Sender<Vec<u8>>,
    /// Frames handed over and not yet written.
    in_flight: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
}

impl Write for FrameWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.buffer.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let frame = std::mem::take(&mut self.buffer);
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        if self.frames.try_send(frame).is_err() {
            // Lost: the next frame must be drawn whole.
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.dropped.store(true, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// The crossterm backend, without asking the terminal where its cursor is:
/// the workbench owns the whole alternate screen, and a terminal that does
/// not answer (or a stalled one) would block the question.
struct Quiet(CrosstermBackend<FrameWriter>);

impl Backend for Quiet {
    type Error = io::Error;

    fn draw<'a, I>(&mut self, content: I) -> io::Result<()>
    where
        I: Iterator<Item = (u16, u16, &'a Cell)>,
    {
        self.0.draw(content)
    }
    fn hide_cursor(&mut self) -> io::Result<()> {
        self.0.hide_cursor()
    }
    fn show_cursor(&mut self) -> io::Result<()> {
        self.0.show_cursor()
    }
    fn get_cursor_position(&mut self) -> io::Result<Position> {
        Ok(Position::ORIGIN)
    }
    fn set_cursor_position<P: Into<Position>>(&mut self, position: P) -> io::Result<()> {
        self.0.set_cursor_position(position)
    }
    fn clear(&mut self) -> io::Result<()> {
        self.0.clear()
    }
    fn clear_region(&mut self, clear: ClearType) -> io::Result<()> {
        self.0.clear_region(clear)
    }
    fn size(&self) -> io::Result<Size> {
        self.0.size()
    }
    fn window_size(&mut self) -> io::Result<WindowSize> {
        self.0.window_size()
    }
    fn flush(&mut self) -> io::Result<()> {
        Backend::flush(&mut self.0)
    }
}

/// Button presses, drags and the wheel (`?1000h ?1002h`) in SGR encoding
/// (`?1006h`); not every motion (`?1003h`), which hover does not need.
const MOUSE_ON: &[u8] = b"\x1b[?1000h\x1b[?1002h\x1b[?1006h";
/// Off again, with the modes another program may have left on.
const MOUSE_OFF: &[u8] = b"\x1b[?1006l\x1b[?1015l\x1b[?1003l\x1b[?1002l\x1b[?1000l";

fn enter(mouse: bool) -> io::Result<()> {
    terminal::enable_raw_mode()?;
    let mut out = io::stdout();
    execute!(out, terminal::EnterAlternateScreen, cursor::Hide)?;
    if mouse {
        out.write_all(MOUSE_ON)?;
        out.flush()?;
    }
    Ok(())
}

/// Gives the terminal back as it was found; safe to call more than once.
pub fn restore() {
    let mut out = io::stdout();
    let _ = out.write_all(MOUSE_OFF);
    let _ = execute!(out, terminal::LeaveAlternateScreen, cursor::Show);
    let _ = out.flush();
    let _ = terminal::disable_raw_mode();
}

/// The terminal, while the workbench owns it.
pub struct Term {
    terminal: Terminal<Quiet>,
    in_flight: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
    mouse: bool,
}

impl Term {
    /// Takes the terminal: raw mode, the alternate screen, the mouse when
    /// `mouse`, and a panic hook that gives it back first.
    ///
    /// # Errors
    /// The terminal refuses a mode, or the writer cannot start.
    pub fn start(mouse: bool) -> io::Result<Self> {
        enter(mouse)?;
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore();
            previous(info);
        }));
        let (frames, pending) = bounded::<Vec<u8>>(FRAME_QUEUE);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let written = Arc::clone(&in_flight);
        std::thread::Builder::new()
            .name("splinter-tui-output".into())
            .spawn(move || {
                let mut out = io::stdout();
                for frame in pending {
                    let result = out.write_all(&frame).and_then(|()| out.flush());
                    written.fetch_sub(1, Ordering::SeqCst);
                    if result.is_err() {
                        break;
                    }
                }
            })?;
        let dropped = Arc::new(AtomicBool::new(false));
        let writer = FrameWriter {
            buffer: Vec::with_capacity(1 << 16),
            frames,
            in_flight: Arc::clone(&in_flight),
            dropped: Arc::clone(&dropped),
        };
        let mut terminal = Terminal::new(Quiet(CrosstermBackend::new(writer)))?;
        terminal.clear()?;
        Ok(Self {
            terminal,
            in_flight,
            dropped,
            mouse,
        })
    }

    /// Whether a frame can be handed over without waiting for the terminal.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.in_flight.load(Ordering::SeqCst) < FRAME_QUEUE
    }

    /// Waits, at most [`DRAIN`], for the frames in flight to be written, so
    /// the terminal is restored after them and not under them.
    fn drain(&self) {
        let until = Instant::now() + DRAIN;
        while self.in_flight.load(Ordering::SeqCst) > 0 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Draws a frame when the terminal takes one; whether it drew.
    ///
    /// # Errors
    /// The frame cannot be made.
    pub fn draw(&mut self, draw: impl FnOnce(&mut Frame<'_>)) -> io::Result<bool> {
        if !self.ready() {
            return Ok(false);
        }
        if self.dropped.swap(false, Ordering::Relaxed) {
            self.terminal.clear()?;
        }
        self.terminal.draw(draw)?;
        Ok(true)
    }

    /// The terminal's columns and rows.
    #[must_use]
    pub fn size(&self) -> (u16, u16) {
        self.terminal
            .size()
            .map_or((80, 24), |s| (s.width, s.height))
    }

    /// Follows a resize.
    ///
    /// # Errors
    /// The size cannot be read.
    pub fn resized(&mut self) -> io::Result<()> {
        self.terminal.autoresize()
    }

    /// Gives the terminal back, stops until resumed (Ctrl+Z), then takes it
    /// again and draws whole.
    ///
    /// # Errors
    /// The terminal cannot be taken back.
    pub fn suspend(&mut self) -> io::Result<()> {
        self.drain();
        restore();
        signal_hook::low_level::raise(signal_hook::consts::SIGTSTP)?;
        enter(self.mouse)?;
        self.terminal.clear()
    }

    /// Gives the terminal back as [`Term::suspend`] does, runs `program`
    /// (which reads and writes the terminal as it likes), then takes the
    /// terminal again and draws whole. The input thread must be held
    /// ([`InputGate::hold`]) for the program to get the keys.
    ///
    /// # Errors
    /// The terminal cannot be taken back.
    pub fn hand_over<T>(&mut self, program: impl FnOnce() -> T) -> io::Result<T> {
        self.drain();
        restore();
        let done = program();
        enter(self.mouse)?;
        self.terminal.clear()?;
        Ok(done)
    }
}

impl Drop for Term {
    fn drop(&mut self) {
        self.drain();
        restore();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_is_kept_on_keys_that_are_not_characters() {
        let shifted = |code| KeyEvent::new(code, KeyModifiers::SHIFT);
        assert_eq!(key(shifted(RawKey::End)), Some(Key::shift(KeyCode::End)));
        assert_eq!(key(shifted(RawKey::Char('A'))), Some(Key::ch('A')));
        assert_eq!(
            key(KeyEvent::new(RawKey::Char('Z'), KeyModifiers::CONTROL)),
            Some(Key::ctrl('z'))
        );
    }
}
