// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches tested the way a
// person uses them, for its clients. If your team needs expertise in
// end-to-end testing of terminal software, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The real binary on a pseudo-terminal of its own, its screen read by a
//! terminal emulator: what every workbench journey drives.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The terminal's columns.
pub(crate) const COLUMNS: u16 = 110;
/// The terminal's rows.
pub(crate) const ROWS: u16 = 32;

/// A pseudo-terminal pair of this size; neither end is inherited by a child
/// that is not given it (tests run side by side).
fn open_pty() -> (OwnedFd, OwnedFd) {
    let flags = libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC;
    // SAFETY: plain libc calls on descriptors and buffers owned here.
    unsafe {
        let master = libc::posix_openpt(flags);
        assert!(master >= 0, "posix_openpt");
        let master = OwnedFd::from_raw_fd(master);
        assert_eq!(libc::grantpt(master.as_raw_fd()), 0, "grantpt");
        assert_eq!(libc::unlockpt(master.as_raw_fd()), 0, "unlockpt");
        let mut name = [0 as libc::c_char; 128];
        assert_eq!(
            libc::ptsname_r(master.as_raw_fd(), name.as_mut_ptr(), name.len()),
            0,
            "ptsname_r"
        );
        let slave = libc::open(name.as_ptr(), flags);
        assert!(slave >= 0, "open the terminal's slave end");
        let slave = OwnedFd::from_raw_fd(slave);
        let size = libc::winsize {
            ws_row: ROWS,
            ws_col: COLUMNS,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        libc::ioctl(slave.as_raw_fd(), libc::TIOCSWINSZ, &size);
        (master, slave)
    }
}

/// The binary on a terminal of its own.
pub(crate) struct Session {
    pub(crate) child: Child,
    pub(crate) master: std::fs::File,
    pub(crate) screen: Arc<Mutex<vt100::Parser>>,
    pub(crate) raw: Arc<Mutex<Vec<u8>>>,
}

impl Session {
    pub(crate) fn launch(args: &[&str]) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_splinter"));
        command.args(args);
        Self::spawn(command)
    }

    /// `splinter ARGS` in `dir`, its home and state there too.
    pub(crate) fn launch_in(dir: &std::path::Path, args: &[&str]) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_splinter"));
        command
            .current_dir(dir)
            .env("HOME", dir.join(".home"))
            .arg("--state")
            .arg(dir.join(".state"))
            .args(args);
        Self::spawn(command)
    }

    fn spawn(mut command: Command) -> Self {
        let (master, slave) = open_pty();
        let fd = slave.as_raw_fd();
        command
            .env("TERM", "xterm-256color")
            .stdin(Stdio::from(slave.try_clone().unwrap()))
            .stdout(Stdio::from(slave.try_clone().unwrap()))
            .stderr(Stdio::from(slave));
        // SAFETY: only async-signal-safe calls between fork and exec: the
        // child leads a session whose controlling terminal is the slave, as
        // a login shell's child would.
        unsafe {
            command.pre_exec(move || {
                libc::setsid();
                libc::ioctl(fd, libc::TIOCSCTTY as _, 0);
                Ok(())
            });
        }
        let child = command.spawn().expect("spawn splinter");
        let master = std::fs::File::from(master);
        let rows = std::num::NonZeroU16::new(ROWS).unwrap();
        let columns = std::num::NonZeroU16::new(COLUMNS).unwrap();
        let screen = Arc::new(Mutex::new(vt100::Parser::new(rows, columns, 0)));
        let raw = Arc::new(Mutex::new(Vec::new()));
        let (mut reader, shown, kept) = (
            master.try_clone().unwrap(),
            Arc::clone(&screen),
            Arc::clone(&raw),
        );
        std::thread::spawn(move || {
            let mut buffer = [0u8; 65536];
            while let Ok(n) = reader.read(&mut buffer) {
                if n == 0 {
                    break;
                }
                shown.lock().unwrap().process(&buffer[..n]);
                kept.lock().unwrap().extend_from_slice(&buffer[..n]);
            }
        });
        Self {
            child,
            master,
            screen,
            raw,
        }
    }

    pub(crate) fn text(&self) -> String {
        self.screen.lock().unwrap().screen().contents()
    }

    /// The cell where `needle` is drawn, from 1 as the terminal counts.
    pub(crate) fn cell_of(&self, needle: &str) -> (usize, usize) {
        let text = self.text();
        text.lines()
            .enumerate()
            .find_map(|(row, line)| {
                line.find(needle)
                    .map(|byte| (line[..byte].chars().count() + 1, row + 1))
            })
            .unwrap_or_else(|| panic!("{needle:?} is not on the screen:\n{text}"))
    }

    /// A left click at a cell, as an SGR mouse report.
    pub(crate) fn click(&mut self, (column, row): (usize, usize)) {
        self.press(format!("\x1b[<0;{column};{row}M\x1b[<0;{column};{row}m").as_bytes());
    }

    /// Waits until the screen shows `needle`, failing with the screen.
    pub(crate) fn wait_for(&self, needle: &str, within: Duration) {
        let until = Instant::now() + within;
        while Instant::now() < until {
            if self.text().contains(needle) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("the screen never showed {needle:?}:\n{}", self.text());
    }

    /// Waits until the screen no longer shows `needle`: what a key closed is
    /// gone, so the next key is read on its own, failing with the screen.
    pub(crate) fn wait_gone(&self, needle: &str, within: Duration) {
        let until = Instant::now() + within;
        while Instant::now() < until {
            if !self.text().contains(needle) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("the screen still shows {needle:?}:\n{}", self.text());
    }

    /// Waits until a line of the screen shows both `needle` and `with`.
    pub(crate) fn wait_for_line(&self, needle: &str, with: &str, within: Duration) {
        let until = Instant::now() + within;
        while Instant::now() < until {
            if self
                .text()
                .lines()
                .any(|l| l.contains(needle) && l.contains(with))
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("no line showed {needle:?} with {with:?}:\n{}", self.text());
    }

    pub(crate) fn press(&mut self, keys: &[u8]) {
        self.master.write_all(keys).unwrap();
        self.master.flush().unwrap();
    }

    /// Waits for the process to end, failing after `within`.
    pub(crate) fn exit(&mut self, within: Duration) -> std::process::ExitStatus {
        let until = Instant::now() + within;
        while Instant::now() < until {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        panic!("splinter tui did not exit:\n{}", self.text());
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
