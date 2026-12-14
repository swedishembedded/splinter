// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal workbenches tested the way a
// person uses them, for its clients. If your team needs expertise in
// end-to-end testing of terminal software, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: the real binary in a pseudo-terminal, its screen read by a
//! terminal emulator. `splinter tui --demo` opens on the demo project's
//! runs; a person goes to the finished run's attempt stage, opens a trial's
//! conversation, goes back and quits; the terminal is given back (the
//! alternate screen left, the cursor shown, the mouse released) and the
//! demo project is removed. The mouse does the same by clicks the terminal
//! reports, Ctrl+Z hands the terminal back and takes it again, and
//! `--no-mouse` leaves the mouse to the terminal. Bare `splinter` opens the
//! workbench on a terminal inside a task repository and the REPL anywhere
//! else, and `splinter repl` the REPL everywhere. Playing an interactive
//! stage hands the terminal to the session and takes it back, and the run
//! resumed after it lists the new session among the stage's trials.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const COLUMNS: u16 = 110;
const ROWS: u16 = 32;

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
struct Session {
    child: Child,
    master: std::fs::File,
    screen: Arc<Mutex<vt100::Parser>>,
    raw: Arc<Mutex<Vec<u8>>>,
}

impl Session {
    fn launch(args: &[&str]) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_splinter"));
        command.args(args);
        Self::spawn(command)
    }

    /// `splinter ARGS` in `dir`, its home and state there too.
    fn launch_in(dir: &std::path::Path, args: &[&str]) -> Self {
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

    fn text(&self) -> String {
        self.screen.lock().unwrap().screen().contents()
    }

    /// The cell where `needle` is drawn, from 1 as the terminal counts.
    fn cell_of(&self, needle: &str) -> (usize, usize) {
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
    fn click(&mut self, (column, row): (usize, usize)) {
        self.press(format!("\x1b[<0;{column};{row}M\x1b[<0;{column};{row}m").as_bytes());
    }

    /// Waits until the screen shows `needle`, failing with the screen.
    fn wait_for(&self, needle: &str, within: Duration) {
        let until = Instant::now() + within;
        while Instant::now() < until {
            if self.text().contains(needle) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("the screen never showed {needle:?}:\n{}", self.text());
    }

    /// Waits until a line of the screen shows both `needle` and `with`.
    fn wait_for_line(&self, needle: &str, with: &str, within: Duration) {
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

    fn press(&mut self, keys: &[u8]) {
        self.master.write_all(keys).unwrap();
        self.master.flush().unwrap();
    }

    /// Waits for the process to end, failing after `within`.
    fn exit(&mut self, within: Duration) -> std::process::ExitStatus {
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

#[test]
fn a_trial_conversation_is_reached_and_left_and_the_terminal_is_given_back() {
    let mut s = Session::launch(&["tui", "--demo"]);
    // Building the demo runs the factory's controller three times.
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));
    let start = String::from_utf8_lossy(&s.raw.lock().unwrap()).into_owned();
    let demo = start
        .lines()
        .find_map(|l| l.split("building the demo project in ").nth(1))
        .map(|d| std::path::PathBuf::from(d.trim()))
        .expect("the demo says where it is built");
    assert!(demo.is_dir());

    // The finished run, its stage of student attempts, its first trial.
    s.press(b"G");
    s.wait_for("Stages of runs/vim", Duration::from_secs(10));
    s.press(b"lj\r");
    s.wait_for("Trials of local", Duration::from_secs(10));
    s.wait_for("train/001-first", Duration::from_secs(10));
    s.press(b"\r");
    s.wait_for(
        "Conversation of train/001-first#0.0",
        Duration::from_secs(10),
    );
    s.wait_for("user - step 1", Duration::from_secs(10));
    s.wait_for("tool vim-vim", Duration::from_secs(10));

    // Back to the trials; the run's training curves, by wall clock.
    s.press(b"\x0f");
    s.wait_for("Trials of local", Duration::from_secs(10));
    s.press(b"5");
    s.wait_for("Training lora-r8", Duration::from_secs(10));
    s.wait_for("selected step 30", Duration::from_secs(10));
    s.press(b"x");
    s.wait_for("loss by wall clock", Duration::from_secs(10));
    // The overview: what each run needs, as `project status` says.
    s.press(b"0");
    s.wait_for("Runs and what each needs", Duration::from_secs(20));
    s.wait_for("attention", Duration::from_secs(20));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());

    let raw = s.raw.lock().unwrap().clone();
    let text = String::from_utf8_lossy(&raw);
    let entered = text
        .rfind("\x1b[?1049h")
        .expect("the alternate screen was entered");
    let left = text
        .rfind("\x1b[?1049l")
        .expect("the alternate screen was left");
    assert!(left > entered);
    assert!(
        text[left..].contains("\x1b[?25h"),
        "the cursor is shown again"
    );
    assert!(text.contains("\x1b[?1000l"), "the mouse is released");
    assert!(!demo.exists(), "the demo project is removed on exit");
}

#[test]
fn a_new_run_is_started_watched_cancelled_on_a_yes_and_resumed() {
    let home = tempfile::tempdir().unwrap();
    // The execution worker: answers its version, then each batch sleeps
    // until killed, so the run stays running until it is cancelled.
    let pids = home.path().join("worker.pids");
    let worker = home.path().join("worker.sh");
    std::fs::write(
        &worker,
        format!(
            "#!/bin/sh\n[ \"$1\" = --version ] && {{ echo stand-in 1; exit 0; }}\n\
             echo $$ >> '{}'\nexec /bin/sleep 600\n",
            pids.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let mut s = Session::launch_in(
        home.path(),
        &["--harbor-worker", worker.to_str().unwrap(), "tui", "--demo"],
    );
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));

    // The form opens on the first recipe, the teacher's attempts alone,
    // checks it and shows its plan.
    s.press(b"+");
    s.wait_for("New run", Duration::from_secs(10));
    s.wait_for(
        "recipes/teacher.yaml (vim-teacher)",
        Duration::from_secs(20),
    );
    s.wait_for("params.seed: integer = (unbound)", Duration::from_secs(20));
    s.wait_for("valid; the run computes 2 stages", Duration::from_secs(30));
    s.wait_for("remote attempt.collect", Duration::from_secs(10));
    s.press(b"\t\t\t\t\t\r");
    s.wait_for("launched as job", Duration::from_secs(30));
    s.wait_for("Stages of runs/teacher", Duration::from_secs(30));
    s.press(b"0");
    s.wait_for_line("runs/teacher", "running", Duration::from_secs(60));

    // Cancelled once the dialog that names it gets a yes.
    s.press(b"1");
    s.wait_for("Stages of runs/teacher", Duration::from_secs(20));
    s.press(b"mjjj\r");
    s.wait_for("Cancel run runs/teacher?", Duration::from_secs(10));
    s.press(b"y");
    s.wait_for(
        "asked the controller of runs/teacher",
        Duration::from_secs(20),
    );
    s.press(b"0");
    s.wait_for_line("runs/teacher", "cancelled", Duration::from_secs(60));

    // Resumed as a detached job.
    s.press(b"1");
    s.wait_for("Stages of runs/teacher", Duration::from_secs(20));
    s.press(b"mjj\r");
    s.wait_for("launched as job", Duration::from_secs(30));
    s.press(b"0");
    s.wait_for_line("runs/teacher", "running", Duration::from_secs(60));

    // Stopped again before the demo goes, and every stand-in worker ended.
    s.press(b"1");
    s.wait_for("Stages of runs/teacher", Duration::from_secs(20));
    s.press(b"mjjj\ry");
    s.press(b"0");
    s.wait_for_line("runs/teacher", "cancelled", Duration::from_secs(60));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
    // A worker the controller has not killed yet is no part of the spec.
    let started = std::fs::read_to_string(&pids).unwrap_or_default();
    assert!(started.lines().count() >= 1, "the run reached its attempts");
    for pid in started.lines() {
        let _ = Command::new("kill").args(["-9", pid.trim()]).status();
    }
}

/// A stand-in execution worker whose `play` is a scripted session on the
/// terminal it is handed: it asks for a line, then writes the session as a
/// graded attempt, as the execution worker reports one.
const PLAYING_WORKER: &str = r#"#!/bin/sh
[ "$1" = --version ] && { echo stand-in 1; exit 0; }
[ "$1" = play ] || exit 3
while [ $# -gt 0 ]; do
  case "$1" in
    --spec) spec=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    *) shift ;;
  esac
done
printf 'scripted session: say something\n'
IFS= read -r said
slot=$(sed -n 's/.*"slot":\({[^}]*}\).*/\1/p' "$spec")
result='{"trial_name":"session","task_name":"vim/train-001-first","verifier_result":{"rewards":{"reward":1.0}},"exception_info":null}'
mkdir -p "$out/harbor/session" "$out/attempts/played/session"
printf '%s\n' "$result" > "$out/harbor/session/result.json"
printf '{"schema":"splinter.attempt/1","slot":%s,"attempt":0,"evidence":{"result":%s},"native_dir":"harbor/session","native_files":["harbor/session/result.json"],"agent_version":"stand-in 1"}\n' \
  "$slot" "$result" > "$out/attempts/played/session/0.json"
printf 'the session said %s\n' "$said"
"#;

#[test]
fn a_session_is_played_on_the_terminal_and_the_run_resumed_takes_it_in() {
    let home = tempfile::tempdir().unwrap();
    let worker = home.path().join("worker.sh");
    std::fs::write(&worker, PLAYING_WORKER).unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let mut s = Session::launch_in(
        home.path(),
        &["--harbor-worker", worker.to_str().unwrap(), "tui", "--demo"],
    );
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));

    // The demo's interactive stage, the one session played so far.
    s.press(b"Gk");
    s.wait_for("Stages of runs/played", Duration::from_secs(10));
    s.press(b"lj\r");
    s.wait_for("Trials of played", Duration::from_secs(10));
    s.wait_for_line("train/001-first", "#0.0", Duration::from_secs(10));

    // Play hands the terminal over; the scripted session completes.
    s.press(b"mjjjjjj\r");
    s.wait_for("scripted session: say something", Duration::from_secs(30));
    s.press(b"hello\r");
    // The workbench takes the terminal back and resumes the run detached.
    s.wait_for("Trials of played", Duration::from_secs(30));
    s.wait_for("continuing runs/played", Duration::from_secs(30));
    // The resumed run takes the new session in among the stage's trials.
    s.wait_for_line("train/001-first", "#1.0", Duration::from_secs(120));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
    let raw = String::from_utf8_lossy(&s.raw.lock().unwrap()).into_owned();
    assert!(
        raw.contains("the session said hello"),
        "the session had the terminal"
    );
}

#[test]
fn without_a_terminal_it_refuses_and_says_what_prints_instead() {
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .args(["tui", "--run", "nowhere"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(text.contains("standard output is not one"), "{text}");
}

#[test]
fn the_mouse_opens_what_it_clicks_and_ctrl_z_hands_the_terminal_back() {
    let mut s = Session::launch(&["tui", "--demo"]);
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));
    // A click on a run, a click and a double click on a stage of trials.
    let run = s.cell_of("runs/vim ");
    s.click(run);
    s.wait_for("Stages of runs/vim", Duration::from_secs(10));
    // Its stages show once read; until then the pane says it is reading.
    s.wait_for("local *", Duration::from_secs(10));
    let stage = s.cell_of("local *");
    s.click(stage);
    s.click(stage);
    s.wait_for("Trials of local", Duration::from_secs(10));
    // A click on a tab.
    let tab = s.cell_of("4 Events");
    s.click(tab);
    s.wait_for("Events of runs/vim", Duration::from_secs(10));

    // Ctrl+Z gives the terminal back, stops, and takes the terminal again
    // once continued. The process here leads its own session, a process
    // group the kernel never stops on SIGTSTP, so it continues at once: what
    // is seen is the terminal given back and taken again.
    let before = s.raw.lock().unwrap().len();
    s.press(b"\x1a");
    let until = Instant::now() + Duration::from_secs(10);
    let taken_again = loop {
        let after = String::from_utf8_lossy(&s.raw.lock().unwrap()[before..]).into_owned();
        match (after.find("\x1b[?1049l"), after.rfind("\x1b[?1049h")) {
            (Some(left), Some(entered)) if entered > left => break true,
            _ if Instant::now() > until => break false,
            _ => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    assert!(taken_again, "the terminal was given back and taken again");
    s.wait_for("Events of runs/vim", Duration::from_secs(10));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
}

#[test]
fn without_the_mouse_the_terminal_keeps_it() {
    let mut s = Session::launch(&["tui", "--demo", "--no-mouse"]);
    s.wait_for("Stages of runs/fork-r16", Duration::from_secs(300));
    s.press(b"q");
    assert!(s.exit(Duration::from_secs(20)).success());
    let raw = String::from_utf8_lossy(&s.raw.lock().unwrap()).into_owned();
    assert!(
        !raw.contains("\x1b[?1000h"),
        "the mouse was never asked for"
    );
}

/// A task repository: a project file, or a `recipes/` directory.
fn repository(marker: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    if marker == "recipes" {
        std::fs::create_dir(dir.path().join("recipes")).unwrap();
    } else {
        std::fs::write(
            dir.path().join("splinter.yaml"),
            "schema: splinter.project/v1\n",
        )
        .unwrap();
    }
    dir
}

#[test]
fn bare_splinter_on_a_terminal_in_a_task_repository_opens_the_workbench() {
    for marker in ["recipes", "project file"] {
        let project = repository(marker);
        let mut s = Session::launch_in(project.path(), &[]);
        // A project without runs opens on what can be done next.
        s.wait_for("Project and what can be done next", Duration::from_secs(30));
        s.press(b"1");
        s.wait_for("no runs under the project", Duration::from_secs(30));
        s.press(b"q");
        assert!(s.exit(Duration::from_secs(20)).success(), "{marker}");
    }
}

#[test]
fn bare_splinter_on_a_terminal_elsewhere_and_splinter_repl_start_the_repl() {
    let elsewhere = tempfile::tempdir().unwrap();
    let mut s = Session::launch_in(elsewhere.path(), &[]);
    s.wait_for("splinter> ", Duration::from_secs(30));
    s.press(b"\x04");
    assert!(s.exit(Duration::from_secs(20)).success());

    let project = repository("recipes");
    let mut s = Session::launch_in(project.path(), &["repl"]);
    s.wait_for("splinter> ", Duration::from_secs(30));
    s.press(b"\x04");
    assert!(s.exit(Duration::from_secs(20)).success());
}

#[test]
fn bare_splinter_without_a_terminal_starts_the_repl_even_in_a_task_repository() {
    let project = repository("project file");
    let output = Command::new(env!("CARGO_BIN_EXE_splinter"))
        .current_dir(project.path())
        .env("HOME", project.path().join(".home"))
        .arg("--state")
        .arg(project.path().join(".state"))
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let shown = String::from_utf8_lossy(&output.stdout);
    assert!(
        !shown.contains("\x1b[?1049h"),
        "no terminal is taken over: {shown}"
    );
}
