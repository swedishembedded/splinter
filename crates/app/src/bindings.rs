// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces whose help screen cannot drift
// from what the keys do, for its clients. If your team needs expertise in
// keyboard-driven tools, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Every command and the keys bound to it, in one table.
//!
//! The reducer resolves keys through [`BINDINGS`], the help screen and the
//! status bar's hints are generated from it, and the mouse and the command
//! line produce the same [`Cmd`]s, so what is documented is what runs.

use crate::ids::View;
use crate::input::{Key, KeyCode};

/// A command, however it was invoked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cmd {
    /// Show a view.
    View(View),
    /// Next row.
    Down,
    /// Previous row.
    Up,
    /// Previous pane of the view.
    FocusPrev,
    /// Next pane of the view.
    FocusNext,
    /// First row.
    Top,
    /// Last row.
    Bottom,
    /// Half a page down.
    HalfPageDown,
    /// Half a page up.
    HalfPageUp,
    /// A page down.
    PageDown,
    /// A page up.
    PageUp,
    /// Inspect the selection: a run's stages, a stage's trials, a trial's
    /// conversation, a step's tool calls.
    Open,
    /// Fold or unfold the selection (a stage's slots, a step's tool calls).
    ToggleFold,
    /// Unfold everything in the pane.
    UnfoldAll,
    /// Fold everything in the pane.
    FoldAll,
    /// Conversation: chat, raw JSON, YAML.
    CycleRaw,
    /// Training: curves by step or by wall clock.
    CycleAxis,
    /// Records: the next page.
    NextPage,
    /// Records: the previous page.
    PrevPage,
    /// Records: training or validation.
    CycleSplit,
    /// Back to the previous location.
    Back,
    /// Forward again.
    Forward,
    /// The actions the selection supports.
    Menu,
    /// The form a new run is started from.
    NewRun,
    /// The project's configuration, as a form beside its YAML.
    ProjectConfig,
    /// A new task of the project, as a form beside its YAML.
    NewTask,
    /// Validate the marked tasks, else the selected one.
    Validate,
    /// Run the marked tasks, else the selected one, from a form.
    RunTasks,
    /// Import tasks as proposals, from a form.
    ImportTasks,
    /// Attempts: hand the terminal to the selected running attempt's
    /// session in sven's own interface until the person detaches.
    Attach,
    /// Attempts: type a correction for the selected running attempt
    /// (the command line, opened on `steer `).
    Steer,
    /// Curation: accept the selected proposal as it stands.
    Accept,
    /// Curation: accept every proposal of the policy no person must review.
    AcceptRoutine,
    /// Curation: run a batch of proposals or grades from a form.
    CurationBatch,
    /// Runs: mark or unmark the selected run for a comparison.
    Mark,
    /// Compare the marked runs.
    Compare,
    /// Conversation: refine the trajectory shown.
    Refine(RefineCmd),
    /// Search the pane.
    Search,
    /// Next match of the search.
    NextMatch,
    /// Previous match.
    PrevMatch,
    /// Filter the pane's rows.
    Filter,
    /// Remove the pane's filter.
    ClearFilter,
    /// Sort by the next column.
    SortNext,
    /// Reverse the sort.
    SortReverse,
    /// The command line.
    CommandLine,
    /// The help screen.
    Help,
    /// Close what is open, clear what is pending.
    Cancel,
    /// Close the overlay, or quit from the views.
    Quit,
    /// Quit at once.
    ForceQuit,
    /// Hand the terminal back to the shell until resumed.
    Suspend,
}

/// What the conversation viewer does to refine the trajectory it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefineCmd {
    /// Mark the selected message and move down, a range.
    ExtendDown,
    /// Mark the selected message and move up, a range.
    ExtendUp,
    /// Supervise the marked messages, else the selected one.
    Supervise,
    /// Keep them as context, out of the loss.
    ContextOnly,
    /// Omit them from the record.
    Omit,
    /// Restore the projection's own decision for them.
    Restore,
    /// Write a note about them.
    Note,
    /// Undo the last disposition made in this session.
    Undo,
    /// The recorded trajectory or the projected record.
    ToggleProjection,
    /// Replace the selected agent message in a derived trajectory.
    ReplaceMessage,
    /// Add a message after the selected one in a derived trajectory.
    AddMessage,
    /// Commit the dispositions as a derived trajectory.
    Commit,
    /// Replay the committed derived trajectory.
    Replay,
    /// Compare the current revision with the one before.
    CompareRevisions,
    /// Branch at the selected message: a counterfactual run from there.
    Branch,
    /// Have a teacher write a correction of the selected failed step.
    GenerateCorrection,
}

/// Keys bound to a command.
#[derive(Clone, Copy, Debug)]
pub struct Binding {
    /// The key sequence.
    pub keys: &'static [Key],
    /// The command.
    pub cmd: Cmd,
    /// What the help screen says.
    pub help: &'static str,
    /// The help screen's section.
    pub group: &'static str,
    /// The status bar's short label, for the few bindings it shows.
    pub hint: Option<&'static str>,
}

const fn b(keys: &'static [Key], cmd: Cmd, group: &'static str, help: &'static str) -> Binding {
    Binding {
        keys,
        cmd,
        help,
        group,
        hint: None,
    }
}

const fn h(
    keys: &'static [Key],
    cmd: Cmd,
    group: &'static str,
    help: &'static str,
    hint: &'static str,
) -> Binding {
    Binding {
        keys,
        cmd,
        help,
        group,
        hint: Some(hint),
    }
}

const fn p(code: KeyCode) -> Key {
    Key::plain(code)
}

/// Every binding, in help-screen order.
pub const BINDINGS: &[Binding] = &[
    b(
        &[Key::ch('0')],
        Cmd::View(View::Overview),
        "Views",
        "Overview: what each run needs, and the findings",
    ),
    b(
        &[Key::ch('a')],
        Cmd::View(View::Capabilities),
        "Views",
        "Capabilities of the project: where each stands, and the evidence",
    ),
    b(
        &[Key::ch('A')],
        Cmd::View(View::Attempts),
        "Views",
        "Attempts running now across runs: follow one live, attach, correct",
    ),
    b(
        &[Key::ch('y')],
        Cmd::View(View::Trajectories),
        "Views",
        "Every recorded trajectory across runs, filtered and paged: open one in the conversation",
    ),
    b(
        &[Key::ch('t')],
        Cmd::View(View::Tasks),
        "Views",
        "Tasks of the project, and each one's attempts across runs",
    ),
    b(
        &[Key::ch('1')],
        Cmd::View(View::Runs),
        "Views",
        "Runs and their stages",
    ),
    b(
        &[Key::ch('2')],
        Cmd::View(View::Trials),
        "Views",
        "Trials of the stage",
    ),
    b(
        &[Key::ch('3')],
        Cmd::View(View::Conversation),
        "Views",
        "Conversation of the trial",
    ),
    b(
        &[Key::ch('4')],
        Cmd::View(View::Events),
        "Views",
        "Events of the run",
    ),
    b(
        &[Key::ch('5')],
        Cmd::View(View::Training),
        "Views",
        "Training curves of the stage",
    ),
    b(
        &[Key::ch('6')],
        Cmd::View(View::Evaluations),
        "Views",
        "Evaluations of the run",
    ),
    b(
        &[Key::ch('7')],
        Cmd::View(View::Models),
        "Views",
        "Candidates and releases of the run, with their lineage",
    ),
    b(
        &[Key::ch('8')],
        Cmd::View(View::Jobs),
        "Views",
        "Jobs of the state root",
    ),
    b(
        &[Key::ch('9')],
        Cmd::View(View::Datasets),
        "Views",
        "Datasets of the run: the filtering waterfall and the records",
    ),
    b(
        &[Key::ch('u')],
        Cmd::View(View::Curation),
        "Views",
        "Curation: the policies, each one's review queue, a proposal beside its trajectory",
    ),
    b(&[Key::ch('j')], Cmd::Down, "Move", "Down"),
    b(&[p(KeyCode::Down)], Cmd::Down, "Move", "Down"),
    b(&[Key::ch('k')], Cmd::Up, "Move", "Up"),
    b(&[p(KeyCode::Up)], Cmd::Up, "Move", "Up"),
    b(&[Key::ch('h')], Cmd::FocusPrev, "Move", "Previous pane"),
    b(&[p(KeyCode::Left)], Cmd::FocusPrev, "Move", "Previous pane"),
    b(&[Key::ch('l')], Cmd::FocusNext, "Move", "Next pane"),
    b(&[p(KeyCode::Right)], Cmd::FocusNext, "Move", "Next pane"),
    b(&[Key::ch('g'), Key::ch('g')], Cmd::Top, "Move", "First row"),
    b(&[p(KeyCode::Home)], Cmd::Top, "Move", "First row"),
    b(&[Key::ch('G')], Cmd::Bottom, "Move", "Last row"),
    b(&[p(KeyCode::End)], Cmd::Bottom, "Move", "Last row"),
    b(
        &[Key::ctrl('d')],
        Cmd::HalfPageDown,
        "Move",
        "Half a page down",
    ),
    b(&[Key::ctrl('u')], Cmd::HalfPageUp, "Move", "Half a page up"),
    b(&[Key::ctrl('f')], Cmd::PageDown, "Move", "Page down"),
    b(&[p(KeyCode::PageDown)], Cmd::PageDown, "Move", "Page down"),
    b(&[Key::ctrl('b')], Cmd::PageUp, "Move", "Page up"),
    b(&[p(KeyCode::PageUp)], Cmd::PageUp, "Move", "Page up"),
    h(
        &[p(KeyCode::Enter)],
        Cmd::Open,
        "Inspect",
        "Open the selection",
        "open",
    ),
    b(
        &[Key::ch(' ')],
        Cmd::ToggleFold,
        "Inspect",
        "Fold or unfold the selection",
    ),
    b(
        &[Key::ch('z'), Key::ch('a')],
        Cmd::ToggleFold,
        "Inspect",
        "Fold or unfold the selection",
    ),
    b(
        &[Key::ch('z'), Key::ch('R')],
        Cmd::UnfoldAll,
        "Inspect",
        "Unfold everything",
    ),
    b(
        &[Key::ch('z'), Key::ch('M')],
        Cmd::FoldAll,
        "Inspect",
        "Fold everything",
    ),
    b(
        &[Key::ch('r')],
        Cmd::CycleRaw,
        "Inspect",
        "Conversation as chat, raw JSON or YAML",
    ),
    b(
        &[Key::ch('x')],
        Cmd::CycleAxis,
        "Inspect",
        "Training curves by step or by wall clock",
    ),
    b(
        &[Key::ch(']')],
        Cmd::NextPage,
        "Inspect",
        "Records or trajectories: the next page",
    ),
    b(
        &[Key::ch('[')],
        Cmd::PrevPage,
        "Inspect",
        "Records or trajectories: the previous page",
    ),
    b(
        &[Key::ch('v')],
        Cmd::CycleSplit,
        "Inspect",
        "Records: training or validation",
    ),
    h(
        &[Key::ctrl('o')],
        Cmd::Back,
        "Inspect",
        "Back to the previous location",
        "back",
    ),
    b(
        &[p(KeyCode::Tab)],
        Cmd::Forward,
        "Inspect",
        "Forward again (C-i)",
    ),
    h(
        &[Key::ch('m')],
        Cmd::Menu,
        "Inspect",
        "Actions of the selection (or right click)",
        "menu",
    ),
    b(
        &[Key::ch('c')],
        Cmd::Mark,
        "Act",
        "Mark or unmark the run (to compare), the trial (to correct or curate), the task or the message",
    ),
    b(
        &[Key::ch('C')],
        Cmd::Compare,
        "Act",
        "Compare the marked runs evaluation by evaluation",
    ),
    h(
        &[Key::ch('+')],
        Cmd::NewRun,
        "Act",
        "Start a new run: recipe, bindings, check, plan (:new)",
        "new run",
    ),
    b(
        &[Key::ch('T')],
        Cmd::NewTask,
        "Act",
        "Write a new task: its splinter.task/v1 document as a form beside its YAML (:task)",
    ),
    b(
        &[Key::ch('V')],
        Cmd::Validate,
        "Act",
        "Validate the marked tasks, else the selected one (splinter tasks validate)",
    ),
    b(
        &[Key::ch('R')],
        Cmd::RunTasks,
        "Act",
        "Run the marked tasks, else the selected one: agent, model, attempts, plan (splinter tasks run)",
    ),
    b(
        &[Key::ch('I')],
        Cmd::ImportTasks,
        "Act",
        "Import tasks as proposals to admit or reject: directories or a run's stage (:import)",
    ),
    b(
        &[Key::ch('e')],
        Cmd::Attach,
        "Act",
        "Attach to the selected running attempt in sven's own interface; detaching comes back (splinter attempts attach)",
    ),
    b(
        &[Key::ch('s')],
        Cmd::Steer,
        "Act",
        "Correct the selected running attempt: one line that steers its turn (:steer TEXT, splinter attempts correct)",
    ),
    b(
        &[Key::ch('K')],
        Cmd::Accept,
        "Act",
        "Curation: accept the selected proposal as it stands (splinter curation accept)",
    ),
    b(
        &[Key::ch('Y')],
        Cmd::AcceptRoutine,
        "Act",
        "Curation: accept every proposal no person must review (:accept-routine)",
    ),
    b(
        &[Key::ch('B')],
        Cmd::CurationBatch,
        "Act",
        "Curation: a batch of proposals or grades over the marked trials, else the stage, detached (:batch)",
    ),
    b(
        &[Key::ch('p')],
        Cmd::ProjectConfig,
        "Act",
        "The project's configuration (splinter.yaml) as a form beside its YAML (:config)",
    ),
    h(
        &[Key::ch('/')],
        Cmd::Search,
        "Search",
        "Search the pane",
        "search",
    ),
    b(&[Key::ch('n')], Cmd::NextMatch, "Search", "Next match"),
    b(&[Key::ch('N')], Cmd::PrevMatch, "Search", "Previous match"),
    h(
        &[Key::ch('f')],
        Cmd::Filter,
        "Search",
        "Filter rows (status:graded reward>=0.5 duration<2m)",
        "filter",
    ),
    b(
        &[Key::ch('F')],
        Cmd::ClearFilter,
        "Search",
        "Remove the filter",
    ),
    b(
        &[Key::ch('o')],
        Cmd::SortNext,
        "Sort",
        "Sort by the next column (or click its header)",
    ),
    b(
        &[Key::ch('O')],
        Cmd::SortReverse,
        "Sort",
        "Reverse the sort",
    ),
    b(
        &[Key::ch(':')],
        Cmd::CommandLine,
        "General",
        "Command line (:help :sort :filter :view :q)",
    ),
    h(&[Key::ch('?')], Cmd::Help, "General", "This help", "help"),
    b(&[p(KeyCode::F(1))], Cmd::Help, "General", "This help"),
    b(
        &[p(KeyCode::Esc)],
        Cmd::Cancel,
        "General",
        "Close, cancel, or back as Ctrl+o",
    ),
    h(
        &[Key::ch('q')],
        Cmd::Quit,
        "General",
        "Close the overlay, quit from the views",
        "quit",
    ),
    b(&[Key::ctrl('c')], Cmd::ForceQuit, "General", "Quit"),
    b(
        &[Key::ctrl('z')],
        Cmd::Suspend,
        "General",
        "Suspend to the shell",
    ),
    b(
        &[Key::ch('J')],
        Cmd::Refine(RefineCmd::ExtendDown),
        "Refine",
        "Mark the message and the next one: a range of messages",
    ),
    b(
        &[Key::shift(KeyCode::Down)],
        Cmd::Refine(RefineCmd::ExtendDown),
        "Refine",
        "Mark the message and the next one: a range of messages",
    ),
    b(
        &[Key::shift(KeyCode::Up)],
        Cmd::Refine(RefineCmd::ExtendUp),
        "Refine",
        "Mark the message and the one before: a range of messages",
    ),
    b(
        &[Key::ch('S')],
        Cmd::Refine(RefineCmd::Supervise),
        "Refine",
        "Supervise the marked messages (else the selected one), with a reason",
    ),
    b(
        &[Key::ch('X')],
        Cmd::Refine(RefineCmd::ContextOnly),
        "Refine",
        "Keep them as context only, out of the loss, with a reason",
    ),
    b(
        &[Key::ch('D')],
        Cmd::Refine(RefineCmd::Omit),
        "Refine",
        "Omit them from the record, with a reason",
    ),
    b(
        &[Key::ch('U')],
        Cmd::Refine(RefineCmd::Restore),
        "Refine",
        "Restore the projection's own decision for them, with a reason",
    ),
    b(
        &[Key::ch('i')],
        Cmd::Refine(RefineCmd::Note),
        "Refine",
        "Write a note about them",
    ),
    b(
        &[Key::ch('Z')],
        Cmd::Refine(RefineCmd::Undo),
        "Refine",
        "Undo the last disposition made here before it is committed (appends the reverse)",
    ),
    b(
        &[Key::ch('P')],
        Cmd::Refine(RefineCmd::ToggleProjection),
        "Refine",
        "The recorded trajectory, or the projected record with its tokens, loss mask and validation",
    ),
    b(
        &[Key::ch('E')],
        Cmd::Refine(RefineCmd::ReplaceMessage),
        "Refine",
        "Replace the agent message in a derived trajectory, in the editor",
    ),
    b(
        &[Key::ch('b')],
        Cmd::Refine(RefineCmd::AddMessage),
        "Refine",
        "Add a message after this one in a derived trajectory, in the editor",
    ),
    b(
        &[Key::ch('W')],
        Cmd::Refine(RefineCmd::Commit),
        "Refine",
        "Commit the dispositions as a derived trajectory, named by its content",
    ),
    b(
        &[Key::ch('@')],
        Cmd::Refine(RefineCmd::Replay),
        "Refine",
        "Replay the committed derived trajectory as a detached job, verified by the task",
    ),
    b(
        &[Key::ch('=')],
        Cmd::Refine(RefineCmd::CompareRevisions),
        "Refine",
        "Compare this revision with the one before, message by message",
    ),
    b(
        &[Key::ch('>')],
        Cmd::Refine(RefineCmd::Branch),
        "Refine",
        "Branch at the message: a counterfactual that keeps the history up to it, run as a detached job",
    ),
    b(
        &[Key::ch('!')],
        Cmd::Refine(RefineCmd::GenerateCorrection),
        "Refine",
        "Have the teacher role correct this failed step; continued and verified as a detached job",
    ),
];

/// What one more key means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    /// A command.
    Cmd(Cmd),
    /// The start of a longer binding: wait for the next key.
    Pending,
    /// Nothing.
    Unbound,
}

/// What `key`, after the keys in `pending`, means.
#[must_use]
pub fn resolve(pending: &[Key], key: Key) -> Resolution {
    let typed: Vec<Key> = pending.iter().copied().chain([key]).collect();
    let mut longer = false;
    for binding in BINDINGS {
        if binding.keys == typed.as_slice() {
            return Resolution::Cmd(binding.cmd);
        }
        if binding.keys.len() > typed.len() && binding.keys.starts_with(&typed) {
            longer = true;
        }
    }
    if longer {
        Resolution::Pending
    } else {
        Resolution::Unbound
    }
}

/// The keys bound to `cmd`, as the help screen writes them.
#[must_use]
pub fn keys_of(cmd: Cmd) -> Vec<String> {
    BINDINGS
        .iter()
        .filter(|b| b.cmd == cmd)
        .map(|b| b.keys.iter().map(Key::label).collect::<String>())
        .collect()
}

/// The help screen's sections, in order, each with its lines (keys, what
/// they do); a command bound to several keys is one line.
#[must_use]
pub fn help_sections() -> Vec<(&'static str, Vec<(String, &'static str)>)> {
    let mut sections: Vec<(&'static str, Vec<(String, &'static str)>)> = Vec::new();
    let mut seen: Vec<(Cmd, &'static str)> = Vec::new();
    for binding in BINDINGS {
        if seen.contains(&(binding.cmd, binding.help)) {
            continue;
        }
        seen.push((binding.cmd, binding.help));
        let keys = BINDINGS
            .iter()
            .filter(|o| o.cmd == binding.cmd && o.help == binding.help)
            .map(|o| o.keys.iter().map(Key::label).collect::<String>())
            .collect::<Vec<_>>()
            .join(" ");
        match sections.iter_mut().find(|(g, _)| *g == binding.group) {
            Some((_, lines)) => lines.push((keys, binding.help)),
            None => sections.push((binding.group, vec![(keys, binding.help)])),
        }
    }
    sections
}

/// The status bar's hints: (keys, label), in table order.
#[must_use]
pub fn hints() -> Vec<(String, &'static str)> {
    BINDINGS
        .iter()
        .filter_map(|b| {
            b.hint
                .map(|hint| (b.keys.iter().map(Key::label).collect::<String>(), hint))
        })
        .collect()
}
