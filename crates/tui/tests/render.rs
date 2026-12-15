// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces verified cell by cell,
// for its clients. If your team needs expertise in testing terminal
// software, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: what a frame draws, cell by cell, on a test backend, over the demo
//! project's real runs: the floor message of a terminal too small, the
//! views at small, medium and wide sizes with columns dropped by priority,
//! values nobody measured drawn as unmeasured, the conversation's folded
//! tool calls, the help screen and a context menu; and the hit map naming
//! exactly what was drawn where.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod screen;

use std::sync::OnceLock;

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use splinter_app::demo;
use splinter_app::ids::{Pane, RowId, View};
use splinter_app::input::{Hit, Key, KeyCode};
use splinter_app::model::{RunId, TrialKey};
use splinter_app::read::{ProjectSource, RefinementSource, RunDirectories};
use splinter_app::{Event, Model, Update};
use splinter_tui::{glyphs, render, HitMap};

#[path = "render/candidates.rs"]
mod candidates;
#[path = "render/curation.rs"]
mod curation;
#[path = "render/snapshots.rs"]
mod snapshots;

use screen::Screen;

/// The demo project, read whole into a model once.
fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        // The model is read whole into memory, so the runs can go after.
        let dir = tempfile::tempdir().unwrap();
        let project = demo::build(dir.path()).unwrap();
        demo::refine(&project.root).unwrap();
        let snapshot = demo::snapshot::snapshot(&project).unwrap();
        // A decision about the attempt stage's first trial, and one about
        // the dataset's first record, as the review file holds them.
        let first = RunDirectories::discover(&project.root)
            .trials(&RunId(demo::RUN.into()), "local")
            .unwrap()
            .remove(0);
        let reviews = project.root.join("reviews");
        std::fs::create_dir_all(&reviews).unwrap();
        let line = |target: &str, decision: &str, note: &str| {
            format!(
                "{{\"schema\":\"splinter.review/v1\",\"run\":\"vim\",\"target\":\"{target}\",\
                 \"decision\":\"{decision}\",\"note\":\"{note}\",\"reviewer\":\"reviewer\",\"at\":1}}\n"
            )
        };
        std::fs::write(
            reviews.join("decisions.jsonl"),
            line(
                &format!("trial:local:{}", first.key.label()),
                "rejected",
                "edits the wrong file",
            ) + &line("record:sft:train:0", "approved", "clean record"),
        )
        .unwrap();
        // seed: the evaluation intervals' seed; nothing drawn depends on it.
        let source = RunDirectories::discover(&project.root)
            .with_seed(3)
            .with_services(demo::services(&project.root).unwrap());
        let mut model = Model::default();
        let runs = source.runs().unwrap();
        for run in &runs {
            let stages = source.stages(&run.id).unwrap();
            for stage in stages.iter().filter(|s| s.has_trials) {
                let trials = source.trials(&run.id, &stage.key).unwrap();
                for trial in &trials {
                    let page = source.conversation(&trial.key, 0, 10_000).unwrap();
                    model.apply(Update::ConversationPart {
                        key: trial.key.clone(),
                        from: 0,
                        steps: page.steps,
                        total: page.total,
                    });
                }
                model.apply(Update::Trials(
                    run.id.clone(),
                    stage.key.clone(),
                    Ok(trials),
                ));
            }
            for stage in stages.iter().filter(|s| s.trains()) {
                let curves = source.training(&run.id, &stage.key);
                model.apply(Update::Training(run.id.clone(), stage.key.clone(), curves));
            }
            model.apply(Update::Stages(run.id.clone(), Ok(stages)));
            model.apply(Update::Events(run.id.clone(), source.events(&run.id, 100)));
        }
        for run in &runs {
            model.apply(Update::Observation(
                run.id.clone(),
                source.observation(&run.id),
            ));
        }
        model.apply(Update::Overview(source.overview()));
        model.apply(Update::Jobs(source.jobs()));
        model.apply(Update::Inventory(source.inventory()));
        let vim = RunId(demo::RUN.into());
        let refined = source
            .trials(&vim, "local")
            .unwrap()
            .into_iter()
            .find(|t| t.key.task == "train/001-first" && t.key.slot == 1)
            .unwrap()
            .key;
        model.apply(Update::Refinement(refined.clone(), source.refinement(&refined)));
        model.apply(Update::Datasets(vim.clone(), source.datasets(&vim)));
        let at = splinter_app::model::RecordsAt {
            run: vim,
            dataset: "sft".into(),
            split: splinter_app::model::RecordSplit::Train,
            offset: 0,
        };
        model.apply(Update::Records(at.clone(), source.records(&at)));
        model.apply(Update::Snapshots(source.snapshots()));
        for split in [
            splinter_app::model::RecordSplit::Train,
            splinter_app::model::RecordSplit::Validation,
        ] {
            let at = splinter_app::model::SnapshotRecordsAt {
                snapshot: snapshot.clone(),
                split,
                offset: 0,
            };
            model.apply(Update::SnapshotRecords(
                at.clone(),
                source.snapshot_records(&at),
            ));
        }
        let every = splinter_app::model::TrajectoriesAt::default();
        model.apply(Update::Trajectories(
            every.clone(),
            source.trajectories(&every),
        ));
        model.apply(Update::Curation(Ok(curation::of(&model))));
        model.apply(Update::Runs(Ok(runs)));
        model
    })
}

/// The demo's model on a screen of `width` by `height`.
fn screen(width: u16, height: u16) -> Screen {
    Screen::new(model(), width, height)
}

const ENTER: Key = Key::plain(KeyCode::Enter);

/// The demo run made to the end, its attempt stage's trials on screen.
fn trials_of_the_finished_run(width: u16, height: u16) -> Screen {
    let mut s = screen(width, height);
    s.keys(&[Key::ch('G'), Key::ch('l'), Key::ch('j'), ENTER]);
    assert_eq!(s.state.view(), View::Trials, "{}", s.text());
    assert_eq!(s.state.location.run, Some(RunId(demo::RUN.into())));
    s
}

#[test]
fn a_terminal_too_small_shows_why_and_nothing_to_click() {
    let s = screen(30, 8);
    let text = s.text().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(text.contains("needs at least 40x10"), "{text}");
    assert_eq!(s.hits.iter().count(), 0);
}

#[test]
fn the_runs_view_at_each_size_registers_what_it_drew() {
    for (width, height) in [(50, 14), (100, 30), (180, 45)] {
        let s = screen(width, height);
        let text = s.text();
        // A tab is clicked where its title is drawn.
        let (x, y) = s.find("1 Runs").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Tab(View::Runs)),
            "{width}x{height}"
        );
        // Each run's row is where its name is, at the run list's border.
        let (x, y) = s.find(&format!("\u{2502}{} ", demo::RUN)).unwrap();
        assert_eq!(
            s.hits.at(x + 1, y),
            Some(&Hit::Row {
                pane: Pane::Runs,
                row: RowId::Run(RunId(demo::RUN.into()))
            }),
            "{text}"
        );
        if width >= 100 {
            assert!(text.contains(demo::FAILED_RUN), "{text}");
        }
        if width >= 180 {
            assert!(
                text.contains("recipe") && text.contains(demo::RECIPE_NAME),
                "{text}"
            );
        } else {
            assert!(
                !text.contains("recipe"),
                "the recipe column goes first: {text}"
            );
        }
        assert_eq!(s.hits.splitters().count(), 1);
        assert!(
            text.contains("failed"),
            "the interrupted run says it failed: {text}"
        );
    }
}

#[test]
fn the_stage_tree_shows_state_and_reuse_origin_and_a_fork_names_its_source() {
    let mut s = screen(120, 30);
    // The fork is listed first.
    assert_eq!(s.state.location.run, Some(RunId(demo::FORKED_RUN.into())));
    let text = s.text();
    assert!(text.contains("forked from"), "{text}");
    assert!(
        text.contains("lora-r16") && text.contains("computed"),
        "{text}"
    );
    s.keys(&[Key::ch('j')]);
    let text = s.text();
    assert!(
        text.contains("failed") && text.contains("waiting"),
        "{text}"
    );
}

#[test]
fn the_header_says_where_the_run_shown_was_read_from() {
    let s = screen(180, 30);
    let text = s.text();
    let header = text.lines().next().unwrap();
    // The demo is read as a reader on no controller's host reads it.
    assert!(
        header.contains(&format!("run {} (from files)", demo::FORKED_RUN)),
        "{header}"
    );
}

#[test]
fn the_trials_table_drops_columns_by_priority_as_the_terminal_narrows() {
    let narrow = trials_of_the_finished_run(50, 16);
    let header = narrow
        .lines
        .iter()
        .find(|l| l.contains("status"))
        .unwrap()
        .clone();
    assert!(
        header.contains("task") && header.contains("pass"),
        "{header}"
    );
    assert!(
        !header.contains("started") && !header.contains("model"),
        "{header}"
    );

    let wide = trials_of_the_finished_run(180, 30);
    let header = wide
        .lines
        .iter()
        .find(|l| l.contains("status"))
        .unwrap()
        .clone();
    assert!(
        header.contains("started") && header.contains("model") && header.contains("tokens"),
        "{header}"
    );
    // A header is clicked where it is drawn.
    let (x, y) = wide.find("reward").unwrap();
    assert_eq!(
        wide.hits.at(x, y),
        Some(&Hit::Header {
            pane: Pane::Trials,
            column: "reward"
        })
    );
    // A trial the worker reported no usage for says so; none says 0.
    assert!(wide.text().contains("n/m"), "{}", wide.text());
    let tokens_at = header.find("tokens").unwrap();
    for line in wide.lines.iter().filter(|l| l.contains("train/")) {
        let cell: String = line
            .chars()
            .skip(header[..tokens_at].chars().count())
            .take(7)
            .collect();
        assert_ne!(cell.trim(), "0", "{line}");
    }
}

#[test]
fn a_conversation_draws_steps_as_rows_and_tool_calls_folded_until_opened() {
    let mut s = trials_of_the_finished_run(110, 40);
    s.keys(&[ENTER]);
    assert_eq!(s.state.view(), View::Conversation);
    let key: &TrialKey = s.state.location.trial.as_ref().unwrap();
    assert_eq!(key.task, "train/001-first");
    let text = s.text();
    assert!(text.contains("user - step 1"), "{text}");
    let (x, y) = s.find("tool vim-vim").unwrap();
    assert!(
        matches!(s.hits.at(x, y), Some(Hit::Fold { call: 0, .. })),
        "{:?}",
        s.hits.at(x, y)
    );
    assert!(!text.contains("arguments:"));
    s.keys(&[Key::ch('z'), Key::ch('R')]);
    assert!(
        s.text().contains("arguments:") && s.text().contains("result:"),
        "{}",
        s.text()
    );
    // Back to the table, the trial still selected.
    s.keys(&[Key::ctrl('o')]);
    assert_eq!(s.state.view(), View::Trials);
}

#[test]
fn the_help_screen_lists_the_bindings_and_a_menu_says_why_an_action_is_disabled() {
    let mut s = screen(100, 72);
    s.keys(&[Key::ch('?')]);
    let text = s.text();
    assert!(
        text.contains("Filter rows") && text.contains("C-o"),
        "{text}"
    );
    assert!(s.hits.modal.is_some());
    s.keys(&[Key::ctrl('d'); 6]);
    assert!(s.text().contains("not measured"), "{}", s.text());
    s.keys(&[Key::ch('q'), Key::ch('m'), Key::ch('j'), Key::ch('j')]);
    let text = s.text();
    assert!(
        text.contains("Resume") && text.contains("splinter resume"),
        "{text}"
    );
    let (x, y) = s.find("Resume").unwrap();
    assert_eq!(s.hits.at(x, y), Some(&Hit::MenuItem(2)));
}

#[test]
fn the_training_view_draws_trends_and_a_plot_with_its_gap_checkpoints_and_selected_step() {
    for (width, height) in [(60, 18), (120, 34)] {
        let mut s = screen(width, height);
        // The finished run's stages, its training stage opened.
        s.keys(&[Key::ch('G'), Key::ch('l'), Key::ch('G')]);
        while s.state.pane(Pane::Stages).selected != Some(RowId::Stage("lora-r8".into())) {
            s.keys(&[Key::ch('k')]);
        }
        s.keys(&[ENTER]);
        assert_eq!(s.state.view(), View::Training, "{}", s.text());
        let text = s.text();
        assert!(text.contains("Training lora-r8"), "{text}");
        assert!(text.contains("committed"), "{text}");
        let (x, y) = s.find("loss").unwrap();
        assert_eq!(
            s.hits.at(x, y),
            Some(&Hit::Row {
                pane: Pane::Series,
                row: RowId::Series("loss".into())
            }),
            "{text}"
        );
        // The trend, the plot's marks, the checkpoints on the axis.
        assert!(text.contains('\u{2588}'), "a full trend column: {text}");
        assert!(text.contains(glyphs::MEAN), "{text}");
        assert!(
            text.contains(glyphs::GAP),
            "the null loss is marked: {text}"
        );
        let axis = s
            .lines
            .iter()
            .find(|l| l.contains(glyphs::CHECKPOINT) && !l.contains("checkpoints ("))
            .unwrap();
        assert_eq!(
            axis.matches(glyphs::CHECKPOINT).count(),
            4,
            "the checkpoints on the axis: {text}"
        );
        assert!(text.contains("selected step 30"), "{text}");
        assert!(!text.contains("NaN") && !text.contains("inf"), "{text}");

        // By wall clock: the x labels are times.
        s.keys(&[Key::ch('x')]);
        let text = s.text();
        assert!(
            text.contains("by wall clock") && text.contains("1m00s"),
            "{text}"
        );
    }
}

#[test]
fn the_overview_shows_verdicts_and_findings_and_a_finding_opens_its_evidence() {
    let mut s = screen(120, 34);
    s.keys(&[Key::ch('0')]);
    assert_eq!(s.state.view(), View::Overview);
    let text = s.text();
    assert!(text.contains("Runs and what each needs"), "{text}");
    assert!(
        text.contains("complete") && text.contains("attention"),
        "{text}"
    );
    assert!(
        text.contains("Findings") && text.contains("Enter shows the evidence"),
        "{text}"
    );
    let (x, y) = s.find("promoted").unwrap();
    assert!(
        matches!(
            s.hits.at(x, y),
            Some(Hit::Row {
                pane: Pane::Findings,
                ..
            })
        ),
        "{text}"
    );

    // The evaluations of the finished run, with their intervals and seed.
    s.keys(&[Key::ch('1'), Key::ch('G'), Key::ch('6')]);
    assert_eq!(s.state.view(), View::Evaluations);
    let text = s.text();
    assert!(text.contains("eval-lora-r8"), "{text}");
    assert!(text.contains("bootstrap seed 3"), "{text}");
    assert!(text.contains("candidate pass rate by task"), "{text}");

    // Its candidate and release, the release's lineage below.
    s.keys(&[Key::ch('7'), Key::ch('G')]);
    let text = s.text();
    assert!(text.contains("Candidates and releases"), "{text}");
    assert!(text.contains("trained on sft"), "{text}");

    // No job ran in the demo: the jobs view says none.
    s.keys(&[Key::ch('8')]);
    assert!(s.text().contains("Jobs (0)"), "{}", s.text());

    // The dataset, its waterfall and its records, each table's header drawn
    // above its rows.
    s.keys(&[Key::ch('9')]);
    let text = s.text();
    assert!(
        text.contains("Datasets of runs/vim") && text.contains("objective"),
        "{text}"
    );
    assert!(
        text.contains("Waterfall") && text.contains("raw_trials"),
        "{text}"
    );
    assert!(
        text.contains("Records") && text.contains("supervised"),
        "{text}"
    );
}

#[test]
fn the_new_run_form_draws_its_fields_beside_the_document_and_the_check_below() {
    use splinter_app::control::{Outcome, RecipeEntry};
    use splinter_app::form::{BindingField, FieldKind};

    let field = BindingField {
        kind: FieldKind::Param,
        name: "attempts".into(),
        type_name: "integer".into(),
        default: Some(1.into()),
        required: false,
        description: Some("attempts per task".into()),
        allowed: Vec::new(),
        used_by: vec!["remote.attempts".into()],
    };

    let mut s = screen(120, 40);
    s.state.read_only = false;
    s.keys(&[Key::ch('+')]);
    s.event(Event::Controlled(Outcome::Recipes(Ok(vec![RecipeEntry {
        path: "recipes/teacher.yaml".into(),
        name: Some("vim-teacher".into()),
    }]))));
    s.event(Event::Controlled(Outcome::Described {
        recipe: "recipes/teacher.yaml".into(),
        fields: Ok(vec![field]),
        bindings: "schema: splinter.bindings/v1\nparams: { attempts: 2 }\n".into(),
    }));
    let generation = match &s.state.mode {
        splinter_app::state::Mode::Form(form) => form.generation,
        other => panic!("{other:?}"),
    };
    s.event(Event::Controlled(Outcome::Checked {
        generation,
        problems: vec!["input docs is not bound: give --input docs=PATH".into()],
        plan: Vec::new(),
    }));
    let text = s.text();
    for shown in [
        "recipes/teacher.yaml (vim-teacher)",
        "params.attempts: integer = 2",
        "schema: splinter.bindings/v1",
        "runs/teacher",
        "1 problem(s)",
        "input docs is not bound",
        "Start it as a detached job",
    ] {
        assert!(text.contains(shown), "{shown:?} in\n{text}");
    }
    assert!(s.hits.modal.is_some());
    // Each character of the document is where a press puts the cursor, and
    // past a line's end its end.
    let (x, y) = s.find("schema: splinter").unwrap();
    assert_eq!(s.hits.at(x, y), Some(&Hit::Text { line: 0, column: 0 }));
    assert_eq!(s.hits.at(x + 3, y), Some(&Hit::Text { line: 0, column: 3 }));
    let end = "schema: splinter.bindings/v1".len();
    assert_eq!(
        s.hits.at(x + end as u16 + 4, y),
        Some(&Hit::Text {
            line: 0,
            column: end
        })
    );
}

#[test]
fn a_review_decision_is_drawn_on_its_trial_and_its_record_with_its_note() {
    let s = trials_of_the_finished_run(180, 40);
    let text = s.text();
    assert!(text.contains("review"), "{text}");
    assert!(text.contains("rejected"), "{text}");
    assert!(
        text.contains("rejected: edits the wrong file - reviewer"),
        "{text}"
    );

    let mut s = screen(180, 40);
    s.keys(&[Key::ch('G'), Key::ch('9')]);
    s.state.focus = Pane::Records;
    s.event(Event::Data);
    let text = s.text();
    assert!(text.contains("approved: clean record - reviewer"), "{text}");
}

/// A ratatui colour as CSS, `None` for the terminal's own.
fn css(color: ratatui::style::Color) -> Option<String> {
    use ratatui::style::Color;
    Some(
        match color {
            Color::Reset => return None,
            Color::Black => "#000000",
            Color::Red => "#cd3131",
            Color::Green => "#0dbc79",
            Color::Yellow => "#e5e510",
            Color::Blue => "#2472c8",
            Color::Magenta => "#bc3fbc",
            Color::Cyan => "#11a8cd",
            Color::Gray => "#e5e5e5",
            Color::DarkGray => "#808080",
            Color::LightRed => "#f14c4c",
            Color::LightGreen => "#23d18b",
            Color::LightYellow => "#f5f543",
            Color::LightBlue => "#3b8eea",
            Color::LightMagenta => "#d670d6",
            Color::LightCyan => "#29b8db",
            Color::White => "#ffffff",
            Color::Rgb(r, g, b) => return Some(format!("#{r:02x}{g:02x}{b:02x}")),
            Color::Indexed(i) => return Some(format!("var(--ansi-{i})")),
        }
        .to_owned(),
    )
}

/// The frame `screen` last drew, as an HTML page: one `pre`, a styled
/// `span` per run of cells that look alike.
fn html(screen: &Screen, title: &str) -> String {
    let (width, height) = screen.state.size;
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    let mut hits = HitMap::default();
    terminal
        .draw(|f| render(f, &screen.state, model(), &mut hits))
        .unwrap();
    let buffer = terminal.backend().buffer();
    let escape = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let mut body = String::new();
    for y in 0..height {
        let mut run: Option<(String, String)> = None;
        for x in 0..width {
            let cell = &buffer[(x, y)];
            let mut style = String::new();
            if let Some(fg) = css(cell.fg) {
                style.push_str(&format!("color:{fg};"));
            }
            if let Some(bg) = css(cell.bg) {
                style.push_str(&format!("background:{bg};"));
            }
            if cell.modifier.contains(ratatui::style::Modifier::BOLD) {
                style.push_str("font-weight:bold;");
            }
            match &mut run {
                Some((held, text)) if *held == style => text.push_str(cell.symbol()),
                _ => {
                    if let Some((held, text)) = run.take() {
                        body.push_str(&format!("<span style=\"{held}\">{}</span>", escape(&text)));
                    }
                    run = Some((style, cell.symbol().to_owned()));
                }
            }
        }
        if let Some((held, text)) = run {
            body.push_str(&format!("<span style=\"{held}\">{}</span>", escape(&text)));
        }
        body.push('\n');
    }
    format!(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>{title}</title>\n\
         <style>body{{background:#1e1e1e;color:#e5e5e5;margin:0}}pre{{font:13px/1.2 monospace;margin:8px}}</style>\n\
         </head><body><pre>{body}</pre></body></html>\n"
    )
}

#[test]
#[ignore = "writes HTML pages of the demo's views to target/screenshots; `make docs/screenshots` runs it"]
fn screenshots_of_the_demo_are_written_as_html_pages() {
    let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("../screenshots");
    std::fs::create_dir_all(&out).unwrap();
    let mut written = 0;
    for (width, height) in [(100, 30), (160, 45)] {
        // Each view, the keys that reach it and what it shows.
        let views: [(&str, &[Key], &str); 9] = [
            ("overview", &[Key::ch('0')], "Runs and what each needs"),
            ("runs", &[Key::ch('1')], "Stages of"),
            (
                "trials",
                &[Key::ch('G'), Key::ch('l'), Key::ch('j'), ENTER],
                "Trials of local",
            ),
            (
                "conversation",
                &[Key::ch('G'), Key::ch('l'), Key::ch('j'), ENTER, ENTER],
                "Conversation of",
            ),
            (
                "training",
                &[Key::ch('G'), Key::ch('5')],
                "Training lora-r8",
            ),
            ("evaluations", &[Key::ch('G'), Key::ch('6')], "eval-lora-r8"),
            ("models", &[Key::ch('G'), Key::ch('7')], "lora-r8"),
            ("datasets", &[Key::ch('G'), Key::ch('9')], "sft"),
            ("help", &[Key::ch('?')], "Views"),
        ];
        for (name, keys, shows) in views {
            let mut s = screen(width, height);
            s.keys(keys);
            assert!(s.text().contains(shows), "{name}: {}", s.text());
            let title = format!("splinter tui: {name} at {width}x{height}");
            let page = html(&s, &title);
            std::fs::write(out.join(format!("{name}-{width}x{height}.html")), page).unwrap();
            written += 1;
        }
    }
    assert_eq!(written, 18);
}

/// The demo's refined trajectory in the conversation, its failed action
/// selected; and its projected record.
const REFINED: &[Key] = &[G, L, J, ENTER, J, ENTER, J];
const PROJECTED: &[Key] = &[G, L, J, ENTER, J, ENTER, Key::ch('P')];
const G: Key = Key::ch('G');
const L: Key = Key::ch('l');
const J: Key = Key::ch('j');

/// The views the workbench guide shows, each with the keys that reach it:
/// the runs list, the tasks, every recorded trajectory, a refined one and
/// its projected record, the finished run's release among its models and
/// its dataset's records, a snapshot beside it, and a curation policy's
/// review queue.
const GUIDE_SCREENS: [(&str, &[Key]); 9] = [
    ("runs", &[Key::ch('1')]),
    ("tasks", &[Key::ch('t'), Key::ch('j'), Key::ch('j')]),
    ("trajectories", &[Key::ch('y')]),
    ("refinement", REFINED),
    ("projected", PROJECTED),
    ("models", &[Key::ch('G'), Key::ch('7')]),
    ("datasets", &[Key::ch('G'), Key::ch('9')]),
    ("snapshots", &[Key::ch('G'), Key::ch('9'), Key::ch('j')]),
    ("curation", &[Key::ch('u'), Key::ch('l')]),
];

/// The workbench guide, which shows the demo's views as drawn.
fn guide_path() -> std::path::PathBuf {
    // doc-reference: the guide's screens are held to the views as drawn.
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/guides/workbench.md")
}

/// `line` with every date (`YYYY-MM-DD`) written as `yyyy-mm-dd`: a
/// snapshot is dated by the day the demo was built.
fn undated(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let shape = "dddd-dd-dd";
    let mut out = String::new();
    let mut at = 0;
    while at < chars.len() {
        let date = chars.len() - at >= shape.len()
            && shape.chars().zip(&chars[at..]).all(|(s, c)| match s {
                'd' => c.is_ascii_digit(),
                _ => *c == s,
            });
        if date {
            out.push_str("yyyy-mm-dd");
            at += shape.len();
        } else {
            out.push(chars[at]);
            at += 1;
        }
    }
    out
}

/// A view of the demo at 100x30 as the guide shows it: each line without
/// trailing blanks, the mark of a cut-off cell as `~` (the manual's
/// punctuation is ASCII, and one cell keeps the columns aligned), a
/// derived trajectory's identifier, which names the moment its annotations
/// were written, as `x`s, and a date as `yyyy-mm-dd`.
fn guide_screen(keys: &[Key]) -> String {
    let mut s = screen(100, 30);
    s.keys(keys);
    let derived: Vec<String> = model()
        .refinements
        .values()
        .filter_map(|r| r.value()?.committed.clone())
        .map(|id| {
            id.split_once(':')
                .map_or(id.clone(), |(_, h)| h[..12].to_owned())
        })
        .collect();
    s.lines
        .iter()
        .map(|l| {
            let line = undated(&l.trim_end().replace('\u{2026}', "~"));
            derived
                .iter()
                .fold(line, |l, id| l.replace(id, &"x".repeat(12)))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The block of the guide marked `<!-- screen: NAME -->`, and where it is.
fn guide_block(guide: &str, name: &str) -> (usize, usize) {
    let marker = format!("<!-- screen: {name} -->\n```text\n");
    let start = guide
        .find(&marker)
        .unwrap_or_else(|| panic!("the guide shows no {name} screen"))
        + marker.len();
    let end = start + guide[start..].find("\n```").expect("the block ends");
    (start, end)
}

#[test]
fn the_workbench_guide_shows_the_views_as_they_are_drawn() {
    let guide = std::fs::read_to_string(guide_path()).unwrap();
    for (name, keys) in GUIDE_SCREENS {
        let (start, end) = guide_block(&guide, name);
        assert_eq!(
            &guide[start..end],
            guide_screen(keys),
            "the guide's {name} screen is not the view as drawn; after a deliberate change \
             `cargo test -p splinter-tui --test render guide_screens -- --ignored` rewrites it"
        );
    }
}

#[test]
#[ignore = "rewrites the workbench guide's screens; run only after a deliberate change to a view"]
fn guide_screens_are_rewritten_from_the_views() {
    let path = guide_path();
    let mut guide = std::fs::read_to_string(&path).unwrap();
    for (name, keys) in GUIDE_SCREENS {
        let (start, end) = guide_block(&guide, name);
        guide.replace_range(start..end, &guide_screen(keys));
    }
    std::fs::write(path, guide).unwrap();
}
