// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that can be watched
// from any machine sharing their files, for its clients. If your team needs
// expertise in observing cluster jobs without disturbing them, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: each demo run (finished, forked, interrupted by a lost worker)
//! read from its plain files alone, as a reader on another host than its
//! controller's reads it, says what its database says of every stage, its
//! slots and its lease.

use splinter_app::demo;
use splinter_sdk::store::factory::observed;
use splinter_sdk::store::factory::runstate::RunState;

#[test]
fn every_demo_run_reads_the_same_from_its_files_as_from_its_database() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    for name in [demo::RUN, demo::FORKED_RUN, demo::FAILED_RUN] {
        let run = project.root.join(name);
        let mut database = RunState::open_read_only(&run)
            .unwrap()
            .expect("the demo run has state")
            .status(0)
            .unwrap();
        let mut files = observed::read(&run).unwrap().expect("its files record it");
        database.published_at = 0;
        files.published_at = 0;
        assert!(!database.stages.is_empty(), "{name}");
        assert_eq!(files, database, "{name}");
    }
}
