// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in building corpora whose every fact is known, so
// that what a model learned from them can be graded by code, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The corpus generator: N short documents about invented things, and the
//! facts they state, drawn deterministically from a seed.
//!
//! Every fact is one sentence with a short exact answer (a year, a count or
//! measure with its unit, a time, a price, the name of an invented person or
//! town), so the workflow's code verifiers decide recall tasks about it and
//! need no judge. Every document also states how many visitors it welcomed in
//! spring and in summer, two quantities of one unit whose total it never
//! states, so a question that asks for the total is an arithmetic task whose
//! reference a code verifier can grade. The people and towns come from pools much
//! smaller than the corpus, so documents share them and a few questions span
//! documents. Everything is invented from syllables; nothing names a real
//! person, place or brand.
//!
//! The same seed and document count write the same bytes: the only source of
//! choice is the seeded generator and nothing here iterates an unordered
//! collection.

use std::path::Path;

use anyhow::{bail, ensure, Context as _, Result};
use splinter_sdk::vocabulary::rng::SplitMix64;

use crate::scripted::Fact;

/// How many documents `corpus` writes when not told.
pub const DEFAULT_DOCUMENTS: usize = 120;

/// The seed `corpus` draws with when not told, so that the corpus the README
/// shows is the one every checkout writes.
pub const DEFAULT_SEED: u64 = 7;

/// Where under the output directory the documents go, and the answer key
/// beside it, as in the sample's own directory: the documents directory is
/// what a run is given as its input, so the key must not be inside it or the
/// run would train on every answer.
pub const CORPUS_DIR: &str = "corpus";
pub const FACTS_FILE: &str = "facts.json";

/// The most documents a seed can name apart: the invented names run out.
const MAX_DOCUMENTS: usize = 400;

/// A document is at least this many words, filled out with sentences that
/// state nothing a question could rest on.
const MIN_WORDS: usize = 100;

/// A document states between this many facts and `MAX_FACTS`.
const MIN_FACTS: usize = 4;
const MAX_FACTS: usize = 8;

/// One invented document and the facts it states.
pub struct Document {
    /// The file it is written to.
    pub file: String,
    /// Its Markdown.
    pub text: String,
    /// What it states, in the order it states them.
    pub facts: Vec<Fact>,
}

/// The parts of a document, in the order they appear.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    History,
    Location,
    Measurements,
    Visiting,
    People,
}

impl Section {
    fn heading(self) -> &'static str {
        match self {
            Self::History => "History",
            Self::Location => "Location",
            Self::Measurements => "Measurements",
            Self::Visiting => "Visiting",
            Self::People => "People",
        }
    }

    /// Sentences that state no checkable fact, to bring a document up to
    /// length.
    fn fillers(self) -> &'static [&'static str] {
        match self {
            Self::History => &[
                "Local records describe its early years in some detail.",
                "Older residents still tell stories about how it came to be.",
                "A faded plaque near the entrance recalls the first season.",
                "Its story has been retold in several local histories.",
                "Many families in the district trace a link to its first years.",
                "The town chronicle gives it a page of its own.",
            ],
            Self::Location => &[
                "The approach is signposted from the main road.",
                "Neighbours say the surroundings change with every season.",
                "A short path leads to it from the nearest square.",
                "On clear days it can be seen from the hills nearby.",
                "The ground around it is open and well kept.",
                "Visitors usually find it without any trouble.",
            ],
            Section::Measurements => &[
                "These figures were checked again by the surveyors.",
                "They are quoted in the guide for the district.",
                "The numbers have not changed in living memory.",
                "School groups often measure them for themselves.",
                "The surveyors wrote them down with great care.",
                "Nobody has disputed them since they were first recorded.",
            ],
            Section::Visiting => &[
                "Staff are glad to answer questions at the door.",
                "Most visitors stay for the better part of an afternoon.",
                "The paths are easy to walk in any weather.",
                "A small leaflet is handed out to everyone who comes.",
                "Mornings are quieter than the afternoons.",
                "Benches are placed where the view is best.",
            ],
            Section::People => &[
                "The people who work there are well known in the district.",
                "Several of them have served for many seasons.",
                "Newcomers are welcomed and shown around.",
                "Their work is praised in the local paper.",
                "Everyone on the team knows the place by heart.",
                "Local volunteers lend a hand during busy weeks.",
            ],
        }
    }
}

/// What the answer of a template is drawn from.
#[derive(Clone, Copy)]
enum Value {
    Year {
        from: u64,
        to: u64,
    },
    Time {
        from_hour: u64,
        to_hour: u64,
    },
    Price {
        from: u64,
        to: u64,
    },
    Number {
        from: u64,
        to: u64,
        unit: &'static str,
    },
    Person,
    Town,
}

/// One kind of fact: the sentence that states it, the question it answers,
/// and where the answer comes from. `{name}` is the document's subject and
/// `{value}` the answer.
#[derive(Clone, Copy)]
struct Template {
    section: Section,
    statement: &'static str,
    question: &'static str,
    value: Value,
}

const fn number(
    section: Section,
    statement: &'static str,
    question: &'static str,
    from: u64,
    to: u64,
    unit: &'static str,
) -> Template {
    Template {
        section,
        statement,
        question,
        value: Value::Number { from, to, unit },
    }
}

/// Every document states when it was built, where it stands and how many
/// visitors came in each of two seasons; the others are drawn.
const BUILT: Template = Template {
    section: Section::History,
    statement: "{name} was built in {value}.",
    question: "In which year was {name} built?",
    value: Value::Year {
        from: 1700,
        to: 1950,
    },
};
const TOWN: Template = Template {
    section: Section::Location,
    statement: "{name} stands in the town of {value}.",
    question: "In which town does {name} stand?",
    value: Value::Town,
};

/// The two quantities of one unit every document states, which add up to a
/// number it does not.
const SEASONS: [Template; 2] = [
    number(
        Section::Visiting,
        "In spring {name} welcomed {value}.",
        "How many visitors did {name} welcome in spring?",
        1000,
        40000,
        "visitors",
    ),
    number(
        Section::Visiting,
        "In summer {name} welcomed {value}.",
        "How many visitors did {name} welcome in summer?",
        1000,
        40000,
        "visitors",
    ),
];

/// The facts any kind of site can state besides the ones every document
/// states.
const COMMON: [Template; 7] = [
    Template {
        section: Section::History,
        statement: "{name} was restored in {value}.",
        question: "In which year was {name} restored?",
        value: Value::Year {
            from: 1960,
            to: 2020,
        },
    },
    Template {
        section: Section::History,
        statement: "{name} was designed by {value}.",
        question: "Who designed {name}?",
        value: Value::Person,
    },
    Template {
        section: Section::Visiting,
        statement: "{name} opens at {value} every morning.",
        question: "At what time does {name} open each morning?",
        value: Value::Time {
            from_hour: 7,
            to_hour: 10,
        },
    },
    Template {
        section: Section::Visiting,
        statement: "{name} closes at {value} in the evening.",
        question: "At what time does {name} close in the evening?",
        value: Value::Time {
            from_hour: 16,
            to_hour: 21,
        },
    },
    Template {
        section: Section::Visiting,
        statement: "A visit to {name} costs {value}.",
        question: "What does a visit to {name} cost?",
        value: Value::Price { from: 2, to: 40 },
    },
    Template {
        section: Section::People,
        statement: "{name} is looked after by {value}.",
        question: "Who looks after {name}?",
        value: Value::Person,
    },
    number(
        Section::People,
        "{name} employs {value}.",
        "How many people does {name} employ?",
        3,
        60,
        "people",
    ),
];

/// A kind of invented site: what it is called and the two measurements only
/// it can state.
struct Kind {
    title: &'static str,
    measures: [Template; 2],
}

const KINDS: [Kind; 12] = [
    Kind {
        title: "Lighthouse",
        measures: [
            number(
                Section::Measurements,
                "The tower of {name} stands {value} tall.",
                "How tall does the tower of {name} stand?",
                15,
                80,
                "metres",
            ),
            number(
                Section::Measurements,
                "The lamp of {name} flashes once every {value}.",
                "How often does the lamp of {name} flash?",
                5,
                30,
                "seconds",
            ),
        ],
    },
    Kind {
        title: "Ferry",
        measures: [
            number(
                Section::Measurements,
                "{name} sails every {value}.",
                "How often does {name} sail?",
                20,
                90,
                "minutes",
            ),
            number(
                Section::Measurements,
                "{name} carries {value} on each crossing.",
                "How many cars does {name} carry on each crossing?",
                10,
                60,
                "cars",
            ),
        ],
    },
    Kind {
        title: "Bridge",
        measures: [
            number(
                Section::Measurements,
                "{name} is {value} long.",
                "How long is {name}?",
                80,
                900,
                "metres",
            ),
            number(
                Section::Measurements,
                "The deck of {name} lies {value} above the water.",
                "How far above the water does the deck of {name} lie?",
                5,
                60,
                "metres",
            ),
        ],
    },
    Kind {
        title: "Library",
        measures: [
            number(
                Section::Measurements,
                "{name} holds {value}.",
                "How many books does {name} hold?",
                5000,
                90000,
                "books",
            ),
            number(
                Section::Measurements,
                "{name} has {value}.",
                "How many reading rooms does {name} have?",
                2,
                9,
                "reading rooms",
            ),
        ],
    },
    Kind {
        title: "Observatory",
        measures: [
            number(
                Section::Measurements,
                "The dome of {name} is {value} wide.",
                "How wide is the dome of {name}?",
                4,
                20,
                "metres",
            ),
            number(
                Section::Measurements,
                "The main telescope of {name} has a mirror {value} across.",
                "How wide is the mirror of the main telescope of {name}?",
                40,
                200,
                "centimetres",
            ),
        ],
    },
    Kind {
        title: "Market Hall",
        measures: [
            number(
                Section::Measurements,
                "{name} has {value}.",
                "How many stalls does {name} have?",
                20,
                150,
                "stalls",
            ),
            number(
                Section::Measurements,
                "{name} is open {value} each week.",
                "On how many days each week is {name} open?",
                3,
                7,
                "days",
            ),
        ],
    },
    Kind {
        title: "Swimming Pool",
        measures: [
            number(
                Section::Measurements,
                "The main pool of {name} is {value} long.",
                "How long is the main pool of {name}?",
                20,
                50,
                "metres",
            ),
            number(
                Section::Measurements,
                "The water of {name} is kept at {value}.",
                "At what temperature is the water of {name} kept?",
                24,
                32,
                "degrees",
            ),
        ],
    },
    Kind {
        title: "Orchard",
        measures: [
            number(
                Section::Measurements,
                "{name} grows {value}.",
                "How many apple trees does {name} grow?",
                50,
                900,
                "apple trees",
            ),
            number(
                Section::Measurements,
                "{name} covers {value}.",
                "How much ground does {name} cover?",
                2,
                40,
                "hectares",
            ),
        ],
    },
    Kind {
        title: "Clock Tower",
        measures: [
            number(
                Section::Measurements,
                "{name} rises {value} above the square.",
                "How high does {name} rise above the square?",
                12,
                70,
                "metres",
            ),
            number(
                Section::Measurements,
                "The bell of {name} rings every {value}.",
                "How often does the bell of {name} ring?",
                15,
                60,
                "minutes",
            ),
        ],
    },
    Kind {
        title: "Railway",
        measures: [
            number(
                Section::Measurements,
                "{name} runs for {value}.",
                "How far does {name} run?",
                8,
                120,
                "kilometres",
            ),
            number(
                Section::Measurements,
                "{name} has {value}.",
                "How many stations does {name} have?",
                3,
                15,
                "stations",
            ),
        ],
    },
    Kind {
        title: "Museum",
        measures: [
            number(
                Section::Measurements,
                "{name} displays {value}.",
                "How many objects does {name} display?",
                100,
                5000,
                "objects",
            ),
            number(
                Section::Measurements,
                "{name} has {value}.",
                "How many galleries does {name} have?",
                3,
                12,
                "galleries",
            ),
        ],
    },
    Kind {
        title: "Windmill",
        measures: [
            number(
                Section::Measurements,
                "The sails of {name} span {value}.",
                "How wide do the sails of {name} span?",
                10,
                30,
                "metres",
            ),
            number(
                Section::Measurements,
                "{name} grinds {value} of grain each day.",
                "How much grain does {name} grind each day?",
                200,
                2000,
                "kilograms",
            ),
        ],
    },
];

const PLACE_HEADS: [&str; 28] = [
    "Bral", "Tesk", "Vorn", "Kelm", "Luth", "Marl", "Oss", "Dren", "Falk", "Gim", "Hesk", "Irn",
    "Jorl", "Kav", "Neld", "Orm", "Pell", "Quor", "Rask", "Sull", "Tarn", "Ulm", "Vask", "Wend",
    "Yarl", "Zeth", "Brim", "Cald",
];
const PLACE_TAILS: [&str; 20] = [
    "moor", "ton", "wick", "hald", "vik", "dale", "mere", "stad", "holm", "garth", "ness", "fell",
    "rune", "bury", "thorpe", "ley", "mark", "sund", "by", "wold",
];
const FIRST_NAMES: [&str; 24] = [
    "Orsa", "Teli", "Vask", "Mirel", "Dunn", "Halvi", "Ketra", "Lorn", "Pavi", "Rune", "Sabe",
    "Tomil", "Ulda", "Wrenn", "Yoli", "Zane", "Brisa", "Corvin", "Edda", "Fenwick", "Gilda",
    "Hobar", "Isken", "Jovan",
];
const LAST_NAMES: [&str; 24] = [
    "Venn", "Harlow", "Drask", "Orlund", "Pell", "Quist", "Rimmer", "Stavo", "Tolland", "Ulvane",
    "Wick", "Yarrow", "Zorn", "Abelt", "Brandt", "Corwen", "Dellis", "Everard", "Falmer", "Garrow",
    "Holt", "Ivers", "Jessop", "Kestrel",
];

/// The invented things documents draw from.
struct World {
    towns: Vec<String>,
    people: Vec<String>,
}

/// `n` distinct strings from the `heads` and `tails` that join into one word,
/// in a seeded order; `separator` goes between them.
fn invent(rng: &mut SplitMix64, heads: &[&str], tails: &[&str], separator: &str) -> Vec<String> {
    let mut all: Vec<String> = heads
        .iter()
        .flat_map(|head| {
            tails
                .iter()
                .map(move |tail| format!("{head}{separator}{tail}"))
        })
        .collect();
    rng.shuffle(&mut all);
    all
}

fn pick_value(rng: &mut SplitMix64, value: Value, world: &World, taken: &[String]) -> String {
    match value {
        Value::Year { from, to } => rng.between(from, to).to_string(),
        Value::Time { from_hour, to_hour } => {
            let hour = rng.between(from_hour, to_hour);
            let minute = rng.below(4) * 15;
            format!("{hour:02}:{minute:02}")
        }
        Value::Price { from, to } => format!("{} kels", rng.between(from, to)),
        Value::Number { from, to, unit } => format!("{} {unit}", rng.between(from, to)),
        Value::Town => world.towns[rng.below(world.towns.len())].clone(),
        Value::Person => loop {
            // Two people of one document differ, so a question about one
            // cannot be answered with the other.
            let person = &world.people[rng.below(world.people.len())];
            if !taken.contains(person) {
                return person.clone();
            }
        },
    }
}

/// The text of `fact` with the subject and the answer filled in.
fn fill(text: &str, name: &str, value: &str) -> String {
    text.replace("{name}", name).replace("{value}", value)
}

/// One document about `name`, a `kind`: the facts drawn, then laid out in
/// sections and brought up to length.
fn compose(rng: &mut SplitMix64, world: &World, kind: &Kind, name: &str, file: &str) -> Document {
    let mut optional: Vec<Template> = COMMON.iter().chain(&kind.measures).copied().collect();
    rng.shuffle(&mut optional);
    let wanted = MIN_FACTS + rng.below(MAX_FACTS - MIN_FACTS + 1);
    let mut chosen = vec![BUILT, TOWN];
    chosen.extend(SEASONS);
    chosen.extend(optional.into_iter().take(wanted - chosen.len()));
    chosen.sort_by_key(|template| template.section);

    let mut people = Vec::new();
    let mut facts = Vec::new();
    let mut sections: Vec<(Section, Vec<String>)> = Vec::new();
    for template in &chosen {
        let value = pick_value(rng, template.value, world, &people);
        if matches!(template.value, Value::Person) {
            people.push(value.clone());
        }
        let quote = fill(template.statement, name, &value);
        facts.push(Fact {
            document: file.to_owned(),
            question: fill(template.question, name, &value),
            subject: name.to_owned(),
            reference: value,
            quote: quote.clone(),
        });
        match sections.last_mut() {
            Some((section, sentences)) if *section == template.section => sentences.push(quote),
            _ => sections.push((template.section, vec![quote])),
        }
    }

    let mut words = chosen_words(name, &sections);
    let mut unused: Vec<(Section, &str)> = sections
        .iter()
        .flat_map(|(section, _)| section.fillers().iter().map(|filler| (*section, *filler)))
        .collect();
    rng.shuffle(&mut unused);
    while words < MIN_WORDS {
        let Some((section, filler)) = unused.pop() else {
            break;
        };
        let at = sections
            .iter()
            .position(|(held, _)| *held == section)
            .unwrap_or(0);
        let sentences = &mut sections[at].1;
        let place = if rng.coin() { 0 } else { sentences.len() };
        sentences.insert(place, filler.to_owned());
        words += filler.split_whitespace().count();
    }

    let mut text = format!("# {name}\n");
    for (section, sentences) in &sections {
        text.push_str(&format!(
            "\n## {}\n\n{}\n",
            section.heading(),
            sentences.join(" ")
        ));
    }
    Document {
        file: file.to_owned(),
        text,
        facts,
    }
}

/// The words a document of these sections holds, headings included.
fn chosen_words(name: &str, sections: &[(Section, Vec<String>)]) -> usize {
    let title = 1 + name.split_whitespace().count();
    sections
        .iter()
        .map(|(section, sentences)| {
            1 + section.heading().split_whitespace().count()
                + sentences
                    .iter()
                    .map(|sentence| sentence.split_whitespace().count())
                    .sum::<usize>()
        })
        .sum::<usize>()
        + title
}

/// `documents` invented documents, drawn from `seed`.
///
/// # Errors
/// There are no documents to write, or more than there are invented names.
pub fn generate(documents: usize, seed: u64) -> Result<Vec<Document>> {
    ensure!(documents >= 1, "--documents must be at least 1");
    ensure!(
        documents <= MAX_DOCUMENTS,
        "--documents {documents} is more than {MAX_DOCUMENTS}, the most that can be given names apart"
    );
    let mut rng = SplitMix64::new(seed);
    let mut places = invent(&mut rng, &PLACE_HEADS, &PLACE_TAILS, "");
    // Far fewer towns and people than documents, so that documents share them.
    let town_count = (documents / 8).max(2);
    let towns: Vec<String> = places.drain(..town_count).collect();
    let mut names = invent(&mut rng, &FIRST_NAMES, &LAST_NAMES, " ");
    names.truncate((documents / 6).max(3));
    let world = World {
        towns,
        people: names,
    };
    ensure!(
        places.len() >= documents,
        "too few invented names for {documents} documents"
    );

    Ok(places
        .into_iter()
        .take(documents)
        .map(|place| {
            let kind = &KINDS[rng.below(KINDS.len())];
            let name = format!("{place} {}", kind.title);
            let file = format!("{}.md", name.to_lowercase().replace(' ', "-"));
            compose(&mut rng, &world, kind, &name, &file)
        })
        .collect())
}

/// Writes `documents` to `out/corpus/` and their facts to `out/facts.json`,
/// `out` being new or empty.
///
/// # Errors
/// `out` holds files already (a corpus is never mixed with another's), or a
/// file cannot be written.
pub fn write(documents: &[Document], out: &Path) -> Result<()> {
    if out.exists() {
        let mut entries = std::fs::read_dir(out).with_context(|| out.display().to_string())?;
        if entries.next().is_some() {
            bail!(
                "{} is not empty: a corpus is not written over files",
                out.display()
            );
        }
    }
    let corpus = out.join(CORPUS_DIR);
    std::fs::create_dir_all(&corpus).with_context(|| corpus.display().to_string())?;
    for document in documents {
        let path = corpus.join(&document.file);
        std::fs::write(&path, &document.text).with_context(|| path.display().to_string())?;
    }
    let facts: Vec<&Fact> = documents
        .iter()
        .flat_map(|document| &document.facts)
        .collect();
    let mut json = serde_json::to_string_pretty(&facts).context("the facts")?;
    json.push('\n');
    let path = out.join(FACTS_FILE);
    std::fs::write(&path, json).with_context(|| path.display().to_string())
}
