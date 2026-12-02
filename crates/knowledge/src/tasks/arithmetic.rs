// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Whether a number reference is worked out from the numbers a task states.
//!
//! The model that proposes an arithmetic task states its working: a short
//! expression of `+`, `-`, `*` and `/` over quoted numbers and small
//! constants, `('40 mA' + '900 mA') / 2`. The working is admitted when it can
//! be checked end to end ([`check`]):
//!
//! * every quote occurs word for word in the cited sections or the question,
//!   holds one number as that text states it, and cuts no number short;
//! * a constant is a count the question names, 100 where it asks for a
//!   percentage, or a unit factor ([`FACTORS`]);
//! * no operation is trivial (`a - a`, `a / a`, a product with 0 or 1, a sum with 0)
//!   and the working combines at least two quoted numbers, so a number that is
//!   only looked up or rescaled is no derivation;
//! * the working's last operation is one the question names
//!   ([`named_operations`]), and a question naming none is refused;
//! * the result equals the reference at the precision the reference states:
//!   `0.333` is `1/3`.
//!
//! Nothing is searched for: a reference some combination of the task's
//! numbers happens to equal is admitted only when the working says which.

/// Unit factors a working may scale by, up or down: thousands and millions
/// (milli, kilo), minutes, hours and days.
const FACTORS: [f64; 5] = [1e3, 1e6, 60.0, 3600.0, 24.0];

/// The most quotes a working holds, and the longest quote in bytes.
const MAX_QUOTES: usize = 8;
const MAX_QUOTE_BYTES: usize = 80;

const ADD: u8 = 1;
const SUB: u8 = 2;
const MUL: u8 = 4;
const DIV: u8 = 8;

/// The operations a question may name, by the words that name them: the
/// operations a working may end in for each, and the name given in a refusal.
/// A total of repeated quantities is a product, an average and a "how many
/// times" are quotients, a percentage is a product with 100 or a quotient.
const OPERATION_WORDS: [(u8, &str, &[&str]); 6] = [
    (ADD, "sum", &["sum", "add", "plus"]),
    (
        ADD | MUL,
        "sum or product",
        &["total", "combined", "altogether", "together"],
    ),
    (
        SUB,
        "difference",
        &[
            "difference",
            "exceed",
            "exceeds",
            "minus",
            "subtract",
            "fewer",
            "more than",
            "less than",
            "how many more",
            "how much more",
            "how much less",
        ],
    ),
    (
        MUL,
        "product",
        &["product", "times", "multiplied", "multiply"],
    ),
    (
        DIV,
        "quotient",
        &["per", "ratio", "average", "divided", "divide", "quotient"],
    ),
    (MUL | DIV, "percentage", &["percent", "percentage", "%"]),
];

/// Where a count a question names in words is a constant of the working.
const NUMBER_WORDS: [(&str, f64); 16] = [
    ("one", 1.0),
    ("two", 2.0),
    ("three", 3.0),
    ("four", 4.0),
    ("five", 5.0),
    ("six", 6.0),
    ("seven", 7.0),
    ("eight", 8.0),
    ("nine", 9.0),
    ("ten", 10.0),
    ("eleven", 11.0),
    ("twelve", 12.0),
    ("twice", 2.0),
    ("double", 2.0),
    ("triple", 3.0),
    ("dozen", 12.0),
];

/// One number of a text: its value and the bytes it is written in, the sign,
/// exponent and scale word (`2 million`) included.
struct Written {
    value: f64,
    bytes: std::ops::Range<usize>,
}

fn is_minus(c: char) -> bool {
    c == '-' || c == '\u{2212}'
}

/// Characters a thousands group may be separated by.
fn is_group_separator(c: char) -> bool {
    matches!(c, ',' | ' ' | '\u{2009}' | '\u{202f}' | '\u{00a0}')
}

/// The numbers `text` states, with where each is written. Thousands
/// separators (`1,200`, `1 000 000`, a thin space), decimals, an exponent
/// (`1e6`) and a scale word (`2 million`) are read; a minus is a sign only
/// where it does not follow a letter or a digit; a hyphen after a word with a
/// digit (`5V-12V`, `2019-2024`) begins the other end of a range; a number
/// inside a name (`UART-2`, `I2C`) is none.
fn written_numbers(text: &str) -> Vec<Written> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let digit_at = |i: usize| chars.get(i).is_some_and(|(_, c)| c.is_ascii_digit());
    let mut found = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        if !chars[at].1.is_ascii_digit() {
            at += 1;
            continue;
        }
        let start = at;
        let before = start.checked_sub(1).map(|i| chars[i].1);
        let mut first_byte = chars[start].0;
        let mut negative = false;
        let mut name = before.is_some_and(char::is_alphabetic);
        if before.is_some_and(is_minus) {
            let word_end = start - 1;
            let mut word_start = word_end;
            while word_start > 0
                && (chars[word_start - 1].1.is_alphanumeric() || chars[word_start - 1].1 == '.')
            {
                word_start -= 1;
            }
            let word = &chars[word_start..word_end];
            if word.is_empty() {
                negative = true;
                first_byte = chars[word_end].0;
            } else {
                name = !word.iter().any(|(_, c)| c.is_ascii_digit());
            }
        }

        let mut digits = String::new();
        // Digits since the last separator: a separator opens a thousands
        // group only after one to three digits and before exactly three.
        let mut group = 0;
        let mut decimal = false;
        while at < chars.len() {
            let c = chars[at].1;
            let next_group = !decimal
                && is_group_separator(c)
                && (1..=3).contains(&group)
                && (at + 1..at + 4).all(digit_at)
                && !digit_at(at + 4);
            if c.is_ascii_digit() {
                digits.push(c);
                group += 1;
            } else if c == '.' && !decimal && digit_at(at + 1) {
                decimal = true;
                digits.push(c);
            } else if next_group {
                group = 0;
            } else {
                break;
            }
            at += 1;
        }
        let mut exponent = 0i32;
        if matches!(chars.get(at).map(|(_, c)| *c), Some('e' | 'E')) {
            let sign = chars.get(at + 1).map(|(_, c)| *c);
            let signed = matches!(sign, Some('+' | '-'));
            let first = at + 1 + usize::from(signed);
            if digit_at(first) {
                let mut end = first;
                let mut value = String::new();
                while digit_at(end) {
                    value.push(chars[end].1);
                    end += 1;
                }
                if let Ok(parsed) = value.parse::<i32>() {
                    exponent = if sign == Some('-') { -parsed } else { parsed };
                    at = end;
                }
            }
        }
        let mut scale = 1.0;
        let mut word_start = at;
        while chars.get(word_start).is_some_and(|(_, c)| *c == ' ') {
            word_start += 1;
        }
        let mut word_end = word_start;
        while chars.get(word_end).is_some_and(|(_, c)| c.is_alphabetic()) {
            word_end += 1;
        }
        let word: String = chars[word_start..word_end]
            .iter()
            .map(|(_, c)| c.to_ascii_lowercase())
            .collect();
        if let Some(factor) = [("thousand", 1e3), ("million", 1e6), ("billion", 1e9)]
            .iter()
            .find_map(|(name, factor)| (word == *name).then_some(*factor))
        {
            scale = factor;
            at = word_end;
        }
        let last_byte = chars.get(at).map_or(text.len(), |(byte, _)| *byte);
        if name {
            continue;
        }
        if let Ok(value) = digits.parse::<f64>() {
            let value = value * 10f64.powi(exponent) * scale;
            found.push(Written {
                value: if negative { -value } else { value },
                bytes: first_byte..last_byte,
            });
        }
    }
    found
}

/// The numbers `text` states, in order ([`written_numbers`]).
#[must_use]
pub fn operands(text: &str) -> Vec<f64> {
    written_numbers(text).into_iter().map(|n| n.value).collect()
}

/// Whether `quote`, which holds one number, occurs in `text` as that number
/// and cuts no number of `text` short: `5` is not in `250` or `UART-2`.
fn quotes_number_of(text: &str, quote: &str, value: f64) -> bool {
    let numbers = written_numbers(text);
    text.match_indices(quote).any(|(at, _)| {
        let span = at..at + quote.len();
        let mut touching = numbers
            .iter()
            .filter(|n| n.bytes.start < span.end && span.start < n.bytes.end);
        matches!(
            (touching.next(), touching.next()),
            (Some(n), None)
                if span.start <= n.bytes.start
                    && n.bytes.end <= span.end
                    && (n.value - value).abs() <= 1e-9 * value.abs().max(1.0)
        )
    })
}

/// The operations the question names: the operations a working may end in
/// for each, and what each is called.
fn named_operations(question: &str) -> (u8, Vec<&'static str>) {
    let lowered = question.to_lowercase();
    let words: Vec<&str> = lowered
        .split(|c: char| !(c.is_alphanumeric() || c == '%'))
        .filter(|w| !w.is_empty())
        .collect();
    // "How many times larger" asks for a ratio, not a product.
    let padded = format!(" {} ", words.join(" ")).replace(" how many times ", " ratio ");
    let mut tops = 0;
    let mut names = Vec::new();
    for (accepted, name, spellings) in OPERATION_WORDS {
        if spellings
            .iter()
            .any(|word| padded.contains(&format!(" {word} ")))
        {
            tops |= accepted;
            names.push(name);
        }
    }
    (tops, names)
}

/// Whether the question asks for a percentage.
fn names_percentage(question: &str) -> bool {
    let lowered = question.to_lowercase();
    lowered.contains('%') || lowered.contains("percent")
}

/// The constants the question allows its working: counts it states in
/// digits or words, 100 where it asks for a percentage, and the unit factors.
fn allowed_constants(question: &str) -> Vec<f64> {
    let mut allowed = operands(question);
    let lowered = question.to_lowercase();
    allowed.extend(
        lowered
            .split(|c: char| !c.is_alphabetic())
            .filter_map(|word| NUMBER_WORDS.iter().find(|(name, _)| *name == word))
            .map(|(_, value)| *value),
    );
    if names_percentage(question) {
        allowed.push(100.0);
    }
    allowed.extend(FACTORS);
    allowed
}

/// How closely a result must equal `reference`: the decimals it states.
fn tolerance(reference: &str) -> f64 {
    match reference.trim().split_once('.') {
        Some((_, fraction)) => 0.5 * 10f64.powi(-(fraction.len() as i32)) + 1e-9,
        None => {
            1e-9 * reference
                .trim()
                .parse::<f64>()
                .map_or(1.0, f64::abs)
                .max(1.0)
        }
    }
}

/// A working: a quote of a number, a constant, or an operation on two workings.
#[derive(Debug, PartialEq)]
enum Expr {
    Quote(String),
    Constant(f64),
    Apply(char, Box<Expr>, Box<Expr>),
}

/// The deepest parenthesising a working holds.
const MAX_DEPTH: usize = 6;

/// Reads `text` as a working: `+ - * /` over quotes (in `'`, `"` or typographic
/// quotes), plain numbers and parentheses, `*` and `/` binding tighter.
fn parse(text: &str) -> Result<Expr, String> {
    let mut parser = Parser {
        chars: text.chars().collect(),
        at: 0,
    };
    let expr = parser.sum(0)?;
    parser.skip_space();
    match parser.chars.get(parser.at) {
        None => Ok(expr),
        Some(c) => Err(format!("`{c}` was not expected in the working")),
    }
}

struct Parser {
    chars: Vec<char>,
    at: usize,
}

impl Parser {
    fn skip_space(&mut self) {
        while self.chars.get(self.at).is_some_and(|c| c.is_whitespace()) {
            self.at += 1;
        }
    }

    /// The next operator among `ops`, consumed.
    fn operator(&mut self, ops: [char; 2]) -> Option<char> {
        self.skip_space();
        let c = *self.chars.get(self.at)?;
        let op = match c {
            '\u{d7}' => '*',
            '\u{f7}' => '/',
            '\u{2212}' => '-',
            other => other,
        };
        ops.contains(&op).then(|| {
            self.at += 1;
            op
        })
    }

    fn sum(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.product(depth)?;
        while let Some(op) = self.operator(['+', '-']) {
            let right = self.product(depth)?;
            left = Expr::Apply(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn product(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.factor(depth)?;
        while let Some(op) = self.operator(['*', '/']) {
            let right = self.factor(depth)?;
            left = Expr::Apply(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn factor(&mut self, depth: usize) -> Result<Expr, String> {
        self.skip_space();
        let Some(&c) = self.chars.get(self.at) else {
            return Err("the working ends where a quote or number was expected".into());
        };
        match c {
            '(' => {
                if depth >= MAX_DEPTH {
                    return Err(format!("the working nests deeper than {MAX_DEPTH} levels"));
                }
                self.at += 1;
                let inner = self.sum(depth + 1)?;
                self.skip_space();
                if self.chars.get(self.at) == Some(&')') {
                    self.at += 1;
                    Ok(inner)
                } else {
                    Err("a parenthesis is not closed in the working".into())
                }
            }
            '\'' | '"' | '\u{2018}' | '\u{201c}' => {
                let close = match c {
                    '\u{2018}' => '\u{2019}',
                    '\u{201c}' => '\u{201d}',
                    other => other,
                };
                let start = self.at + 1;
                let length = self.chars[start..]
                    .iter()
                    .position(|d| *d == close)
                    .ok_or("a quote is not closed in the working")?;
                self.at = start + length + 1;
                Ok(Expr::Quote(
                    self.chars[start..start + length].iter().collect(),
                ))
            }
            c if c.is_ascii_digit() => {
                let start = self.at;
                while self
                    .chars
                    .get(self.at)
                    .is_some_and(|d| d.is_ascii_digit() || *d == '.')
                {
                    self.at += 1;
                }
                let text: String = self.chars[start..self.at].iter().collect();
                text.parse()
                    .map(Expr::Constant)
                    .map_err(|_| format!("{text:?} is no number"))
            }
            other => Err(format!(
                "`{other}` was not expected in the working: a quote, a number or ( belongs there"
            )),
        }
    }
}

/// What evaluating a working found beside its value.
#[derive(Default)]
struct Tally {
    quotes: usize,
}

/// The value of `expr`, or why it is no working: a quote the sections do not
/// hold, a constant the question does not allow, a step that adds nothing,
/// scales by one, takes a quantity from or divides it by itself.
fn evaluate(
    expr: &Expr,
    tally: &mut Tally,
    constants: &[f64],
    sections: &[String],
    question: &str,
) -> Result<f64, String> {
    match expr {
        Expr::Quote(quote) => {
            tally.quotes += 1;
            if tally.quotes > MAX_QUOTES {
                return Err(format!("the working quotes more than {MAX_QUOTES} numbers"));
            }
            quoted_value(quote, sections, question)
        }
        Expr::Constant(value) => {
            if constants.iter().any(|c| (c - value).abs() < 1e-9) {
                Ok(*value)
            } else {
                Err(format!(
                    "the constant {value} is neither a count the question names, 100 for a \
                     percentage, nor a unit factor ({FACTORS:?})"
                ))
            }
        }
        Expr::Apply(op, left, right) => {
            let a = evaluate(left, tally, constants, sections, question)?;
            let b = evaluate(right, tally, constants, sections, question)?;
            let trivial = |why: &str| Err(format!("a trivial step ({a} {op} {b}): {why}"));
            let same = (a - b).abs() < 1e-9;
            match op {
                '+' if a == 0.0 || b == 0.0 => trivial("a sum with 0"),
                '+' => Ok(a + b),
                '*' if [a, b].iter().any(|x| *x == 0.0 || *x == 1.0) => {
                    trivial("a product with 0 or 1")
                }
                '*' => Ok(a * b),
                '-' if same => trivial("a quantity taken from itself"),
                '-' if b == 0.0 => trivial("a difference with 0"),
                '-' => Ok(a - b),
                '/' if b == 0.0 => Err("a division by 0".into()),
                '/' if same => trivial("a quantity divided by itself"),
                '/' if b == 1.0 => trivial("a division by 1"),
                _ => Ok(a / b),
            }
        }
    }
}

/// The bit of a working's last operation among the operations a question names.
fn top_bit(op: char) -> u8 {
    match op {
        '+' => ADD,
        '-' => SUB,
        '*' => MUL,
        _ => DIV,
    }
}

/// Why `working` does not give `reference`, or `Ok` when it does: the checks
/// the module states, over the cited `sections` and the `question`.
///
/// # Errors
/// The first check the working fails, in the words a refusal reports.
pub fn check(
    working: Option<&str>,
    reference: &str,
    sections: &[String],
    question: &str,
) -> Result<(), String> {
    let wanted = reference
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("{reference:?} is not a number"))?;
    let Some(working) = working.map(str::trim).filter(|w| !w.is_empty()) else {
        return Err(format!(
            "{reference} comes with no working: state in `working` the expression over quoted \
             numbers of the cited sections or the question that gives it"
        ));
    };
    let (named, names) = named_operations(question);
    if named == 0 {
        return Err(
            "the question names no operation (sum, difference, product, ratio, average, \
             percent): without one any working would do"
                .into(),
        );
    }
    let expr = parse(working)?;
    let Expr::Apply(top, ..) = &expr else {
        return Err("the working is a single number, which is a lookup".into());
    };
    let mut tally = Tally::default();
    let result = evaluate(
        &expr,
        &mut tally,
        &allowed_constants(question),
        sections,
        question,
    )?;
    if tally.quotes < 2 {
        return Err(
            "the working combines fewer than two quoted numbers: a number looked up or only \
             rescaled is no derivation"
                .into(),
        );
    }
    if top_bit(*top) & named == 0 {
        return Err(format!(
            "the working ends in `{top}`, not the {} the question asks for",
            names.join(" or ")
        ));
    }
    if (result - wanted).abs() > tolerance(reference) {
        return Err(format!("the working gives {result}, not {reference}"));
    }
    Ok(())
}

/// The number `quote` holds, when it is word for word in a section or the
/// question and cuts no number there short.
fn quoted_value(quote: &str, sections: &[String], question: &str) -> Result<f64, String> {
    if quote.len() > MAX_QUOTE_BYTES {
        return Err(format!(
            "the quote {quote:?} is longer than {MAX_QUOTE_BYTES} bytes"
        ));
    }
    let numbers = operands(quote);
    let [value] = numbers[..] else {
        return Err(format!(
            "the quote {quote:?} holds {} numbers: quote one",
            numbers.len()
        ));
    };
    if sections
        .iter()
        .map(String::as_str)
        .chain([question])
        .any(|text| quotes_number_of(text, quote, value))
    {
        Ok(value)
    } else {
        Err(format!(
            "the quote {quote:?} is not that number word for word in the cited sections or the \
             question"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHEET: &str = "It draws 40 mA when idle, 900 mA at full load, 250 mA asleep on UART-2.";

    fn sheet() -> Vec<String> {
        vec![SHEET.to_string()]
    }

    fn checked(working: &str, reference: &str, question: &str) -> Result<(), String> {
        check(Some(working), reference, &sheet(), question)
    }

    #[test]
    fn a_range_keeps_both_ends_and_a_number_is_read_as_written() {
        assert_eq!(operands("a 5V-12V supply"), [5.0, 12.0]);
        assert_eq!(operands("from 2019-2024"), [2019.0, 2024.0]);
        assert_eq!(operands("a clock of 1e6 Hz and 2.5E-3 s"), [1e6, 2.5e-3]);
        assert_eq!(
            operands("1 000 000 baud, 1\u{2009}200 mA, 12 000.5 g, 1,200 V"),
            [1e6, 1200.0, 12000.5, 1200.0]
        );
        assert_eq!(operands("2 million units"), [2e6]);
    }

    #[test]
    fn a_minus_is_a_sign_only_where_it_follows_neither_a_letter_nor_a_digit() {
        assert_eq!(operands("-5 V and 38 V"), [-5.0, 38.0]);
        assert_eq!(operands("UART-2 on I2C and RS-485"), Vec::<f64>::new());
        assert_eq!(operands("1.5 then 40 mA"), [1.5, 40.0]);
    }

    #[test]
    fn a_quote_is_a_number_the_text_states_and_cuts_none_short() {
        assert!(quoted_value("40 mA", &sheet(), "").is_ok());
        assert!(quoted_value("40 mA", &[], "Does 40 mA suffice, as a product?").is_ok());
        assert!(quoted_value("50 mA", &sheet(), "").is_err());
        // Inside 250, and inside a name.
        assert!(quoted_value("25", &sheet(), "").is_err());
        assert!(quoted_value("2", &sheet(), "").is_err());
        assert!(quoted_value("40 mA and 900 mA", &sheet(), "").is_err());
    }

    #[test]
    fn a_working_reads_with_the_usual_precedence_and_refuses_what_is_no_expression() {
        let sum = "What is the sum of the idle and full-load draw?";
        assert!(checked("'40 mA' + '900 mA'", "940", sum).is_ok());
        assert!(checked("\u{201c}40 mA\u{201d} + \u{2018}900 mA\u{2019}", "940", sum).is_ok());
        // * binds tighter than +, and parentheses override it.
        let total = "What is the sum of 2 idle draws and the asleep draw?";
        assert!(checked("2 * '40 mA' + '250 mA'", "330", total).is_ok());
        let twice = "What is the total of 2 pairs of an idle and an asleep draw?";
        assert!(checked("2 * ('40 mA' + '250 mA')", "580", twice).is_ok());
        // The product of the pair is not the sum the question names.
        assert!(checked("2 * ('40 mA' + '250 mA')", "580", total).is_err());
        for broken in [
            "'40 mA' +",
            "('40 mA' + '900 mA'",
            "'40 mA' '900 mA'",
            "40 + x",
        ] {
            assert!(checked(broken, "940", sum).is_err(), "{broken}");
        }
    }

    #[test]
    fn a_working_that_only_looks_up_or_rescales_a_number_is_no_derivation() {
        let question = "What is the product of the idle draw and one thousand?";
        let found = checked("'40 mA' * 1000", "40000", question);
        assert!(found.is_err_and(|why| why.contains("fewer than two")));
        let found = checked("'40 mA'", "40", "What is the sum of it?");
        assert!(found.is_err_and(|why| why.contains("lookup")));
        let found = checked(
            "'40 mA' - '40 mA'",
            "0",
            "What is the difference of the two?",
        );
        assert!(found.is_err_and(|why| why.contains("trivial")));
    }

    #[test]
    fn a_constant_the_question_does_not_allow_and_a_wrong_result_are_refused() {
        let question = "What is the sum of the idle and full-load draw?";
        let found = checked("'40 mA' + '900 mA' + 7", "947", question);
        assert!(found.is_err_and(|why| why.contains("constant")), "constant");
        let found = checked("'40 mA' + '900 mA'", "941", question);
        assert!(found.is_err_and(|why| why.contains("gives 940")), "result");
    }

    #[test]
    fn a_reference_is_held_to_the_precision_it_states() {
        let question = "What is the ratio of the idle draw to the asleep draw?";
        let ratio = "'40 mA' / '250 mA'";
        assert!(checked(ratio, "0.16", question).is_ok());
        // 0.2 is 0.16 to the one decimal it states; 0.3 is not.
        assert!(checked(ratio, "0.2", question).is_ok());
        assert!(checked(ratio, "0.3", question).is_err());
    }
}
