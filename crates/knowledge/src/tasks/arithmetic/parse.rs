// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The reading of a working into an expression.

use super::MAX_OPERATIONS;

/// A working: a quote of a number, a constant, or an operation on two workings.
#[derive(Debug, PartialEq)]
pub(super) enum Expr {
    Quote(String),
    Constant(f64),
    Apply(char, Box<Expr>, Box<Expr>),
}

/// The deepest parenthesising a working holds.
const MAX_DEPTH: usize = 6;

/// Reads `text` as a working: `+ - * /` over quotes (in `'`, `"` or typographic
/// quotes), plain numbers and parentheses, `*` and `/` binding tighter.
pub(super) fn parse(text: &str) -> Result<Expr, String> {
    let mut parser = Parser {
        chars: text.chars().collect(),
        at: 0,
        operations: 0,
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
    operations: usize,
}

impl Parser {
    fn skip_space(&mut self) {
        while self.chars.get(self.at).is_some_and(|c| c.is_whitespace()) {
            self.at += 1;
        }
    }

    /// The next operator among `ops`, consumed; an error where it is more
    /// than [`MAX_OPERATIONS`] of the working.
    fn operator(&mut self, ops: [char; 2]) -> Result<Option<char>, String> {
        self.skip_space();
        let Some(&c) = self.chars.get(self.at) else {
            return Ok(None);
        };
        let op = match c {
            '\u{d7}' => '*',
            '\u{f7}' => '/',
            '\u{2212}' => '-',
            other => other,
        };
        if !ops.contains(&op) {
            return Ok(None);
        }
        self.at += 1;
        self.operations += 1;
        if self.operations > MAX_OPERATIONS {
            return Err(format!(
                "the working holds more than {MAX_OPERATIONS} operations"
            ));
        }
        Ok(Some(op))
    }

    fn sum(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.product(depth)?;
        while let Some(op) = self.operator(['+', '-'])? {
            let right = self.product(depth)?;
            left = Expr::Apply(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn product(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.factor(depth)?;
        while let Some(op) = self.operator(['*', '/'])? {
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
