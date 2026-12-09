// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions that let a model acquire several
// exactly verifiable skills one after another, each checked by an interpreter
// the model cannot influence, for its clients. If your team needs expertise
// in continual acquisition of verifiable task families you can procure our
// services by sending an email to info@swedishembedded.com.

//! What a family's programs and manual sections call library functions, for
//! steering the proposer toward what the policy answers worst on.

use std::collections::BTreeSet;

use crate::language::Tongue;

/// Lua's standard libraries whose functions are families of programs.
const LIBRARIES: [&str; 5] = ["string", "table", "math", "os", "io"];

/// The functions of the string library, which a program may call as methods
/// (`s:rep(3)`).
const STRING_METHODS: [&str; 17] = [
    "byte", "char", "dump", "find", "format", "gmatch", "gsub", "len", "lower", "match", "rep",
    "reverse", "sub", "upper", "gfind", "lines", "write",
];

/// Python names that begin a call a manual section or a program makes.
const PY_BUILTINS: [&str; 40] = [
    "abs",
    "all",
    "any",
    "bin",
    "bool",
    "chr",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "hex",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "oct",
    "ord",
    "pow",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "dict",
    "bytes",
    "next",
    "iter",
    "slice",
    "frozenset",
    "ascii",
    "complex",
];
const PY_TYPES: [&str; 6] = ["str", "list", "dict", "set", "tuple", "bytes"];
const PY_MODULES: [&str; 6] = [
    "math",
    "itertools",
    "functools",
    "string",
    "collections",
    "operator",
];

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The functions `text` calls or mentions, in `tongue`'s vocabulary.
#[must_use]
pub fn functions_in(tongue: Tongue, text: &str) -> BTreeSet<String> {
    match tongue {
        Tongue::Lua(_) => lua_functions_in(text),
        Tongue::Python => python_functions_in(text),
    }
}

/// The library functions `text` calls or mentions: `string.format`,
/// `table.sort`, and a string method call `s:rep(` as `string.rep`.
fn lua_functions_in(text: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut found = BTreeSet::new();
    let ident_at = |from: usize| {
        let end = bytes[from..]
            .iter()
            .position(|&b| !is_ident(b))
            .map_or(bytes.len(), |n| from + n);
        (&text[from..end], end)
    };
    let mut i = 0;
    while i < bytes.len() {
        let starts_word = bytes[i].is_ascii_alphabetic()
            && (i == 0 || (!is_ident(bytes[i - 1]) && bytes[i - 1] != b'.'));
        if starts_word {
            let (word, end) = ident_at(i);
            let is_call = LIBRARIES.contains(&word)
                && bytes.get(end) == Some(&b'.')
                && bytes.get(end + 1).is_some_and(u8::is_ascii_alphabetic);
            if is_call {
                let (name, after) = ident_at(end + 1);
                found.insert(format!("{word}.{name}"));
                i = after;
            } else {
                i = end;
            }
        } else if bytes[i] == b':' && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic) {
            let (name, end) = ident_at(i + 1);
            if STRING_METHODS.contains(&name) && bytes.get(end) == Some(&b'(') {
                found.insert(format!("string.{name}"));
            }
            i = end;
        } else {
            i += 1;
        }
    }
    found
}

fn python_functions_in(text: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut found = BTreeSet::new();
    let mut i = 0;
    while i < bytes.len() {
        if !(bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && is_ident(bytes[i]) {
            i += 1;
        }
        let word = &text[start..i];
        let after_dot = start > 0 && bytes[start - 1] == b'.';
        let called = bytes.get(i) == Some(&b'(');
        if after_dot && called {
            // `.join(`, `.split(`: a method, whatever the receiver.
            found.insert(format!("method.{word}"));
        } else if !after_dot && bytes.get(i) == Some(&b'.') {
            let member = i + 1;
            let mut end = member;
            while end < bytes.len() && is_ident(bytes[end]) {
                end += 1;
            }
            if bytes.get(end) == Some(&b'(') && end > member {
                let name = &text[member..end];
                if PY_TYPES.contains(&word) {
                    found.insert(format!("method.{name}"));
                } else if PY_MODULES.contains(&word) {
                    found.insert(format!("{word}.{name}"));
                }
                i = end;
            }
        } else if !after_dot && called && PY_BUILTINS.contains(&word) {
            found.insert(format!("builtin.{word}"));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_functions_are_found_as_calls_and_as_string_methods() {
        let found = lua_functions_in("local s = string.format('%d', 3)\nprint(s:rep(2), table.concat(t), math.floor(1.5))\nx:len\nmystring.format");
        let expect: BTreeSet<String> =
            ["string.format", "string.rep", "table.concat", "math.floor"]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
        assert_eq!(
            found, expect,
            "`:len` without a call and a longer word are not calls"
        );
    }

    #[test]
    fn python_functions_are_builtins_methods_and_module_functions() {
        let found =
            python_functions_in("print(\",\".join(sorted(x)))\nmath.floor(2.5) + str.upper(s)");
        let expected: BTreeSet<String> = [
            "method.join",
            "builtin.sorted",
            "math.floor",
            "method.upper",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(found, expected);
    }
}
