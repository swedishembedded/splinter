#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements papers whose every empirical number is generated from the evidence, for its clients. If
# your team needs expertise in making a report reproducible from its data, you can procure our services by sending an
# email to info@swedishembedded.com.
"""List the numeric literals typed into the paper's LaTeX sources, so each can be replaced by \\ev{key} or a generated
table (generated/evidence-keys.csv lists the keys). Model names, references, code, revisions and URLs are skipped; what
remains is a candidate, to be judged by its reader: a typographic length or a section number is not an empirical value.

usage: hardcoded_numbers.py PAPER_DIR [--count]"""

import re
import sys
from pathlib import Path

SKIP_ENV = re.compile(r"\\begin\{(verbatim|lstlisting|tikzpicture)\}.*?\\end\{\1\}", re.S)
SKIP = re.compile(
    r"(?<!\\)%.*"                                                          # comments
    r"|\\(?:c?ref|Cref|label|cite|input|inputrows|nolinkurl|url|texttt|href|ev|claim|includegraphics|vspace|hspace)"
    r"(?:\[[^\]]*\])?\{[^{}]*\}(?:\{[^{}]*\})?"
    r"|\\begin\{(?:tabular|longtable)\}(?:\[[^\]]*\])?\{[^\n]*\}"         # column specifications
    r"|Qwen3(?:\.\d)?-\d+(?:\.\d)?B(?:-FP8)?|Inkling \d|Lua~?5\.\d|Vim~?9\.\d|\b[48]B\b|\b27B\b"
    r"|\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?"                                     # other macros and their optional arguments
    r"|\d+(?:\.\d+)?\s?(?:cm|mm|pt|em|ex)\b")
NUMBER = re.compile(r"(?<![A-Za-z\d])[+-]?\d[\d,]*(?:\.\d+)?")


def literals(text: str):
    text = SKIP_ENV.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    for n, line in enumerate(text.splitlines(), 1):
        found = NUMBER.findall(SKIP.sub(" ", line))
        if found:
            yield n, found


def main(paper: str, count: bool) -> int:
    total = 0
    for path in sorted([*Path(paper, "sections").glob("*.tex"), *Path(paper).glob("*.tex")]):
        rows = list(literals(path.read_text()))
        n = sum(len(f) for _, f in rows)
        total += n
        if count:
            print(f"{n:5d}  {path.relative_to(paper)}")
        else:
            for line, found in rows:
                print(f"{path.relative_to(paper)}:{line}: {' '.join(found)}")
    print(f"{total:5d}  numeric literals typed into the sources")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--count" in sys.argv[2:]))
