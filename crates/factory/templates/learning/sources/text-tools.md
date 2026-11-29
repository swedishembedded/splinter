<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Text tools

## Sorting lines

`sort FILE` writes the lines of FILE in order; `-n` compares numbers, `-r` reverses, `-k N` sorts by the Nth field and
`-t C` sets the field separator. `sort -u` keeps one of each equal line. `sort -o FILE FILE` sorts a file in place.

## Removing repeated lines

`uniq` drops a line equal to the one before it, so it is used after `sort`; `uniq -c` counts each run. To keep the
first of each line in its original order, `awk '!seen[$0]++' FILE` prints a line only the first time it appears.

## Substituting text

`sed -i 's/OLD/NEW/' FILE` replaces the first OLD of every line in place; `g` after the last slash replaces each.
`sed -i '/PATTERN/d' FILE` deletes the lines matching PATTERN, and `sed -i 'N,Md'` lines N to M.

## Columns

`cut -d C -f N FILE` prints the Nth field of each line split at C. `awk -F C '{ print $2, $1 }'` reorders fields, and
`paste -d C A B` joins the lines of two files side by side.
