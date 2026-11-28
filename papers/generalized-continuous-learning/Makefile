# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements local models that keep learning from verified
# experience, generation after generation, for its clients. If your team needs
# expertise in continual learning judged by an independent examiner, you can
# procure our services by sending an email to info@swedishembedded.com.

PAPER := paper
include ../paper.mk

SOURCES := $(PAPER).tex status.txt references.bib $(wildcard *.tex sections/*.tex)

# The tables and figure data are made from data/ (the examiner's verdict of the Lua run, and data/vim-transfer/, a copy of
# the aggregate files of the private evidence dataset swedishembedded/source-to-transfer-evidence) into the build
# directory; the paper reads them as generated/* through TEXINPUTS, so a build writes nothing into this directory.
GENERATED := $(BUILD)/generated
VIM_FILES := evaluation/aggregates.json decision/decision-eval-exam.json decision/secondary-eval-exam.json \
	decision/decision-eval-unseen.json decision/secondary-eval-unseen.json decision/student-only-decision-eval-exam.json \
	decision/student-only-secondary-eval-exam.json loop/loop.json loop/rerun-8b.json loop/rerun-4b.json loop/seed-replicates.json \
	retention/retention.json material/funnel.json
export TEXINPUTS := $(BUILD):

# The evidence layer: paper_evidence.py normalises every comparison of data/ and checks the invariants, paper_stats.py
# decides each one, paper_claims.py computes the claim registry (data/claims.json) and paper_compute.py the compute
# accounting (data/compute/). The build fails on a broken invariant or a registry that is not what the evidence gives.
EVIDENCE_SCRIPTS := $(addprefix scripts/,paper_data.py paper_evidence.py paper_stats.py paper_claims.py paper_compute.py \
	rsi5_criteria.py)
EVIDENCE_DATA := data/claims.json data/compute/measurements.json data/compute/missing.json

$(GENERATED)/.stamp: $(EVIDENCE_SCRIPTS) $(EVIDENCE_DATA) data/rsi5-groups-G.json data/artifacts.csv data/builds.csv \
		$(addprefix data/vim-transfer/,$(VIM_FILES))
	python3 scripts/paper_data.py data $(GENERATED)
	touch $@

.PHONY: evidence/validate claims numbers/inventory compute-data
# Check the evidence's invariants and that the claim registry is the computed one, without building anything.
evidence/validate:
	python3 scripts/paper_evidence.py data > /dev/null
	python3 scripts/paper_claims.py data

# Recompute the status of every claim and ledger row of data/claims.json from the evidence.
claims:
	python3 scripts/paper_claims.py data --write

# The numeric literals typed into the LaTeX sources, each a candidate for \ev{key} (generated/evidence-keys.csv).
numbers/inventory:
	python3 scripts/hardcoded_numbers.py .

# Refresh data/compute/measurements.json from the unpacked archives of the evidence datasets
# (runs/arm-runs.tar.zst and material/material-manifests.tar.zst of source-to-transfer-evidence,
# records/rsi5-lineages.tar.xz of generalized-continuous-learning-evidence):
#   make compute-data ARM_RUNS=DIR MATERIAL=DIR LUA=DIR
compute-data:
	test -n "$(ARM_RUNS)" -a -n "$(MATERIAL)" -a -n "$(LUA)"
	python3 -I scripts/extract_compute.py $(ARM_RUNS) $(MATERIAL) $(LUA) > data/compute/measurements.json

# Every figure is a TikZ/pgfplots picture in figures/<name>-body.tex that reads generated/ and shares figures/style.tex.
# The paper inputs the body, so the figure is typeset as vector graphics in the paper's own fonts; figures/<name>.tex
# wraps the same body as a standalone document, compiled to a vector PDF and a PNG and lossless WebP preview at twice
# 96 dpi, which are published with the figure data.
FIGURES := concept example method lua-generations funnel exams records iterative resolution seeds retention practice claims
PREVIEWS := $(foreach f,$(FIGURES),$(BUILD)/previews/fig-$(f).png $(BUILD)/previews/fig-$(f).webp)

$(BUILD)/figures/fig-%.pdf: figures/%.tex figures/%-body.tex figures/style.tex $(GENERATED)/.stamp
	mkdir -p $(BUILD)/figures
	# twice, so that a legend placed by name resolves
	for pass in 1 2; do cd figures && TEXINPUTS=.:$(BUILD): pdflatex -interaction=nonstopmode -halt-on-error \
	    -output-directory=$(BUILD)/figures -jobname=fig-$* $*.tex > /dev/null \
	    || { tail -40 $(BUILD)/figures/fig-$*.log; exit 1; }; cd ..; done
	! grep -E '^(Overfull|Underfull)|Warning' $(BUILD)/figures/fig-$*.log

$(BUILD)/previews/fig-%.png: $(BUILD)/figures/fig-%.pdf
	mkdir -p $(BUILD)/previews
	# The shell opens both files: a gs confined by its host (an AppArmor profile, for one) is refused paths outside its
	# allowed set and fails with "undefinedfilename ... Permission denied" on a readable PDF; stdin/stdout always work.
	gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r192 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=- - \
	    < $< > $@.tmp && mv $@.tmp $@

# The same preview as lossless WebP, for web pages (ImageMagick).
$(BUILD)/previews/fig-%.webp: $(BUILD)/previews/fig-%.png
	magick $< -define webp:lossless=true $@.tmp.webp && mv $@.tmp.webp $@

.PRECIOUS: $(BUILD)/figures/fig-%.pdf $(BUILD)/previews/fig-%.png
.PHONY: previews
previews: $(PREVIEWS)

# The paper typesets the figure bodies itself; the previews are published with the figure data (make previews), so
# the PDF does not wait for them, nor for a Ghostscript the build host may confine.
$(PDF): $(SOURCES) $(wildcard figures/*.tex) $(GENERATED)/.stamp
	$(call latexmk-pdf,$(PAPER).tex)

.PHONY: vim-data
# Refresh data/vim-transfer/ from a snapshot of the evidence dataset:
#   hf download swedishembedded/source-to-transfer-evidence --repo-type dataset --local-dir DIR
#   make vim-data EVIDENCE=DIR
vim-data:
	test -n "$(EVIDENCE)"
	$(foreach f,$(VIM_FILES),install -D -m 644 $(EVIDENCE)/$(f) data/vim-transfer/$(f) &&) true

# The arXiv source archive, built with the PDF and checked by compiling it as arXiv does (papers/tools/make_arxiv.py).
all: $(ARXIV)

$(ARXIV): $(PDF) $(ARXIV_TOOL)
	python3 $(ARXIV_TOOL) build --paper . --build $(BUILD) --job $(NAME) --out $@
	python3 $(ARXIV_TOOL) check --archive $@ --main-log $(BUILD)/$(NAME).log --work $(BUILD)/arxiv-check

.PHONY: arxiv arxiv/check
arxiv: $(ARXIV)

# Rebuilds the archive from the last PDF build and checks it in a clean room.
arxiv/check: $(PDF)
	python3 $(ARXIV_TOOL) build --paper . --build $(BUILD) --job $(NAME) --out $(ARXIV)
	python3 $(ARXIV_TOOL) check --archive $(ARXIV) --main-log $(BUILD)/$(NAME).log --work $(BUILD)/arxiv-check

clean::
	rm -f $(ARXIV)

.PHONY: final
# A final paper (status.txt) holds no claim awaiting a result; verify's Final test checks it, as
# .agents/rules/papers.md asks of a paper's final target.
final: verify

.PHONY: verify
# The analysis scripts' tests (the criteria of prereg/rsi5.md as read from the examiner's group verdict, the figure
# data and the hygiene of the sources) and the tests of the reproduction scripts (reproduce/).
verify:
	python3 scripts/test_rsi5_criteria.py
	python3 scripts/test_paper_data.py
	python3 scripts/test_paper_evidence.py
	python3 scripts/test_reproduce.py
	python3 $(ARXIV_TOOL_TEST)
