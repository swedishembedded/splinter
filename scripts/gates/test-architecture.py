#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements architecture gates that keep large Rust
# workspaces layered as they grow. If your team needs expertise in
# dependency architecture or build-time design rules, you can procure our
# services by sending an email to info@swedishembedded.com.

"""Specification of the architecture gate, on synthetic workspaces.

Each case builds the smallest workspace that breaks one rule and asserts the
gate names the breakage; the clean workspace asserts it stays quiet. The
gate itself reads the real workspace (architecture.py); this file never
does, so a rule cannot pass merely because today's tree happens to obey it.

Usage: python3 scripts/gates/test-architecture.py
"""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import architecture  # noqa: E402
import module_graph  # noqa: E402

TIERS = ["foundation", "storage", "domain", "adapters", "sdk", "sample"]


def workspace():
    """A clean four-crate workspace and the facts the gate is given."""
    arch = {
        "tiers": {"order": TIERS},
        "crates": {
            "core": "foundation",
            "store": "storage",
            "eval": "domain",
            "model": "adapters",
            "demo": "sample",
        },
        "brain": {"exception": [{"package": "model", "crate": "brain", "why": "x"}]},
        "limits": {"max_file_lines": 100},
    }
    packages = [
        pkg("core"),
        pkg("store", "core"),
        pkg("eval", "core", "store"),
        pkg("model", "eval", "brain"),
        pkg("demo", "model"),
    ]
    return arch, packages, {"crates/eval/src/lib.rs": 90}


def pkg(name, *deps, dev=()):
    return {
        "name": name,
        "deps": [{"name": d, "kind": None} for d in deps]
        + [{"name": d, "kind": "dev"} for d in dev],
    }


def run(arch, packages, files, mentions=lambda *_: True, graphs=None):
    return architecture.check(arch, packages, files, mentions, graphs or {})


def graph(edges, extra=()):
    """A crate's module graph from `{"a": ["b"]}` adjacency."""
    names = set(edges) | {b for bs in edges.values() for b in bs} | set(extra)
    return {"modules": sorted(names), "edges": {a: {b: f"src/{a}.rs:1" for b in bs} for a, bs in edges.items()}, "errors": []}


def parse(tree):
    """The module graph of a synthetic crate given as `{path: source}`."""
    return module_graph.graph("src/lib.rs", tree.get)


class Gate(unittest.TestCase):
    def failures(self, mutate):
        arch, packages, files = workspace()
        arch, packages, files = copy.deepcopy((arch, packages, files))
        mutate(arch, packages, files)
        return "\n".join(run(arch, packages, files))

    def test_a_clean_workspace_passes(self):
        arch, packages, files = workspace()
        self.assertEqual(run(arch, packages, files), [])

    def test_every_package_is_listed(self):
        out = self.failures(lambda a, p, f: p.append(pkg("stray")))
        self.assertIn("stray: not listed", out)

    def test_every_listed_crate_exists(self):
        out = self.failures(lambda a, p, f: a["crates"].update(ghost="domain"))
        self.assertIn("ghost: listed in architecture.toml but not a workspace package", out)

    def test_a_crate_names_a_declared_tier(self):
        out = self.failures(lambda a, p, f: a["crates"].update(eval="middle"))
        self.assertIn("eval: unknown tier 'middle'", out)

    def test_a_dependency_on_a_higher_tier_fails(self):
        out = self.failures(lambda a, p, f: p[1]["deps"].append({"name": "eval", "kind": None}))
        self.assertIn("store -> eval", out)
        self.assertIn("higher tier", out)

    def test_a_same_tier_dependency_needs_a_reviewed_exception(self):
        def mutate(a, p, f):
            a["crates"]["twin"] = "domain"
            p.append(pkg("twin", "eval"))
        self.assertIn("twin -> eval", self.failures(mutate))

        def allowed(a, p, f):
            mutate(a, p, f)
            a["same_layer"] = [{"from": "twin", "to": "eval", "why": "temporary"}]
        self.assertEqual(self.failures(allowed), "")

    def test_a_same_layer_exception_must_still_be_needed(self):
        def mutate(a, p, f):
            a["same_layer"] = [{"from": "eval", "to": "store", "why": "temporary"}]
        out = self.failures(mutate)
        self.assertIn("same_layer eval -> store", out)
        self.assertIn("different tiers", out)

        def gone(a, p, f):
            a["crates"]["twin"] = "domain"
            p.append(pkg("twin"))
            a["same_layer"] = [{"from": "twin", "to": "eval", "why": "temporary"}]
        self.assertIn("no longer exists", self.failures(gone))

    def test_dev_dependencies_do_not_count_against_the_tiers(self):
        def mutate(a, p, f):
            p[1]["deps"].append({"name": "demo", "kind": "dev"})
        self.assertEqual(self.failures(mutate), "")

    def test_a_forbidden_internal_dependency_is_caught_at_any_depth(self):
        def mutate(a, p, f):
            a["forbidden"] = [{"from": "demo", "to": "store", "why": "x"}]
        out = self.failures(mutate)
        self.assertIn("demo reaches store", out)
        self.assertIn("demo -> model -> eval -> store", out)

    def test_a_forbidden_external_dependency_is_caught_through_a_crate(self):
        def mutate(a, p, f):
            a["forbidden"] = [{"from": "demo", "to": "brain", "why": "x"}]
        self.assertIn("demo reaches brain", self.failures(mutate))

    def test_a_dev_dependency_does_not_make_something_reachable(self):
        def mutate(a, p, f):
            p[0]["deps"].append({"name": "libc", "kind": "dev"})
            a["forbidden"] = [{"from": "eval", "to": "libc", "why": "x"}]
        self.assertEqual(self.failures(mutate), "")

    def test_a_crate_without_an_exception_may_not_depend_on_brain(self):
        out = self.failures(lambda a, p, f: p[2]["deps"].append({"name": "brain", "kind": None}))
        self.assertIn("eval -> brain", out)
        out = self.failures(lambda a, p, f: p[2]["deps"].append({"name": "brain-core", "kind": "dev"}))
        self.assertIn("eval -> brain-core", out)

    def test_an_exception_covers_only_the_crate_it_names(self):
        def mutate(a, p, f):
            p[3]["deps"].append({"name": "gpu-core", "kind": None, "source": "git+https://github.com/swedishembedded/brain?rev=abc#abc"})
        self.assertIn("model -> gpu-core", self.failures(mutate))

    def test_a_stale_exception_fails_so_the_list_only_shrinks(self):
        def mutate(a, p, f):
            p[3]["deps"] = [d for d in p[3]["deps"] if d["name"] != "brain"]
        self.assertIn("brain exception model -> brain is stale", self.failures(mutate))

    def test_an_exception_needs_a_why(self):
        def mutate(a, p, f):
            a["brain"]["exception"][0]["why"] = ""
        self.assertIn("needs a why", self.failures(mutate))

    def test_only_an_allowed_crate_depends_on_sven(self):
        def mutate(a, p, f):
            a["sven"] = {"allowed": ["model"]}
        self.assertEqual(self.failures(mutate), "")

        def leak(a, p, f):
            mutate(a, p, f)
            p[2]["deps"].append({"name": "sven-sdk", "kind": None})
        self.assertIn("eval -> sven-sdk: only model may depend on sven", self.failures(leak))

        def internal(a, p, f):
            mutate(a, p, f)
            p[3]["deps"].append({"name": "sven-model", "kind": None})
        self.assertIn("model -> sven-model: a sven crate beyond the public SDK", self.failures(internal))

        def test_only(a, p, f):
            mutate(a, p, f)
            p[2]["deps"].append({"name": "sven-sdk", "kind": "dev"})
        self.assertEqual(self.failures(test_only), "", "a test may drive sven directly")

    def test_a_dependency_the_sources_never_name_fails(self):
        arch, packages, files = workspace()
        out = "\n".join(run(arch, packages, files, mentions=lambda pk, dep, kind: dep != "store"))
        self.assertIn("eval -> store: declared but never named", out)

    def test_surface_crates_may_depend_on_the_sdk_alone(self):
        def mutate(a, p, f):
            a["crates"]["sdk"] = "sdk"
            p.append(pkg("sdk", "model"))
            a["surface"] = {"tiers": ["sample"], "only": "sdk"}
            p[4]["deps"] = [{"name": "model", "kind": None}]
        out = self.failures(mutate)
        self.assertIn("demo -> model: a sample crate may depend only on sdk", out)

        def fine(a, p, f):
            mutate(a, p, f)
            p[4]["deps"] = [{"name": "sdk", "kind": None}, {"name": "serde", "kind": None}]
        self.assertEqual(self.failures(fine), "")

    def test_a_surface_crate_may_depend_on_a_crate_held_to_the_same_rule(self):
        # An interaction crate between the SDK and the surface is held to the
        # surface rule itself, so a surface crate reaching Splinter through it
        # still reaches it through the SDK alone.
        def layered(a, p, f):
            a["tiers"]["order"] = TIERS[:-1] + ["interaction", "sample"]
            a["crates"]["sdk"] = "sdk"
            a["crates"]["app"] = "interaction"
            p.append(pkg("sdk", "model"))
            p.append(pkg("app", "sdk"))
            a["surface"] = {"tiers": ["interaction", "sample"], "only": "sdk"}
            p[4]["deps"] = [{"name": "sdk", "kind": None}, {"name": "app", "kind": None}]
        self.assertEqual(self.failures(layered), "")

        def leaky(a, p, f):
            layered(a, p, f)
            p[-1]["deps"] = [{"name": "sdk", "kind": None}, {"name": "model", "kind": None}]
        self.assertIn("app -> model: a interaction crate may depend only on sdk", self.failures(leaky))

    def test_a_source_file_over_the_limit_fails_unless_ratcheted(self):
        def over(a, p, f):
            f["crates/eval/src/big.rs"] = 150
        self.assertIn("crates/eval/src/big.rs: 150 lines, over the 100-line limit", self.failures(over))

        def ratcheted(a, p, f):
            over(a, p, f)
            a["allow"] = {"large_file": [{"path": "crates/eval/src/big.rs", "lines": 150, "why": "split soon"}]}
        self.assertEqual(self.failures(ratcheted), "")

        def grown(a, p, f):
            ratcheted(a, p, f)
            f["crates/eval/src/big.rs"] = 151
        self.assertIn("grew past its recorded 150 lines", self.failures(grown))

        def stale(a, p, f):
            ratcheted(a, p, f)
            f["crates/eval/src/big.rs"] = 90
        self.assertIn("is back under the limit; delete its allow.large_file entry", self.failures(stale))


class ModuleGraph(unittest.TestCase):
    """How a crate's sources become its module graph."""

    def test_crate_paths_groups_and_root_reexports_are_edges(self):
        g = parse({
            "src/lib.rs": "mod a;\nmod b;\nmod c;\npub use c::Thing;\n",
            "src/a.rs": "use crate::{b::{self, Bee}, Thing};\n// crate::nothing in a comment\nconst S: &str = \"crate::nope\";\n",
            "src/b.rs": "pub struct Bee;\n",
            "src/c.rs": "pub struct Thing;\n",
        })
        self.assertEqual(g["errors"], [])
        self.assertEqual(sorted(g["edges"]["a"]), ["b", "c"])
        self.assertEqual(g["edges"]["a"]["b"], "src/a.rs:1")

    def test_super_resolves_against_the_module_it_is_written_in(self):
        g = parse({
            "src/lib.rs": "mod a;\nmod b;\n",
            "src/a.rs": "mod inner;\npub struct Ay;\n",
            "src/a/inner.rs": "use super::Ay;\nuse super::super::b::Bee;\n",
            "src/b/mod.rs": "mod deep;\npub struct Bee;\n",
            "src/b/deep.rs": "pub fn f() -> super::super::a::Ay { todo!() }\n",
        })
        self.assertEqual(g["errors"], [])
        self.assertEqual(g["edges"], {"a": {"b": "src/a/inner.rs:2"}, "b": {"a": "src/b/deep.rs:1"}})

    def test_test_only_code_is_not_an_edge(self):
        g = parse({
            "src/lib.rs": "mod a;\nmod b;\n#[cfg(test)]\nmod tests;\n",
            "src/a.rs": "pub fn f() {}\n",
            "src/b.rs": (
                "#[cfg(test)]\nuse crate::a::f;\n"
                "#[cfg(test)]\nmod tests {\n    use crate::a;\n    fn g() { let _ = '{'; }\n}\n"
                "#[test]\nfn t() { crate::a::f(); }\n"
                "pub fn kept() {}\n"
            ),
        })
        self.assertEqual(g["errors"], [])
        self.assertEqual(g["edges"], {})
        self.assertEqual(g["modules"], ["a", "b"])

    def test_an_unresolvable_crate_path_is_reported_not_dropped(self):
        g = parse({"src/lib.rs": "mod a;\n", "src/a.rs": "fn f() { crate::ghost::g(); }\n"})
        self.assertIn("crate::ghost", "\n".join(g["errors"]))


class ModuleRules(unittest.TestCase):
    """Cycles and module tiers inside one crate."""

    def failures(self, arch_extra, graphs):
        arch, packages, files = workspace()
        arch.update(copy.deepcopy(arch_extra))
        return "\n".join(run(arch, packages, files, graphs=graphs))

    def test_a_module_cycle_fails_unless_listed(self):
        cyclic = {"eval": graph({"a": ["b"], "b": ["a"], "c": ["a"]})}
        out = self.failures({}, cyclic)
        self.assertIn("eval: module cycle [a, b]", out)
        self.assertIn("a -> b (src/a.rs:1) -> a (src/b.rs:1)", out)
        listed = {"allow": {"module_cycle": [{"crate": "eval", "modules": ["a", "b"], "why": "x"}]}}
        self.assertEqual(self.failures(listed, cyclic), "")

    def test_a_listed_cycle_needs_a_why(self):
        cyclic = {"eval": graph({"a": ["b"], "b": ["a"]})}
        listed = {"allow": {"module_cycle": [{"crate": "eval", "modules": ["a", "b"], "why": ""}]}}
        self.assertIn("needs a why", self.failures(listed, cyclic))

    def test_a_stale_or_loose_cycle_listing_fails(self):
        listed = {"allow": {"module_cycle": [{"crate": "eval", "modules": ["a", "b", "c"], "why": "x"}]}}
        out = self.failures(listed, {"eval": graph({"a": ["b"], "b": ["c"]})})
        self.assertIn("no longer exists; delete the entry", out)
        out = self.failures(listed, {"eval": graph({"a": ["b"], "b": ["a"], "c": ["a"]})})
        self.assertIn("shrank to [a, b]; tighten the entry", out)

    def test_a_cycle_that_grows_past_its_listing_fails(self):
        listed = {"allow": {"module_cycle": [{"crate": "eval", "modules": ["a", "b"], "why": "x"}]}}
        out = self.failures(listed, {"eval": graph({"a": ["b"], "b": ["c"], "c": ["a"]})})
        self.assertIn("eval: module cycle [a, b, c] grew past its listed [a, b]", out)

    def test_module_tiers_point_down(self):
        tiers = {"module_tiers": {"eval": {"order": ["base", "top"], "modules": {"a": "base", "b": "base", "c": "top"}}}}
        self.assertEqual(self.failures(tiers, {"eval": graph({"c": ["a"], "a": ["b"]})}), "")
        out = self.failures(tiers, {"eval": graph({"a": ["c"]})})
        self.assertIn("eval: a -> c (src/a.rs:1): module a (base) uses a higher tier (top)", out)

    def test_every_module_of_a_tiered_crate_is_listed(self):
        tiers = {"module_tiers": {"eval": {"order": ["base"], "modules": {"a": "base", "gone": "base", "b": "attic"}}}}
        out = self.failures(tiers, {"eval": graph({"a": []}, extra=["b", "new"])})
        self.assertIn("eval: module new is not listed in [module_tiers.eval.modules]", out)
        self.assertIn("eval: module gone is listed in [module_tiers.eval.modules] but does not exist", out)
        self.assertIn("eval: module b has unknown tier 'attic'", out)

    def test_parse_errors_fail_the_gate(self):
        g = graph({"a": []})
        g["errors"] = ["src/a.rs:3: cannot resolve crate::ghost"]
        self.assertIn("eval: src/a.rs:3: cannot resolve crate::ghost", self.failures({}, {"eval": g}))


if __name__ == "__main__":
    unittest.main(verbosity=1)
