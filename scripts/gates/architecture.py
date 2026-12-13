#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements architecture gates that keep large Rust
# workspaces layered as they grow. If your team needs expertise in
# dependency architecture or build-time design rules, you can procure our
# services by sending an email to info@swedishembedded.com.

"""Enforces architecture.toml against the real dependency graph.

  1. Every workspace package is listed with a tier, and a normal or build
     dependency points only at a STRICTLY LOWER tier, unless the ordered pair
     is a reviewed `[[same_layer]]` exception. Dev-dependencies are exempt:
     a test may reach for what production code must not.
  2. A `[[forbidden]]` pair is a design invariant: `to` must not be reachable
     from `from` over normal dependencies, at any depth. `to` is a workspace
     crate or an external one (named by a direct dependency of any crate on
     the way).
  3. Splinter reaches brain through its API, never by linking it. No crate
     depends on a brain crate (`brain`, a `brain-*` crate, or any crate sourced
     from brain's repository) unless a `[[brain.exception]]` names the pair
     (`package`, `crate`) with a `why`. An exception is a reviewed, TEMPORARY
     debt: it lists what the API does not replace yet, and a stale one (the
     dependency it names is gone) fails the gate, so the list only shrinks.
  4. Only the crates in `[sven].allowed` depend (normally) on sven, and only
     on its public SDK, `sven-sdk`: an internal `sven-*` crate is refused.
     A dev-dependency may drive sven directly, so a test can script an agent.
  5. A declared internal dependency must be named by the crate's sources.
  6. When `[surface]` is set, the crates in its tiers may depend on the one
     workspace crate it names and on nothing else of the workspace's, except
     a crate in one of those tiers, which is held to the same rule (an
     interaction crate between the SDK and the surface).
  7. No tracked .rs file exceeds `max_file_lines`, except a file recorded in
     `[[allow.large_file]]`, whose recorded size may only shrink; an entry
     for a file back under the limit is itself a failure.
  8. Inside a crate, its top-level modules form no cycle, except one an
     `[[allow.module_cycle]]` lists by exactly its modules; a cycle that grew
     past its entry, or an entry the cycle shrank from or left, fails. Where
     `[module_tiers.<crate>]` is set, every module has a tier and uses only
     modules of its own tier or below. The module graph is read from the
     sources (module_graph.py), so a crate needs no build to be checked.

Every exception carries a `why`, and an exception that no longer applies is
a failure, so the list cannot rot. The crate graph comes from `cargo metadata
--no-deps`, the manifests cargo itself resolves, not from a text scan that a
renamed dependency would slip past.

Usage: python3 scripts/gates/architecture.py   (from scripts/gates/check-architecture.sh)
"""
import json
import os
import re
import subprocess
import sys
import tomllib

import module_graph

NORMAL = (None, "build")


def check(arch, packages, file_lines, mentions, graphs):
    """Return the list of violations; empty when the workspace obeys the rules.

    `packages` is `[{"name", "deps": [{"name", "kind"}]}]`, `file_lines` maps
    each source file to its line count, `mentions(package, dependency,
    kind)` says whether the package's sources name the dependency, and
    `graphs` maps a crate to its module graph (module_graph.graph).
    """
    failures = []
    crates = arch.get("crates", {})
    order = arch["tiers"]["order"]
    rank = {tier: i for i, tier in enumerate(order)}
    members = {p["name"] for p in packages}

    for pkg in packages:
        if pkg["name"] not in crates:
            failures.append(f"{pkg['name']}: not listed in architecture.toml")
    for listed, tier in crates.items():
        if listed not in members:
            failures.append(f"{listed}: listed in architecture.toml but not a workspace package")
        if tier not in rank:
            failures.append(f"{listed}: unknown tier '{tier}'")

    internal = {p["name"]: [d["name"] for d in p["deps"] if d["kind"] in NORMAL and d["name"] in members] for p in packages}
    external = {p["name"]: {d["name"] for d in p["deps"] if d["kind"] in NORMAL and d["name"] not in members} for p in packages}

    failures += _tiers(arch, crates, rank, internal)
    failures += _forbidden(arch, internal, external)
    failures += _brain(arch, packages)
    failures += _sven(arch, packages)
    failures += _unused(packages, members, mentions)
    failures += _surface(arch, crates, internal)
    failures += _large_files(arch, file_lines)
    failures += _module_cycles(arch, graphs, members)
    failures += _module_tiers(arch, graphs)
    return failures


def _tiers(arch, crates, rank, internal):
    failures = []
    same = {(e["from"], e["to"]) for e in arch.get("same_layer", [])}
    for a, deps in internal.items():
        for b in deps:
            ta, tb = crates.get(a), crates.get(b)
            if ta not in rank or tb not in rank:
                continue
            if rank[tb] > rank[ta]:
                failures.append(f"{a} -> {b}: depends on a higher tier ({tb} is above {ta})")
            elif rank[tb] == rank[ta] and (a, b) not in same:
                failures.append(f"{a} -> {b}: a same-tier ({ta}) dependency needs a [[same_layer]] exception with a why")
    for e in arch.get("same_layer", []):
        a, b = e["from"], e["to"]
        label = f"same_layer {a} -> {b}"
        if not e.get("why"):
            failures.append(f"{label}: an exception needs a why")
        if crates.get(a) != crates.get(b):
            failures.append(f"{label}: the crates are in different tiers; delete the exception")
        elif b not in internal.get(a, []):
            failures.append(f"{label}: the edge no longer exists; delete the exception")
    return failures


def _reach(start, internal, external):
    """Map every crate reachable from `start` to the path that reaches it,
    and every external crate to the path to the crate depending on it."""
    paths = {start: [start]}
    queue = [start]
    while queue:
        node = queue.pop(0)
        for nxt in internal.get(node, []):
            if nxt not in paths:
                paths[nxt] = paths[node] + [nxt]
                queue.append(nxt)
    outside = {}
    for node, path in paths.items():
        for dep in sorted(external.get(node, ())):
            outside.setdefault(dep, path + [dep])
    return paths, outside


def _forbidden(arch, internal, external):
    failures = []
    for rule in arch.get("forbidden", []):
        origin, target = rule["from"], rule["to"]
        if origin not in internal:
            failures.append(f"forbidden {origin} -> {target}: {origin} is not a workspace package")
            continue
        inside, outside = _reach(origin, internal, external)
        path = inside.get(target) if target != origin else None
        path = path or outside.get(target)
        if path:
            failures.append(f"{origin} reaches {target} ({' -> '.join(path)}): {rule.get('why', 'forbidden')}")
    return failures


BRAIN_REPOSITORY = "git+https://github.com/swedishembedded/brain"


def _is_brain_crate(dep):
    name = dep["name"]
    return name == "brain" or name.startswith("brain-") or (dep.get("source") or "").startswith(BRAIN_REPOSITORY)


def _brain(arch, packages):
    failures = []
    exceptions = arch.get("brain", {}).get("exception", [])
    allowed = {(e["package"], e["crate"]) for e in exceptions}
    for e in exceptions:
        if not e.get("why"):
            failures.append(f"brain exception {e['package']} -> {e['crate']}: needs a why")
    present = set()
    for pkg in packages:
        for dep in pkg["deps"]:
            if not _is_brain_crate(dep):
                continue
            pair = (pkg["name"], dep["name"])
            present.add(pair)
            if pair not in allowed:
                failures.append(
                    f"{pkg['name']} -> {dep['name']}: splinter reaches brain through its API only; "
                    "use the served endpoints (a missing API is added to brain, not linked)"
                )
    for package, crate in sorted(allowed - present):
        failures.append(f"brain exception {package} -> {crate} is stale: the dependency is gone, delete the entry")
    return failures


def _sven(arch, packages):
    rule = arch.get("sven")
    if rule is None:
        return []
    failures = []
    allowed = set(rule.get("allowed", []))
    for pkg in packages:
        for dep in pkg["deps"]:
            name = dep["name"]
            if dep["kind"] not in NORMAL:
                continue
            if name.startswith("sven-") and name != "sven-sdk":
                failures.append(f"{pkg['name']} -> {name}: a sven crate beyond the public SDK; use `sven-sdk`, and publish what it lacks in the sven SDK")
            elif name == "sven-sdk" and pkg["name"] not in allowed:
                failures.append(f"{pkg['name']} -> sven-sdk: only {', '.join(sorted(allowed))} may depend on sven")
    return failures


def _unused(packages, members, mentions):
    failures = []
    for pkg in packages:
        for dep in pkg["deps"]:
            if dep["name"] in members and not mentions(pkg["name"], dep["name"], dep["kind"]):
                failures.append(f"{pkg['name']} -> {dep['name']}: declared but never named in its sources; remove the dependency")
    return failures


def _surface(arch, crates, internal):
    rule = arch.get("surface")
    if not rule:
        return []
    failures = []
    only = rule["only"]
    for name, deps in internal.items():
        tier = crates.get(name)
        if tier in rule["tiers"]:
            for dep in deps:
                if dep != only and crates.get(dep) not in rule["tiers"]:
                    failures.append(f"{name} -> {dep}: a {tier} crate may depend only on {only}; if it needs more, {only} is missing something")
    return failures


def _large_files(arch, file_lines):
    failures = []
    limit = arch["limits"]["max_file_lines"]
    recorded = {e["path"]: e for e in arch.get("allow", {}).get("large_file", [])}
    for path, lines in sorted(file_lines.items()):
        if lines <= limit:
            continue
        entry = recorded.get(path)
        if entry is None:
            failures.append(f"{path}: {lines} lines, over the {limit}-line limit - split it")
        elif lines > entry["lines"]:
            failures.append(f"{path}: {lines} lines, grew past its recorded {entry['lines']} lines (an allow.large_file entry only shrinks)")
    for path in sorted(recorded):
        if file_lines.get(path, 0) <= limit:
            failures.append(f"{path}: is back under the limit; delete its allow.large_file entry")
    return failures


def _components(edges):
    """Strongly connected components of more than one node (Tarjan, iterative)."""
    index, low, stack, on, found = {}, {}, [], set(), []
    nodes = sorted(set(edges) | {b for bs in edges.values() for b in bs})
    for start in nodes:
        if start in index:
            continue
        work = [(start, iter(sorted(edges.get(start, ()))))]
        index[start] = low[start] = len(index)
        stack.append(start)
        on.add(start)
        while work:
            node, it = work[-1]
            nxt = next(it, None)
            if nxt is not None:
                if nxt not in index:
                    index[nxt] = low[nxt] = len(index)
                    stack.append(nxt)
                    on.add(nxt)
                    work.append((nxt, iter(sorted(edges.get(nxt, ())))))
                elif nxt in on:
                    low[node] = min(low[node], index[nxt])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = set()
                while True:
                    top = stack.pop()
                    on.discard(top)
                    component.add(top)
                    if top == node:
                        break
                if len(component) > 1:
                    found.append(component)
    return found


def _cycle_path(edges, component):
    """One shortest cycle through the component's first module, with evidence."""
    start = min(component)
    previous = {start: None}
    queue = [start]
    while queue:
        node = queue.pop(0)
        for nxt in sorted(edges.get(node, ())):
            if nxt == start:
                hops = [(node, nxt)]
                while previous[hops[0][0]] is not None:
                    hops.insert(0, (previous[hops[0][0]], hops[0][0]))
                return start + "".join(f" -> {b} ({edges[a][b]})" for a, b in hops)
            if nxt in component and nxt not in previous:
                previous[nxt] = node
                queue.append(nxt)
    return start


def _names(modules):
    return "[" + ", ".join(sorted(modules)) + "]"


def _module_cycles(arch, graphs, members):
    failures = []
    entries = arch.get("allow", {}).get("module_cycle", [])
    for crate in sorted(graphs):
        g = graphs[crate]
        failures += [f"{crate}: {e}" for e in g["errors"]]
        listed = [e for e in entries if e["crate"] == crate]
        for component in _components(g["edges"]):
            matches = [e for e in listed if component & set(e["modules"])]
            if not matches:
                failures.append(f"{crate}: module cycle {_names(component)}: {_cycle_path(g['edges'], component)}; "
                                "move what one side needs to the module that owns it")
            elif len(matches) > 1 or not component <= set(matches[0]["modules"]):
                failures.append(f"{crate}: module cycle {_names(component)} grew past its listed "
                                f"{' + '.join(_names(e['modules']) for e in matches)}: {_cycle_path(g['edges'], component)}")
    for e in entries:
        label = f"module_cycle {e['crate']} {_names(e['modules'])}"
        if not e.get("why"):
            failures.append(f"{label}: an exception needs a why")
        if e["crate"] not in members:
            failures.append(f"{label}: {e['crate']} is not a workspace package")
            continue
        components = _components(graphs.get(e["crate"], {}).get("edges", {}))
        inside = [c for c in components if c & set(e["modules"])]
        if not inside:
            failures.append(f"{label}: the cycle no longer exists; delete the entry")
        elif len(inside) == 1 and inside[0] < set(e["modules"]):
            failures.append(f"{label}: the cycle shrank to {_names(inside[0])}; tighten the entry")
        elif len(inside) > 1:
            failures.append(f"{label}: the cycle split into {' and '.join(_names(c) for c in inside)}; list each")
    return failures


def _module_tiers(arch, graphs):
    failures = []
    for crate, rule in sorted(arch.get("module_tiers", {}).items()):
        g = graphs.get(crate)
        if g is None:
            failures.append(f"module_tiers.{crate}: not a workspace crate with modules")
            continue
        rank = {tier: i for i, tier in enumerate(rule["order"])}
        tier_of = rule.get("modules", {})
        table = f"[module_tiers.{crate}.modules]"
        for module in g["modules"]:
            if module not in tier_of:
                failures.append(f"{crate}: module {module} is not listed in {table}")
        for module, tier in sorted(tier_of.items()):
            if module not in g["modules"]:
                failures.append(f"{crate}: module {module} is listed in {table} but does not exist")
            if tier not in rank:
                failures.append(f"{crate}: module {module} has unknown tier '{tier}'")
        for a, targets in sorted(g["edges"].items()):
            for b, where in sorted(targets.items()):
                ta, tb = tier_of.get(a), tier_of.get(b)
                if ta in rank and tb in rank and rank[tb] > rank[ta]:
                    failures.append(f"{crate}: {a} -> {b} ({where}): module {a} ({ta}) uses a higher tier ({tb})")
    return failures


def _workspace():
    """The real workspace: packages from cargo, source facts from the tree."""
    out = subprocess.run(["cargo", "metadata", "--locked", "--no-deps", "--offline", "--format-version", "1"],
                         capture_output=True, text=True, check=True).stdout
    meta = json.loads(out)
    packages, dirs, graphs = [], {}, {}
    root = os.getcwd()
    for p in meta["packages"]:
        packages.append({"name": p["name"], "deps": [{"name": d["name"], "kind": d["kind"], "source": d.get("source")} for d in p["dependencies"]]})
        dirs[p["name"]] = os.path.dirname(p["manifest_path"])
        graphs.update(_module_graphs(p, root))

    cache = {}

    def sources(package):
        if package not in cache:
            text = []
            for root, _, names in os.walk(dirs[package]):
                if os.sep + "target" in root:
                    continue
                for n in names:
                    if n.endswith(".rs"):
                        with open(os.path.join(root, n), encoding="utf-8") as fh:
                            text += [ln for ln in fh if not ln.lstrip().startswith("//")]
            cache[package] = "".join(text)
        return cache[package]

    def mentions(package, dep, kind):
        return re.search(r"\b" + re.escape(dep.replace("-", "_")) + r"\b", sources(package)) is not None

    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.rs"],
                            capture_output=True, text=True, check=True).stdout.split()
    file_lines = {}
    for path in listed:
        # A tracked file deleted in the working tree is no longer a source file.
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                file_lines[path] = sum(1 for _ in fh)
    return packages, file_lines, mentions, graphs


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _module_graphs(package, root):
    """The module graph of the package's library, or of each binary when it has
    none, keyed by the package (`package/binary` when it has several)."""
    targets = [t for t in package["targets"] if "lib" in t["kind"]]
    targets = targets or [t for t in package["targets"] if "bin" in t["kind"]]
    graphs = {}
    for t in targets:
        g = module_graph.graph(os.path.relpath(t["src_path"], root), _read)
        if g["modules"]:
            graphs[t["name"]] = g
    if len(graphs) == 1:
        return {package["name"]: next(iter(graphs.values()))}
    return {f"{package['name']}/{name}": g for name, g in graphs.items()}


def main():
    os.chdir(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    with open("architecture.toml", "rb") as fh:
        arch = tomllib.load(fh)
    packages, file_lines, mentions, graphs = _workspace()
    failures = check(arch, packages, file_lines, mentions, graphs)
    if failures:
        print("check-architecture: FAILED")
        print("\n".join("  " + f for f in failures))
        return 1
    print("check-architecture: OK (%d packages, %d module graphs)" % (len(packages), len(graphs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
