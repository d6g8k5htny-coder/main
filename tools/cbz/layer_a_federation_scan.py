#!/usr/bin/env python3
"""Compose the dynamic pin graph with exact-revision Layer A source scans.

This is a bounded G1 component, not a final G1 or CBZ gate. It verifies the
published twelve-repository vector against local Git objects, discovers the
active child graph with ``tools/cbz_drift/crawl.py``, and scans every Lean blob
at the selected commits using ``tools/cbz/layer_a_scan.py``. Gitlinks are
never ignored: each must resolve through the discovered graph to a vector
repository at the identical commit. The report preserves topology findings,
scanner findings, and exact commit/tree identities.

It does not perform semantic mathematical review, elaborate Lean, certify
kernel execution, authenticate remote absence, or replace G0--G11.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


SCHEMA = "cbz.federation-vector.v1"
TOOL_REL = "tools/cbz/layer_a_federation_scan.py"
SCANNER_REL = "tools/cbz/layer_a_scan.py"
CRAWLER_REL = "tools/cbz_drift/crawl.py"
FULL_SHA = re.compile(r"[0-9a-f]{40}\Z")


class GateError(Exception):
    pass


def _clean_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GIT_", "PYTHON"))}
    env.update({
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
    })
    return env


def _git(repo: Path, *args: str, check: bool = True) -> bytes:
    p = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), *args],
        env=_clean_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if check and p.returncode:
        raise GateError("git %s failed in %s: %s" % (
            " ".join(args), repo, p.stderr.decode("utf-8", "replace").strip()[-500:]))
    return p.stdout


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON object key: %r" % key)
        out[key] = value
    return out


def _read_vector(path: Path) -> tuple[dict[str, str], str]:
    if path.is_symlink() or not path.is_file():
        raise GateError("vector must be an existing regular, non-symlink file")
    try:
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError) as exc:
        raise GateError("vector is unreadable or invalid JSON: %s" % exc) from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise GateError("unsupported federation vector schema")
    repos = doc.get("repositories")
    if not isinstance(repos, dict) or len(repos) != 12:
        raise GateError("final vector must name exactly twelve repositories")
    if any(not isinstance(k, str) or re.fullmatch(r"[A-Za-z0-9._-]+", k) is None
           or k in (".", "..") for k in repos):
        raise GateError("vector repository keys must be single path components")
    if len({k.casefold() for k in repos}) != len(repos):
        raise GateError("vector repository keys collide case-insensitively")
    if any(not isinstance(v, str) or FULL_SHA.fullmatch(v) is None for v in repos.values()):
        raise GateError("every vector entry must be a full lowercase 40-hex commit")
    if sum(k.casefold() == "main" for k in repos) != 1:
        raise GateError("vector must contain exactly one main repository")
    return repos, _sha(raw)


def _resolve_modules(workspace: Path):
    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))
    from tools.cbz import layer_a_scan
    from tools.cbz_drift import crawl
    return layer_a_scan, crawl


def _root_repositories(root: Path, vector: dict[str, str], crawler) -> dict[str, Path]:
    if root.is_symlink() or not root.is_dir():
        raise GateError("federation root must be an existing non-symlink directory")
    expected_names = {x.casefold(): x for x in vector}
    found: dict[str, Path] = {}
    for alias in vector:
        path = root / alias
        if path.is_symlink() or not path.is_dir():
            raise GateError("missing or unsafe repository directory: %s" % alias)
        top = _git(path, "rev-parse", "--show-toplevel").decode().strip()
        if Path(top).resolve() != path.resolve():
            raise GateError("repository must be a direct sibling clone: %s" % alias)
        origin = _git(path, "remote", "get-url", "origin").decode("utf-8", "strict").strip()
        try:
            key = crawler.repo_key(origin)
        except Exception as exc:
            raise GateError("cannot resolve origin for %s: %s" % (alias, exc)) from exc
        if key.split("/")[-1].casefold() != alias.casefold():
            raise GateError("origin %s does not identify vector key %s" % (key, alias))
        if key in found:
            raise GateError("two vector repositories resolve to %s" % key)
        found[key] = path
        head = _git(path, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
        if head != vector[alias]:
            raise GateError("%s HEAD %s differs from vector %s" % (alias, head, vector[alias]))
        _git(path, "cat-file", "-e", vector[alias] + "^{commit}")
    extras = [p.name for p in root.iterdir() if p.name.casefold() not in expected_names]
    if extras:
        raise GateError("unlisted entries in federation root: %s" % ", ".join(sorted(extras)))
    return found


def _tree(repo: Path, revision: str):
    raw = _git(repo, "ls-tree", "-r", "-z", "--full-tree", revision)
    out = []
    for rec in raw.split(b"\0"):
        if not rec:
            continue
        try:
            meta, path = rec.split(b"\t", 1)
            mode, typ, oid = meta.split()
            path = path.decode("utf-8", "strict")
        except (ValueError, UnicodeError) as exc:
            raise GateError("malformed Git tree entry") from exc
        out.append((mode.decode(), typ.decode(), oid.decode(), path))
    return out


def _blob(repo: Path, oid: str) -> bytes:
    return _git(repo, "cat-file", "blob", oid)


def _scan_repo(alias: str, repo: Path, revision: str, full_key: str,
               vector_full: dict[str, str], graph_edges: set[tuple[str, str]], scanner):
    tree = _tree(repo, revision)
    findings, scanned, links, tree_files = [], 0, [], 0
    for mode, typ, oid, path in tree:
        if typ == "commit":
            targets = [child for parent, child in graph_edges if parent == full_key
                       and child.split("/")[-1].casefold() in vector_full]
            matches = [child for child in targets
                       if vector_full[child.split("/")[-1].casefold()] == oid]
            if len(set(matches)) != 1:
                raise GateError("gitlink %s:%s (%s) does not resolve uniquely to an exact vector child" % (
                    alias, path, oid))
            links.append({"path": path, "commit": oid, "child": matches[0]})
            continue
        if typ != "blob" or not path.endswith(".lean"):
            continue
        tree_files += 1
        if mode not in ("100644", "100755"):
            raise GateError("Lean path is not a regular Git blob: %s:%s" % (alias, path))
        data = _blob(repo, oid)
        try:
            source = data.decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            raise GateError("Lean blob is not UTF-8: %s:%s" % (alias, path)) from exc
        findings.extend(scanner.scan_text(source, path, blob=oid, context_path=path))
        scanned += 1
    return {"repository": alias, "repository_key": full_key, "commit": revision,
            "tree": _git(repo, "rev-parse", revision + "^{tree}").decode().strip(),
            "lean_blobs": scanned, "lean_tree_entries": tree_files,
            "gitlinks": links, "findings": findings}


def _verify_tool_binding(main_repo: Path, main_rev: str, workspace: Path):
    for rel in (TOOL_REL, SCANNER_REL, CRAWLER_REL):
        source = (workspace / rel).read_bytes()
        object_bytes = _git(main_repo, "cat-file", "blob", "%s:%s" % (main_rev, rel))
        if source != object_bytes:
            raise GateError("executed tool source differs from selected Main object: %s" % rel)
    return {rel: _sha((workspace / rel).read_bytes())
            for rel in (TOOL_REL, SCANNER_REL, CRAWLER_REL)}


def run(root: Path, vector_path: Path, seed: str, output: Path,
        *, check_tool_binding: bool = True) -> dict:
    started = time.time()
    output = output.absolute()
    root = root.absolute()
    vector_path = vector_path.absolute()
    if output.exists() or output.is_symlink():
        raise GateError("output must be a new, nonexistent path; preserve previous attempts")
    resolved_root = root.resolve()
    resolved_parent = output.parent.resolve()
    if resolved_parent == resolved_root or resolved_root in resolved_parent.parents:
        raise GateError("evidence output must be outside every selected source repository")
    vector_resolved = vector_path.resolve()
    if vector_resolved == resolved_root or resolved_root in vector_resolved.parents:
        raise GateError("vector must be external to all selected source repositories")
    repos, vector_sha = _read_vector(vector_path)
    workspace = Path(__file__).resolve().parents[2]
    scanner, crawler = _resolve_modules(workspace)
    roots = _root_repositories(root, repos, crawler)
    aliases = {key.split("/")[-1].casefold(): alias for key, path in roots.items()
               for alias in repos if path == root / alias}
    if len(aliases) != 12:
        raise GateError("repository origins do not resolve to twelve unique vector identities")
    seed_key = crawler.repo_key(seed)
    seed_alias = seed_key.split("/")[-1].casefold()
    if seed_alias not in aliases or roots.get(seed_key) is None:
        raise GateError("seed is not one of the exact vector repositories")
    if check_tool_binding:
        main_alias = next(k for k in repos if k.casefold() == "main")
        tool_hashes = _verify_tool_binding(roots[crawler.repo_key(
            _git(root / main_alias, "remote", "get-url", "origin").decode().strip())],
            repos[main_alias], workspace)
    else:
        tool_hashes = {rel: _sha((workspace / rel).read_bytes())
                       for rel in (TOOL_REL, SCANNER_REL, CRAWLER_REL)}
    graph = crawler.run(seed_key, [str(root)], at="pins", seed_ref=repos[aliases[seed_alias]])
    graph_repos = {x["repository"]: x for x in graph["repositories"]}
    blocks = []
    for key, row in sorted(graph_repos.items()):
        alias = key.split("/")[-1].casefold()
        if alias not in aliases:
            blocks.append("discovered repository is absent from final vector: " + key)
            continue
        name = aliases[alias]
        if not row.get("resolved") or row.get("ref") != repos[name]:
            blocks.append("discovered repository does not resolve at its exact vector commit: " + key)
    for full_key in roots:
        if full_key not in graph_repos:
            blocks.append("vector repository is not reachable from the dynamic seed graph: " + full_key)
    if graph.get("blocking"):
        blocks.append("dynamic topology crawler reported %d blocking findings" % graph["blocking"])
    edges = {(e["from"], e["to"]) for e in graph["edges"]}
    scans = []
    for full_key, repo in sorted(roots.items()):
        alias = aliases[full_key.split("/")[-1].casefold()]
        try:
            scans.append(_scan_repo(alias, repo, repos[alias], full_key,
                                    {a.casefold(): repos[a] for a in repos}, edges, scanner))
        except GateError as exc:
            blocks.append(str(exc))
    all_findings = [f for s in scans for f in s["findings"]]
    failing = [f for f in all_findings if f["severity"] in ("violation", "error")]
    review = [f for f in all_findings if f["severity"] == "review"]
    if failing:
        blocks.append("Layer A scanner found %d violation/error findings" % len(failing))
    status = "BLOCKED" if blocks else "COMPONENT_COMPLETE_REVIEW_REQUIRED"
    report = {
        "schema": "cbz.layer-a-federation-scan.v1",
        "status": status,
        "gate_binding": "G1_COMPONENT_ONLY",
        "scientific_effect": "NONE",
        "final_g0_g11": "NOT_CLAIMED",
        "semantic_mathematical_review": "NOT_PERFORMED",
        "review_findings_require_adjudication": len(review),
        "started_unix": started,
        "completed_unix": time.time(),
        "vector": {"path_sha256": vector_sha,
                   "repositories": dict(sorted(repos.items()))},
        "tools": tool_hashes,
        "dynamic_graph": graph,
        "scans": scans,
        "blocks": blocks,
        "summary": {"repositories": len(scans),
                    "lean_blobs": sum(s["lean_blobs"] for s in scans),
                    "gitlinks": sum(len(s["gitlinks"]) for s in scans),
                    "findings": len(all_findings),
                    "violations_or_errors": len(failing),
                    "review_findings": len(review)},
    }
    if check_tool_binding:
        _verify_tool_binding(roots[next(k for k in roots if k.split("/")[-1].casefold() == "main")],
                             repos[next(k for k in repos if k.casefold() == "main")], workspace)
    if _sha(vector_path.read_bytes()) != vector_sha:
        raise GateError("vector bytes changed during execution")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    except FileExistsError as exc:
        raise GateError("output appeared during execution; refusing to overwrite") from exc
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path, help="parent containing the twelve exact sibling clones")
    ap.add_argument("--vector", required=True, type=Path, help="published cbz.federation-vector.v1 JSON")
    ap.add_argument("--seed", required=True, help="dynamic topology seed as owner/repository")
    ap.add_argument("--json", required=True, type=Path, help="new external report path; existing paths are rejected")
    args = ap.parse_args(argv)
    try:
        report = run(args.root, args.vector, args.seed, args.json)
    except (GateError, OSError, UnicodeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print("layer_a_federation_scan: BLOCK: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps({"status": report["status"], "gate_binding": report["gate_binding"],
                      "summary": report["summary"], "report": str(args.json.absolute())},
                     sort_keys=True))
    return 1 if report["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    sys.exit(main())
