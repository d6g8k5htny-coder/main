#!/usr/bin/env python3
"""Adverse source-mutation controls for the G1 composition tests.

Each false control removes one security/coverage condition and must be rejected
by its independently named test. A whitespace-only rewrite is the truth-
preserving control and must survive the full suite. Assertion failures, mutant
survivors, and invalid executions are reported as different outcomes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
TOOL_REL = "tools/cbz/layer_a_federation_scan.py"
SCANNER_REL = "tools/cbz/layer_a_scan.py"
CRAWLER_REL = "tools/cbz_drift/crawl.py"
DECLS_REL = "tools/cbz_drift/lean_decls.py"
TEST_NAME = "tests.test_cbz_layer_a_federation_scan.CompositionTests."

FALSE_CONTROLS = [
    ("vector count disabled", "if not isinstance(repos, dict) or len(repos) != 12:",
     "if not isinstance(repos, dict) or False:", "test_vector_must_have_exactly_twelve_full_commit_entries"),
    ("duplicate JSON keys accepted", "json.loads(raw.decode(\"utf-8\", \"strict\"), object_pairs_hook=_unique_object)",
     "json.loads(raw.decode(\"utf-8\", \"strict\"))", "test_duplicate_vector_keys_are_rejected"),
    ("exact HEAD binding disabled", "if head != vector[alias]:", "if False:",
     "test_vector_head_mismatch_fails_before_any_scan"),
    ("topology BLOCK dropped", "if graph.get(\"blocking\"):", "if False:",
     "test_dynamic_crawler_block_is_preserved"),
    ("Layer A findings dropped", "findings.extend(scanner.scan_text(source, path, blob=oid, context_path=path))",
     "findings.extend([])", "test_layer_a_violation_in_reached_child_is_not_hidden_by_gitlink"),
    ("executed source binding disabled", "if source != object_bytes:", "if False:",
     "test_main_tool_blobs_must_match_executed_source"),
    ("external evidence boundary disabled",
     "if resolved_parent == resolved_root or resolved_root in resolved_parent.parents:",
     "if False:", "test_evidence_cannot_be_written_inside_federation_root"),
    ("internal vector accepted", "if vector_resolved == resolved_root or resolved_root in vector_resolved.parents:",
     "if False:", "test_vector_must_be_external_to_federation"),
]


def run_test(tool_path: Path, method: str | None, optimized: bool) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["CBZ_LAYER_A_FEDERATION_SCAN"] = str(tool_path)
    cmd = [sys.executable, "-B", "-S"]
    if optimized:
        cmd.append("-O")
    cmd.extend(["-m", "unittest", "-v"])
    if method is None:
        cmd.append("tests.test_cbz_layer_a_federation_scan")
    else:
        cmd.append(TEST_NAME + method)
    return subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=90)


def source_mirror(base: Path, tool_bytes: bytes) -> Path:
    work = base / "source"
    for rel in (TOOL_REL, SCANNER_REL, CRAWLER_REL, DECLS_REL):
        dst = work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = ROOT / rel
        dst.write_bytes(tool_bytes if rel == TOOL_REL else src.read_bytes())
    return work / TOOL_REL


def main() -> int:
    optimized = bool(sys.flags.optimize)
    original = (ROOT / TOOL_REL).read_bytes()
    results = []
    with tempfile.TemporaryDirectory(prefix="cbz-g1-mutants-") as td:
        base = Path(td)
        # A semantics-preserving whitespace edit must survive every test.
        truth = original.replace(b"SCHEMA = \"cbz.federation-vector.v1\"",
                                 b"SCHEMA = (\"cbz.federation-vector.v1\")", 1)
        if truth == original:
            raise SystemExit("truth-preserving control did not match exactly one source anchor")
        truth_tool = source_mirror(base / "truth", truth)
        run = run_test(truth_tool, None, optimized)
        results.append({"mutation": "parentheses preserve vector schema constant",
                        "class": "TRUTH_PRESERVING", "exit": run.returncode,
                        "expected": "suite passes", "passed": run.returncode == 0,
                        "output_tail": run.stdout[-900:] if run.returncode else None})
        for index, (name, before, after, test) in enumerate(FALSE_CONTROLS):
            src = original.decode("utf-8")
            if src.count(before) != 1:
                results.append({"mutation": name, "class": "INVALID_EXECUTION",
                                "passed": False, "reason": "expected source anchor count is not one"})
                continue
            mutant = src.replace(before, after, 1).encode("utf-8")
            mutant_tool = source_mirror(base / ("false-%02d" % index), mutant)
            run = run_test(mutant_tool, test, optimized)
            output = run.stdout
            failed = re.search(r"FAILED \(failures=(\d+)(?:, errors=(\d+))?\)", output)
            failure_only = bool(failed and int(failed.group(1)) > 0
                                and int(failed.group(2) or 0) == 0)
            survives = run.returncode == 0
            invalid = run.returncode not in (0, 1) or ("ERROR:" in output) or (run.returncode == 1 and not failed)
            results.append({"mutation": name,
                            "class": "INVALID_EXECUTION" if invalid else
                                     "SURVIVED" if survives else "REFUTED_BY_FALSE_CONTROL",
                            "exit": run.returncode, "assertion_failure_only": failure_only,
                            "expected": "designated test assertion fails",
                            "passed": failure_only and not invalid,
                            "output_tail": output[-900:] if not failure_only else None})
    counts = {key: sum(r["class"] == key for r in results)
              for key in ("TRUTH_PRESERVING", "REFUTED_BY_FALSE_CONTROL", "SURVIVED", "INVALID_EXECUTION")}
    report = {"schema": "cbz.layer-a-federation-scan-selftest.v1",
              "mode": "optimized" if optimized else "normal",
              "counts": counts, "results": results,
              "selftest_source_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()}
    print(json.dumps(report, sort_keys=True))
    passed = (len(results) == 1 + len(FALSE_CONTROLS)
              and counts["TRUTH_PRESERVING"] == 1
              and counts["REFUTED_BY_FALSE_CONTROL"] == len(FALSE_CONTROLS)
              and counts["SURVIVED"] == 0 and counts["INVALID_EXECUTION"] == 0
              and all(x["passed"] for x in results))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
