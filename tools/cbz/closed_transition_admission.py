"""Fail-closed evidence completeness check for one proposed CLOSED transition.

This offline component never changes a register state and cannot authenticate a
remote workflow artifact. Its only positive result means that supplied evidence
is internally consistent and ready for independent review.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REPOSITORY = re.compile(r"^[^/\s]+/[^/\s]+$")
STATUSES = {"PASS", "CORROBORATED"}
APPROVED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


class AdmissionError(ValueError):
    """Evidence is missing, malformed, inconsistent, or outside supported scope."""


def _reject_constant(value):
    raise AdmissionError("non-finite JSON number is unsupported: " + value)


def _pairs_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AdmissionError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _parse_json_bytes(data: bytes, label: str):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_pairs_no_duplicates,
                          parse_constant=_reject_constant)
    except AdmissionError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise AdmissionError(f"cannot parse strict UTF-8 JSON {label}: {exc}") from exc


def load_json(path: Path):
    try:
        return _parse_json_bytes(path.read_bytes(), str(path))
    except AdmissionError:
        raise
    except OSError as exc:
        raise AdmissionError(f"cannot read strict UTF-8 JSON {path}: {exc}") from exc


def _require(ok, message):
    if not ok:
        raise AdmissionError(message)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relative(value, label):
    _require(isinstance(value, str) and value and "\\" not in value, f"{label} path is missing or unsafe")
    path = PurePosixPath(value)
    _require(not path.is_absolute() and value == str(path) and "." not in path.parts and ".." not in path.parts,
             f"{label} path is not a normalized safe relative path")
    return path


def _resolve_no_symlink(root: Path, relative: str, label: str) -> Path:
    rel = _safe_relative(relative, label)
    current = root
    for part in rel.parts:
        current = current / part
        _require(not current.is_symlink(), f"{label} path traverses a symlink")
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise AdmissionError(f"{label} path is missing or escapes its root") from exc
    _require(resolved.is_file(), f"{label} path is not a regular file")
    return resolved


def _git_env():
    # Do not let an ambient index, worktree, object directory or replacement
    # object redirect the identity checks away from the supplied repository.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0")
    return env


def _git(root: Path, *args) -> str:
    try:
        result = subprocess.run(["git", "-C", str(root), *args], check=True, text=True,
                                capture_output=True, timeout=15, env=_git_env())
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AdmissionError(f"git identity check failed: {exc}") from exc
    return result.stdout.strip()


def _git_blob(root: Path, commit: str, relative: str, label: str) -> bytes:
    path = _safe_relative(relative, label)
    try:
        result = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{path.as_posix()}"],
                                check=True, capture_output=True, timeout=15, env=_git_env())
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AdmissionError(f"{label} is absent from the candidate Git tree: {relative}") from exc
    return result.stdout


def _exact_keys(value, expected, label):
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(value) == set(expected), f"{label} has missing or unknown fields")


def _hash_binding(root: Path, value, label):
    _exact_keys(value, {"path", "sha256"}, label)
    _safe_relative(value["path"], label)
    _require(isinstance(value["sha256"], str) and HEX64.fullmatch(value["sha256"]),
             f"{label} SHA-256 is malformed")
    return value


def _check_g12(report, manifest_sha, manifest, source_path, source_sha, target, root, candidate):
    _require(isinstance(report, dict), "G12 report must be an object")
    _require(report.get("manifest_sha256") == manifest_sha, "G12 report binds a different manifest")
    module_hashes = report.get("module_sha256")
    _require(isinstance(module_hashes, dict) and module_hashes.get(source_path) == source_sha,
             "G12 report lacks the exact theorem source hash")
    manifest_files = manifest.get("files", {})
    _require(module_hashes and all(isinstance(path, str) and manifest_files.get(path) == digest
                                   and isinstance(digest, str) and HEX64.fullmatch(digest)
                                   for path, digest in module_hashes.items()),
             "G12 report includes source hashes not bound by the formal manifest")
    declared_modules = manifest.get("source_modules")
    _require(isinstance(declared_modules, list) and declared_modules
             and all(isinstance(path, str) for path in declared_modules)
             and len(set(declared_modules)) == len(declared_modules)
             and set(module_hashes) == set(declared_modules),
             "G12 source-module coverage differs from the complete formal manifest")
    for path in declared_modules:
        _safe_relative(path, "G12 source module")
        digest = module_hashes.get(path)
        _require(isinstance(digest, str) and HEX64.fullmatch(digest)
                 and manifest_files.get(path) == digest,
                 "G12 source-module hash differs from the formal manifest: " + path)
        committed_bytes = _git_blob(root, candidate, path, "G12 source module")
        _require(_digest(committed_bytes) == digest,
                 "G12 source-module hash differs from the candidate Git blob: " + path)
        working_path = _resolve_no_symlink(root, path, "G12 source module")
        _require(working_path.read_bytes() == committed_bytes,
                 "G12 source module differs from the candidate worktree: " + path)
    rows = report.get("per_target")
    counts = report.get("status_counts")
    targets = report.get("targets")
    _require(isinstance(rows, dict) and rows and isinstance(counts, dict) and counts,
             "G12 oracle coverage is empty")
    _require(isinstance(targets, int) and not isinstance(targets, bool) and targets == len(rows),
             "G12 target count does not match its nonempty rows")
    _require(set(counts).issubset(STATUSES) and all(isinstance(n, int) and not isinstance(n, bool) and n > 0
                                                      for n in counts.values()),
             "G12 contains missing, empty, failed, or unsupported status coverage")
    _require(sum(counts.values()) == len(rows), "G12 status counts do not cover every target")
    observed_counts = {}
    for row in rows.values():
        if isinstance(row, dict) and isinstance(row.get("status"), str):
            observed_counts[row["status"]] = observed_counts.get(row["status"], 0) + 1
    _require(counts == observed_counts, "G12 status histogram does not match its target rows")
    _require(type(report.get("exit_code")) is int and report["exit_code"] == 0,
             "G12 package command did not report success")
    top_sampling = report.get("sampling")
    _require(isinstance(top_sampling, dict) and isinstance(top_sampling.get("seed"), int)
             and not isinstance(top_sampling.get("seed"), bool)
             and isinstance(top_sampling.get("samples"), int) and not isinstance(top_sampling.get("samples"), bool)
             and top_sampling["samples"] > 0,
             "G12 randomized harness configuration is absent or empty")
    admit_corroborated = top_sampling.get("admit_corroborated")
    _require(type(admit_corroborated) is bool,
             "G12 report omits the boolean CORROBORATED-admission mode")
    _require(counts.get("CORROBORATED", 0) == 0 or admit_corroborated,
             "G12 reports CORROBORATED rows but did not enable their CLI admission")
    _require("unregistered_theorems" in report and report["unregistered_theorems"] == [],
             "G12 omits or reports unregistered theorems")
    manifest_targets = manifest.get("targets", [])
    _require(all(isinstance(item, dict) and isinstance(item.get("name"), str)
                 and isinstance(item.get("module"), str) for item in manifest_targets),
             "formal manifest has malformed registered target rows")
    target_modules = {item["name"]: item["module"] for item in manifest_targets}
    _require(len(target_modules) == len(manifest_targets) and set(rows) == set(target_modules),
             "G12 target coverage differs from the complete manifest target set")
    for name, row in rows.items():
        _require(isinstance(row, dict) and row.get("status") in STATUSES,
                 f"G12 has unsupported or nonpassing target coverage: {name}")
        _require(row.get("module") in module_hashes, f"G12 row has no source module binding: {name}")
        _require(row.get("module") == target_modules.get(name), f"G12 row is attached to the wrong module: {name}")
        if row["status"] == "CORROBORATED":
            sampling = row.get("sampling")
            _require(isinstance(sampling, dict) and isinstance(sampling.get("seed"), int)
                     and not isinstance(sampling.get("seed"), bool)
                     and isinstance(sampling.get("accepted"), int) and not isinstance(sampling.get("accepted"), bool)
                     and sampling["accepted"] > 0 and isinstance(sampling.get("draws"), int)
                     and not isinstance(sampling.get("draws"), bool) and sampling["draws"] >= sampling["accepted"],
                     f"G12 has empty or invalid randomized samples: {name}")
    row = rows.get(target)
    _require(isinstance(row, dict) and row.get("module") == source_path and row.get("status") in STATUSES,
             "the requested target has no exact passing/corroborated G12 row")
    selftests = report.get("selftest")
    _require(isinstance(selftests, dict) and set(selftests) == set(module_hashes),
             "G12 self-test coverage is incomplete for registered source modules")
    for module, module_test in selftests.items():
        _require(isinstance(module_test, dict) and module_test.get("harness_ok") is True
                 and module_test.get("control_passed") is True
                 and type(module_test.get("mutants")) is int and module_test["mutants"] > 0
                 and type(module_test.get("killed")) is int
                 and module_test["killed"] == module_test["mutants"]
                 and module_test.get("survivors") == []
                 and module_test.get("weakenings_rejected") == [],
                 "G12 lacks a clean-control and adverse-mutation self-test: " + module)
    controls = report.get("declared_controls")
    declared = manifest.get("negative_controls")
    _require(isinstance(declared, dict) and declared and isinstance(controls, dict)
             and set(controls) == set(declared),
             "G12 adverse-control coverage differs from the formal manifest")
    for name, spec in declared.items():
        result = controls[name]
        _require(isinstance(spec, dict) and isinstance(spec.get("module"), str)
                 and spec["module"] in module_hashes and isinstance(result, dict)
                 and result.get("class") == "statement" and result.get("status") == "FAIL"
                 and isinstance(result.get("theorem"), str)
                 and target_modules.get(result["theorem"]) == spec["module"],
                 "G12 adverse control is unsupported, nonfailing, or bound to the wrong module: " + name)
    target_controls = [item for item in controls.values() if isinstance(item, dict)
                       and item.get("class") == "statement" and item.get("theorem") == target]
    statement_controls = [item for item in controls.values() if isinstance(item, dict)
                          and item.get("class") == "statement"]
    _require(target_controls and all(item.get("status") == "FAIL" for item in statement_controls),
             "G12 lacks a real failing statement control for the target")


def _check_receipt(receipt, manifest_sha, candidate_commit, repository, targets, manifest, evidence_root):
    _require(isinstance(receipt, dict), "kernel receipt must be an object")
    _require(type(receipt.get("schema_version")) is int and receipt["schema_version"] == 1
             and receipt.get("scientific_effect") == "NONE"
             and receipt.get("scientific_status_authority") is False,
             "kernel receipt schema or scientific authority boundary is invalid")
    _require(receipt.get("formalization_status") == "kernel-checked", "kernel receipt is not kernel-checked")
    _require(receipt.get("checked_commit") == candidate_commit, "kernel receipt is for a different candidate commit")
    _require(receipt.get("manifest_sha256") == manifest_sha, "kernel receipt binds a different manifest")
    _require(receipt.get("repository") == repository and REPOSITORY.fullmatch(repository),
             "kernel receipt repository identity is missing or mismatched")
    _require(isinstance(receipt.get("workflow_run_id"), str) and receipt["workflow_run_id"].isdigit()
             and isinstance(receipt.get("workflow_run_attempt"), str)
             and receipt["workflow_run_attempt"].isdigit(), "kernel receipt lacks a workflow run identity")
    _require(isinstance(receipt.get("lean_version"), str) and receipt["lean_version"].strip()
             and isinstance(receipt.get("dependency_revisions"), dict) and receipt["dependency_revisions"],
             "kernel receipt lacks toolchain or dependency identity")
    axioms = receipt.get("axioms")
    _require(isinstance(axioms, dict) and set(axioms) == set(targets)
             and all(isinstance(axioms[name], list)
                     and all(isinstance(a, str) and a in APPROVED_AXIOMS for a in axioms[name])
                     and len(set(axioms[name])) == len(axioms[name]) for name in targets),
             "kernel receipt lacks exact approved axiom evidence for registered targets")
    declared_controls = manifest.get("negative_controls")
    _require(isinstance(declared_controls, dict) and declared_controls
             and all(isinstance(k, str) and re.fullmatch(r"[a-z][a-z0-9_]*", k)
                     and k not in {"sorry", "custom_imported", "native"} for k in declared_controls),
             "formal manifest lacks a valid negative-control inventory")
    expected_controls = {k: "REJECTED_BY_LEAN" for k in declared_controls}
    expected_controls.update({k: "REJECTED_BY_AXIOM_GATE" for k in ("sorry", "custom_imported", "native")})
    _require(receipt.get("negative_controls") == expected_controls,
             "kernel receipt lacks exact successful negative-control outcomes")
    inventory = receipt.get("compiled_inventory")
    _require(isinstance(inventory, dict)
             and isinstance(inventory.get("sha256"), str) and HEX64.fullmatch(inventory["sha256"])
             and isinstance(inventory.get("declarations"), int) and not isinstance(inventory["declarations"], bool)
             and inventory["declarations"] > 0
             and isinstance(inventory.get("public_theorems"), list)
             and all(isinstance(n, str) for n in inventory["public_theorems"])
             and set(targets).issubset(inventory["public_theorems"])
             and isinstance(inventory.get("axioms"), list)
             and all(isinstance(a, str) and a in APPROVED_AXIOMS for a in inventory["axioms"])
             and len(set(inventory["axioms"])) == len(inventory["axioms"])
             and all(set(axioms[name]).issubset(inventory["axioms"]) for name in targets),
             "kernel receipt lacks a bound compiled inventory")
    logs = receipt.get("logs")
    _require(isinstance(logs, dict) and logs, "kernel receipt has no log bindings")
    for name, digest in logs.items():
        path = _resolve_no_symlink(evidence_root, name, "kernel log")
        _require(isinstance(digest, str) and HEX64.fullmatch(digest) and _digest(path.read_bytes()) == digest,
                 "kernel log hash mismatch: " + str(name))


def validate_transition(root: Path, record_path: Path, evidence_root: Path):
    """Check one proposed transition's local identities and evidence; never closes a record."""
    root = Path(root).resolve(strict=True)
    evidence_root = Path(evidence_root).resolve(strict=True)
    payload = load_json(Path(record_path))
    _exact_keys(payload, {"schema_version", "repository", "base_commit", "base_tree", "candidate_commit", "candidate_tree", "transition",
                          "target", "source", "manifest", "kernel_receipt", "g12_report"}, "transition record")
    _require(type(payload["schema_version"]) is int and payload["schema_version"] == 1,
             "unsupported transition record schema")
    repository = payload["repository"]
    _require(isinstance(repository, str) and REPOSITORY.fullmatch(repository), "repository identity is malformed")
    base, candidate = payload["base_commit"], payload["candidate_commit"]
    _require(isinstance(base, str) and HEX40.fullmatch(base) and isinstance(candidate, str)
             and HEX40.fullmatch(candidate), "base or candidate commit identity is malformed")
    base_tree, candidate_tree = payload["base_tree"], payload["candidate_tree"]
    _require(isinstance(base_tree, str) and HEX40.fullmatch(base_tree)
             and isinstance(candidate_tree, str) and HEX40.fullmatch(candidate_tree),
             "base or candidate tree identity is malformed")
    _require(_git(root, "rev-parse", "HEAD") == candidate, "worktree HEAD is not the proposed candidate commit")
    _require(not _git(root, "status", "--porcelain", "--untracked-files=all"),
             "candidate worktree is dirty or contains untracked files")
    _require(_git(root, "rev-parse", base + "^{tree}") == base_tree, "base tree identity differs from the commit")
    _require(_git(root, "rev-parse", candidate + "^{tree}") == candidate_tree,
             "candidate tree identity differs from the commit")
    _git(root, "cat-file", "-e", base + "^{commit}")
    _git(root, "cat-file", "-e", candidate + "^{commit}")
    _git(root, "merge-base", "--is-ancestor", base, candidate)
    transition = payload["transition"]
    _exact_keys(transition, {"claim_id", "from_status", "to_status"}, "transition")
    _require(isinstance(transition["claim_id"], str) and transition["claim_id"].strip(), "transition claim id is empty")
    _require(isinstance(transition["from_status"], str) and transition["from_status"] != "CLOSED"
             and transition["to_status"] == "CLOSED", "record is not a new non-CLOSED to CLOSED transition")
    target = payload["target"]
    _require(isinstance(target, str) and target.strip(), "theorem target is empty")
    source_ref = _hash_binding(root, payload["source"], "source")
    manifest_ref = _hash_binding(root, payload["manifest"], "manifest")
    receipt_ref = _hash_binding(evidence_root, payload["kernel_receipt"], "kernel receipt")
    report_ref = _hash_binding(evidence_root, payload["g12_report"], "G12 report")
    source_path = _resolve_no_symlink(root, source_ref["path"], "source")
    manifest_path = _resolve_no_symlink(root, manifest_ref["path"], "manifest")
    receipt_path = _resolve_no_symlink(evidence_root, receipt_ref["path"], "kernel receipt")
    report_path = _resolve_no_symlink(evidence_root, report_ref["path"], "G12 report")
    source_bytes = _git_blob(root, candidate, source_ref["path"], "theorem source")
    _require(_digest(source_bytes) == source_ref["sha256"], "theorem source SHA-256 mismatch")
    _require(source_path.read_bytes() == source_bytes, "theorem source worktree bytes differ from candidate Git blob")
    manifest_bytes = _git_blob(root, candidate, manifest_ref["path"], "formal manifest")
    manifest_sha = _digest(manifest_bytes)
    _require(manifest_sha == manifest_ref["sha256"], "manifest SHA-256 mismatch")
    _require(manifest_path.read_bytes() == manifest_bytes, "formal manifest worktree bytes differ from candidate Git blob")
    manifest = _parse_json_bytes(manifest_bytes, manifest_ref["path"])
    _require(isinstance(manifest, dict) and isinstance(manifest.get("files"), dict)
             and isinstance(manifest.get("targets"), list), "formal manifest lacks files or targets")
    _require(manifest["files"].get(source_ref["path"]) == source_ref["sha256"],
             "formal manifest does not bind the exact theorem source")
    matches = [item for item in manifest["targets"] if isinstance(item, dict) and item.get("name") == target
               and item.get("module") == source_ref["path"]]
    _require(len(matches) == 1, "formal manifest does not uniquely register this target and source")
    receipt_bytes = receipt_path.read_bytes()
    _require(_digest(receipt_bytes) == receipt_ref["sha256"], "kernel receipt SHA-256 mismatch")
    report_bytes = report_path.read_bytes()
    _require(_digest(report_bytes) == report_ref["sha256"], "G12 report SHA-256 mismatch")
    report = _parse_json_bytes(report_bytes, report_ref["path"])
    _check_g12(report, manifest_sha, manifest, source_ref["path"], source_ref["sha256"], target,
               root, candidate)
    receipt = _parse_json_bytes(receipt_bytes, receipt_ref["path"])
    _check_receipt(receipt, manifest_sha, candidate, repository,
                   [item["name"] for item in manifest["targets"]], manifest, evidence_root)
    return {
        "decision": "EVIDENCE_COMPLETE_FOR_REVIEW_ONLY",
        "may_close": False,
        "scientific_effect": "NONE",
        "repository": repository,
        "base_commit": base,
        "base_tree": base_tree,
        "candidate_commit": candidate,
        "candidate_tree": candidate_tree,
        "target": target,
        "source_sha256": source_ref["sha256"],
        "manifest_sha256": manifest_sha,
        "kernel_receipt_sha256": receipt_ref["sha256"],
        "g12_report_sha256": report_ref["sha256"],
        "limitation": "Local consistency only; does not authenticate artifact origin, perform independent review, change a register, admit a tool, or establish proof/scientific/CBZ-0 status.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="exact candidate Git worktree")
    parser.add_argument("--record", required=True, type=Path, help="strict JSON transition evidence record")
    parser.add_argument("--evidence-dir", required=True, type=Path, help="directory holding immutable report, receipt and logs")
    args = parser.parse_args(argv)
    try:
        result = validate_transition(args.root, args.record, args.evidence_dir)
    except AdmissionError as exc:
        print(json.dumps({"decision": "HOLD", "may_close": False, "reason": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
