import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "cbz"))
import closed_transition_admission as admission


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ClosedTransitionAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "repo"
        self.evidence = base / "evidence"
        self.root.mkdir()
        self.evidence.mkdir()
        self.record = base / "transition.json"
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.name", "Test"], check=True)
        (self.root / "Theorem.lean").write_bytes(b"theorem bound : True := by trivial\n")
        self.source_hash = sha((self.root / "Theorem.lean").read_bytes())
        manifest = {
            "schema_version": 1,
            "files": {"Theorem.lean": self.source_hash},
            "targets": [{"name": "Demo.bound", "module": "Theorem.lean"}],
            "source_modules": ["Theorem.lean"],
            "negative_controls": {"false_bound": {"module": "Theorem.lean"}},
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        subprocess.run(["git", "-C", str(self.root), "add", "Theorem.lean", "manifest.json"], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-qm", "base"], check=True)
        self.base_commit = self.git("rev-parse", "HEAD")
        self.base_tree = self.git("rev-parse", "HEAD^{tree}")
        (self.root / "Theorem.lean").write_bytes(b"theorem bound : True := by trivial\n-- candidate source identity\n")
        self.source_hash = sha((self.root / "Theorem.lean").read_bytes())
        manifest["files"]["Theorem.lean"] = self.source_hash
        (self.root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        subprocess.run(["git", "-C", str(self.root), "add", "Theorem.lean", "manifest.json"], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-qm", "candidate"], check=True)
        self.candidate_commit = self.git("rev-parse", "HEAD")
        self.candidate_tree = self.git("rev-parse", "HEAD^{tree}")
        self.manifest_bytes = (self.root / "manifest.json").read_bytes()
        self.report = {
            "manifest_sha256": sha(self.manifest_bytes),
            "module_sha256": {"Theorem.lean": self.source_hash},
            "targets": 1,
            "status_counts": {"PASS": 1},
            "per_target": {"Demo.bound": {"module": "Theorem.lean", "status": "PASS", "detail": "exact evaluation", "instances": 0}},
            "sampling": {"seed": 41, "samples": 128, "admit_corroborated": True},
            "selftest": {"Theorem.lean": {"theorems": 1, "control_passed": True, "mutants": 1, "killed": 1, "survivors": [], "weakenings": 0, "weakenings_rejected": [], "harness_ok": True}},
            "declared_controls": {"false_bound": {"class": "statement", "theorem": "Demo.bound", "status": "FAIL"}},
            "unregistered_theorems": [],
            "exit_code": 0,
        }
        self.write_evidence("g12.json", self.report)
        receipt = {
            "schema_version": 1,
            "scientific_effect": "NONE",
            "scientific_status_authority": False,
            "package": "demo",
            "formalization_status": "kernel-checked",
            "alignment_status": "PENDING_INDEPENDENT_REVIEW",
            "manifest_sha256": sha(self.manifest_bytes),
            "checked_commit": self.candidate_commit,
            "repository": "d6g8k5htny-coder/main",
            "workflow_run_id": "93001",
            "workflow_run_attempt": "1",
            "lean_version": "Lean (version 4.34.1)",
            "dependency_revisions": {"mathlib": "f" * 40},
            "axioms": {"Demo.bound": ["propext"]},
            "negative_controls": {"false_bound": "REJECTED_BY_LEAN", "sorry": "REJECTED_BY_AXIOM_GATE",
                                  "custom_imported": "REJECTED_BY_AXIOM_GATE", "native": "REJECTED_BY_AXIOM_GATE"},
            "compiled_inventory": {"sha256": "a" * 64, "declarations": 1,
                                   "public_theorems": ["Demo.bound"], "axioms": ["propext"]},
            "logs": {"build.log": sha(b"kernel build ok\n")},
        }
        (self.evidence / "build.log").write_bytes(b"kernel build ok\n")
        self.write_evidence("kernel.json", receipt)
        self.payload = {
            "schema_version": 1,
            "repository": "d6g8k5htny-coder/main",
            "base_commit": self.base_commit,
            "base_tree": self.base_tree,
            "candidate_commit": self.candidate_commit,
            "candidate_tree": self.candidate_tree,
            "transition": {"claim_id": "demo-bound", "from_status": "REVIEW", "to_status": "CLOSED"},
            "target": "Demo.bound",
            "source": {"path": "Theorem.lean", "sha256": self.source_hash},
            "manifest": {"path": "manifest.json", "sha256": sha(self.manifest_bytes)},
            "kernel_receipt": {"path": "kernel.json", "sha256": sha((self.evidence / "kernel.json").read_bytes())},
            "g12_report": {"path": "g12.json", "sha256": sha((self.evidence / "g12.json").read_bytes())},
        }
        self.write_record()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, text=True, capture_output=True).stdout.strip()

    def write_evidence(self, name, value):
        (self.evidence / name).write_text(json.dumps(value, sort_keys=True) + "\n")

    def write_record(self):
        self.record.write_text(json.dumps(self.payload, sort_keys=True) + "\n")

    def check(self):
        return admission.validate_transition(self.root, self.record, self.evidence)

    def test_hash_and_parse_use_the_same_receipt_and_report_bytes(self):
        original_read_bytes = Path.read_bytes
        read_counts = {}
        targets = {"kernel.json", "g12.json"}

        def changing_read(path):
            data = original_read_bytes(path)
            if path.name in targets and path.parent.resolve() == self.evidence.resolve():
                read_counts[path.name] = read_counts.get(path.name, 0) + 1
                if read_counts[path.name] == 2:
                    changed = json.loads(data)
                    if path.name == "g12.json":
                        changed["sampling"]["samples"] = 1
                    else:
                        changed["alignment_status"] = "REVIEWED"
                    return (json.dumps(changed, sort_keys=True) + "\n").encode()
            return data

        with patch.object(Path, "read_bytes", changing_read):
            result = self.check()

        self.assertEqual(result["decision"], "EVIDENCE_COMPLETE_FOR_REVIEW_ONLY")
        self.assertEqual(read_counts, {"kernel.json": 1, "g12.json": 1})

    def test_complete_exact_head_evidence_is_only_ready_for_review(self):
        result = self.check()
        self.assertEqual(result["decision"], "EVIDENCE_COMPLETE_FOR_REVIEW_ONLY")
        self.assertFalse(result["may_close"])

    def test_invented_g12_control_cannot_replace_declared_control(self):
        self.report["declared_controls"] = {
            "invented": {"class": "statement", "theorem": "Demo.bound", "status": "FAIL"}
        }
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_missing_g12_control_cannot_be_hidden_by_another_failure(self):
        self.report["declared_controls"] = {}
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_unsupported_g12_control_cannot_count_as_failure(self):
        self.report["declared_controls"]["false_bound"]["class"] = "non-statement"
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_g12_control_must_reference_registered_theorem_in_declared_module(self):
        self.report["declared_controls"]["false_bound"]["theorem"] = "Demo.missing"
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()


    def test_dirty_candidate_worktree_blocks_transition(self):
        (self.root / "Untracked.lean").write_bytes(b"uncommitted source\n")
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_non_target_module_hash_must_match_candidate_git_blob(self):
        helper_bytes = b"actual helper in candidate tree\n"
        claimed_bytes = b"different helper claimed by manifest\n"
        (self.root / "Helper.lean").write_bytes(helper_bytes)
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["files"]["Helper.lean"] = sha(claimed_bytes)
        manifest["source_modules"].append("Helper.lean")
        (self.root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        subprocess.run(["git", "-C", str(self.root), "add", "Helper.lean", "manifest.json"], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-qm", "candidate with stale helper manifest"], check=True)
        self.candidate_commit = self.git("rev-parse", "HEAD")
        self.candidate_tree = self.git("rev-parse", "HEAD^{tree}")
        manifest_bytes = (self.root / "manifest.json").read_bytes()
        self.report["manifest_sha256"] = sha(manifest_bytes)
        self.report["module_sha256"]["Helper.lean"] = sha(claimed_bytes)
        self.report["selftest"]["Helper.lean"] = {
            "harness_ok": True, "control_passed": True, "mutants": 1, "killed": 1,
            "survivors": [], "weakenings_rejected": [],
        }
        self.write_evidence("g12.json", self.report)
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["checked_commit"] = self.candidate_commit
        receipt["manifest_sha256"] = self.report["manifest_sha256"]
        self.write_evidence("kernel.json", receipt)
        self.payload["candidate_commit"] = self.candidate_commit
        self.payload["candidate_tree"] = self.candidate_tree
        self.payload["manifest"]["sha256"] = self.report["manifest_sha256"]
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_unregistered_theorems_field_is_required(self):
        self.report.pop("unregistered_theorems")
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_empty_oracle_coverage_blocks_closed_transition(self):
        self.report["status_counts"] = {}
        self.report["per_target"] = {}
        self.report["targets"] = 0
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_unsupported_target_residue_blocks_closed_transition(self):
        self.report["status_counts"] = {"PASS": 1, "UNSUPPORTED": 1}
        self.report["targets"] = 2
        self.report["per_target"]["Demo.unsupported"] = {"module": "Theorem.lean", "status": "UNSUPPORTED"}
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()


    def test_boolean_sampling_counts_are_not_accepted_as_integers(self):
        row = self.report["per_target"]["Demo.bound"]
        row["status"] = "CORROBORATED"
        row["sampling"] = {"seed": True, "accepted": True, "draws": True}
        self.report["status_counts"] = {"CORROBORATED": 1}
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_corroborated_result_without_positive_draws_blocks_transition(self):
        row = self.report["per_target"]["Demo.bound"]
        row["status"] = "CORROBORATED"
        row["sampling"] = {"accepted": 0, "seed": 41, "draws": 128}
        self.report["status_counts"] = {"CORROBORATED": 1}
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_corroborated_result_requires_cli_admission_mode(self):
        row = self.report["per_target"]["Demo.bound"]
        row["status"] = "CORROBORATED"
        row["sampling"] = {"accepted": 1, "seed": 41, "draws": 1}
        self.report["status_counts"] = {"CORROBORATED": 1}
        self.report["sampling"]["admit_corroborated"] = False
        # The positive exit_code here contradicts statement_fuzz.py's CLI
        # contract when CORROBORATED rows are not admitted.
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_stale_manifest_source_hash_blocks_transition(self):
        self.payload["source"]["sha256"] = "0" * 64
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_kernel_receipt_for_another_commit_blocks_transition(self):
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["checked_commit"] = self.base_commit
        self.write_evidence("kernel.json", receipt)
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_missing_clean_or_adverse_control_blocks_transition(self):
        self.report["selftest"]["Theorem.lean"]["mutants"] = 0
        self.report["selftest"]["Theorem.lean"]["harness_ok"] = False
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_boolean_mutation_counts_are_rejected(self):
        row = self.report["selftest"]["Theorem.lean"]
        row["mutants"] = True
        row["killed"] = True
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_wrong_status_transition_blocks_transition(self):
        self.payload["transition"]["from_status"] = "CLOSED"
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_non_ancestor_base_blocks_transition(self):
        self.payload["base_commit"] = "0" * 40
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_duplicate_json_keys_are_rejected(self):
        self.record.write_text('{"schema_version":1,"schema_version":1}')
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_symlinked_evidence_is_rejected(self):
        (self.evidence / "linked.json").symlink_to(self.evidence / "g12.json")
        self.payload["g12_report"]["path"] = "linked.json"
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_candidate_tree_must_match_the_checked_commit(self):
        self.payload["candidate_tree"] = "0" * 40
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_status_counts_must_match_each_reported_target(self):
        self.report["status_counts"] = {"CORROBORATED": 1}
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_all_manifest_targets_must_have_oracle_rows(self):
        self.report["targets"] = 0
        self.report["status_counts"] = {}
        self.report["per_target"] = {}
        self.write_evidence("g12.json", self.report)
        self.payload["g12_report"]["sha256"] = sha((self.evidence / "g12.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_changed_kernel_log_blocks_transition(self):
        (self.evidence / "build.log").write_bytes(b"different kernel output\n")
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_cli_exits_zero_but_never_claims_closure(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(Path(admission.__file__)), "--root", str(self.root),
             "--record", str(self.record), "--evidence-dir", str(self.evidence)],
            check=False, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["decision"], "EVIDENCE_COMPLETE_FOR_REVIEW_ONLY")
        self.assertFalse(summary["may_close"])

    def test_empty_kernel_negative_control_outcome_blocks_transition(self):
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["negative_controls"]["false_bound"] = ""
        self.write_evidence("kernel.json", receipt)
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_forbidden_axiom_in_kernel_receipt_blocks_transition(self):
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["axioms"]["Demo.bound"] = ["sorryAx"]
        self.write_evidence("kernel.json", receipt)
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_failed_control_execution_blocks_transition(self):
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["negative_controls"]["false_bound"] = "EXECUTION_FAILED"
        self.write_evidence("kernel.json", receipt)
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_empty_compiled_inventory_blocks_transition(self):
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["compiled_inventory"] = {}
        self.write_evidence("kernel.json", receipt)
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_compiled_inventory_must_cover_target_axioms(self):
        receipt = json.loads((self.evidence / "kernel.json").read_text())
        receipt["compiled_inventory"]["axioms"] = []
        self.write_evidence("kernel.json", receipt)
        self.payload["kernel_receipt"]["sha256"] = sha((self.evidence / "kernel.json").read_bytes())
        self.write_record()
        with self.assertRaises(admission.AdmissionError):
            self.check()

    def test_ambient_git_directory_cannot_redirect_candidate_identity(self):
        with patch.dict(os.environ, {"GIT_DIR": str(self.root / "missing.git"),
                                     "GIT_WORK_TREE": str(self.evidence)}):
            self.assertEqual(self.check()["decision"], "EVIDENCE_COMPLETE_FOR_REVIEW_ONLY")


if __name__ == "__main__":
    unittest.main()
