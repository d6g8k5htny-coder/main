"""Synthetic Git federation controls for the pin-aware G1 composition."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOL = Path(os.environ.get("CBZ_LAYER_A_FEDERATION_SCAN", ROOT / "tools/cbz/layer_a_federation_scan.py"))
SPEC = importlib.util.spec_from_file_location("layer_a_federation_scan_under_test", TOOL)
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def sh(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
                               "GIT_CONFIG_SYSTEM": os.devnull,
                               "GIT_TERMINAL_PROMPT": "0"}).stdout.decode().strip()


class FederationFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / "federation"
        self.root.mkdir()
        self.names = ["main"] + ["repo%02d" % i for i in range(1, 12)]
        self.vector = {}
        self.full_names = {}
        for name in self.names[1:]:
            repo = self.root / name
            repo.mkdir()
            sh(repo, "init", "-q")
            sh(repo, "config", "user.name", "fixture")
            sh(repo, "config", "user.email", "fixture@example.invalid")
            full = "fixture-owner/" + name
            self.full_names[name] = full
            sh(repo, "remote", "add", "origin", "https://github.com/%s.git" % full)
            source = "def %s_value : Nat := 1\n" % name
            (repo / (name + ".lean")).write_text(source, encoding="utf-8")
            sh(repo, "add", name + ".lean")
            sh(repo, "commit", "-qm", "fixture child")
            self.vector[name] = sh(repo, "rev-parse", "HEAD")

        main = self.root / "main"
        main.mkdir()
        sh(main, "init", "-q")
        sh(main, "config", "user.name", "fixture")
        sh(main, "config", "user.email", "fixture@example.invalid")
        self.full_names["main"] = "fixture-owner/main"
        sh(main, "remote", "add", "origin", "https://github.com/fixture-owner/main.git")
        modules, pins, listed = [], [], []
        for name in self.names[1:]:
            path = "repos/" + name
            full = self.full_names[name]
            url = "https://github.com/%s.git" % full
            oid = self.vector[name]
            modules.append('[submodule "%s"]\npath = %s\nurl = %s\n' % (name, path, url))
            pins.append({"url": url, "path": path, "pinned_sha": oid})
            listed.append({"full_name": full})
            sh(main, "update-index", "--add", "--cacheinfo", "160000,%s,%s" % (oid, path))
        (main / ".gitmodules").write_text("".join(modules), encoding="utf-8")
        (main / "pins.json").write_text(json.dumps({"repos": pins}), encoding="utf-8")
        (main / "workspace").mkdir()
        (main / "workspace/repositories.json").write_text(
            json.dumps({"repositories": listed}), encoding="utf-8")
        bound_sources = (GATE.TOOL_REL, GATE.SCANNER_REL, GATE.CRAWLER_REL)
        bound_root = Path(GATE.__file__).resolve().parents[2]
        for rel in bound_sources:
            dst = main / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bound_root / rel, dst)
        sh(main, "add", ".gitmodules", "pins.json", "workspace/repositories.json", *bound_sources)
        sh(main, "commit", "-qm", "fixture root")
        self.vector["main"] = sh(main, "rev-parse", "HEAD")
        self.vector_path = self.base / "vector.json"
        self.write_vector()
        self.evidence = self.base / "evidence"
        self.evidence.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write_vector(self):
        self.vector_path.write_text(json.dumps({
            "schema": GATE.SCHEMA, "repositories": self.vector,
        }), encoding="utf-8")

    def execute(self, filename="report.json", *, check_tool_binding=False):
        return GATE.run(self.root, self.vector_path, self.full_names["main"],
                         self.evidence / filename, check_tool_binding=check_tool_binding)


class CompositionTests(FederationFixture):
    def test_reaches_and_scans_all_vector_children_and_never_claims_final_gate(self):
        report = self.execute()
        self.assertEqual(report["status"], "COMPONENT_COMPLETE_REVIEW_REQUIRED")
        self.assertEqual(report["gate_binding"], "G1_COMPONENT_ONLY")
        self.assertEqual(report["final_g0_g11"], "NOT_CLAIMED")
        self.assertEqual(report["semantic_mathematical_review"], "NOT_PERFORMED")
        self.assertEqual(report["summary"]["repositories"], 12)
        self.assertEqual(report["summary"]["lean_blobs"], 11)
        self.assertEqual(report["summary"]["gitlinks"], 11)
        reached = {x["repository"] for x in report["dynamic_graph"]["repositories"]}
        self.assertEqual(reached, set(self.full_names.values()))

    def test_layer_a_violation_in_reached_child_is_not_hidden_by_gitlink(self):
        child = self.root / "repo04"
        (child / "repo04.lean").write_text("theorem bad : True := by sorry\n", encoding="utf-8")
        sh(child, "add", "repo04.lean")
        sh(child, "commit", "-qm", "negative Layer A source")
        self.vector["repo04"] = sh(child, "rev-parse", "HEAD")
        self.write_vector()
        report = self.execute()
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["summary"]["violations_or_errors"], 1)
        found = [f for s in report["scans"] for f in s["findings"] if f["severity"] == "violation"]
        self.assertEqual([(f["path"], f["token"]) for f in found], [("repo04.lean", "sorry")])

    def test_vector_head_mismatch_fails_before_any_scan(self):
        self.vector["repo03"] = self.vector["repo04"]
        self.write_vector()
        with self.assertRaisesRegex(GATE.GateError, "differs from vector"):
            self.execute()

    def test_missing_dynamic_child_fails_closed(self):
        import shutil
        shutil.rmtree(self.root / "repo08")
        with self.assertRaisesRegex(GATE.GateError, "missing or unsafe repository"):
            self.execute()

    def test_vector_must_have_exactly_twelve_full_commit_entries(self):
        self.vector.pop("repo11")
        self.write_vector()
        with self.assertRaisesRegex(GATE.GateError, "exactly twelve"):
            GATE._read_vector(self.vector_path)

    def test_duplicate_vector_keys_are_rejected(self):
        document = {"schema": GATE.SCHEMA, "repositories": self.vector}
        raw = json.dumps(document)
        main_commit = json.dumps(self.vector["main"])
        raw = raw.replace('"main": ' + main_commit,
                          '"main": ' + main_commit + ', "main": ' + main_commit, 1)
        self.vector_path.write_text(raw, encoding="utf-8")
        with self.assertRaisesRegex(GATE.GateError, "duplicate JSON object key"):
            GATE._read_vector(self.vector_path)

    def test_evidence_cannot_be_written_inside_federation_root(self):
        with self.assertRaisesRegex(GATE.GateError, "outside every selected source"):
            GATE.run(self.root, self.vector_path, self.full_names["main"],
                     self.root / "main" / "report.json", check_tool_binding=False)

    def test_vector_must_be_external_to_federation(self):
        internal_vector = self.root / "main" / "vector.json"
        shutil.copyfile(self.vector_path, internal_vector)
        with self.assertRaisesRegex(GATE.GateError, "vector must be external"):
            GATE.run(self.root, internal_vector, self.full_names["main"],
                     self.evidence / "internal-vector.json", check_tool_binding=False)

    def test_dynamic_crawler_block_is_preserved(self):
        main = self.root / "main"
        modules = (main / ".gitmodules").read_text(encoding="utf-8")
        (main / ".gitmodules").write_text(
            modules.replace("fixture-owner/repo01.git", "fixture-owner/repo02.git", 1),
            encoding="utf-8")
        sh(main, "add", ".gitmodules")
        sh(main, "commit", "-qm", "broken pin record")
        self.vector["main"] = sh(main, "rev-parse", "HEAD")
        self.write_vector()
        report = self.execute()
        self.assertEqual(report["status"], "BLOCKED")
        self.assertTrue(report["dynamic_graph"]["blocking"] > 0)
        self.assertTrue(any("dynamic topology crawler" in x for x in report["blocks"]))

    def test_main_tool_blobs_must_match_executed_source(self):
        report = self.execute(check_tool_binding=True)
        source_root = Path(GATE.__file__).resolve().parents[2]
        self.assertEqual(report["tools"][GATE.TOOL_REL], GATE._sha((source_root / GATE.TOOL_REL).read_bytes()))
        main = self.root / "main"
        source = main / GATE.SCANNER_REL
        source.write_bytes(source.read_bytes() + b"\n")
        sh(main, "add", GATE.SCANNER_REL)
        sh(main, "commit", "-qm", "source binding negative control")
        self.vector["main"] = sh(main, "rev-parse", "HEAD")
        self.write_vector()
        with self.assertRaisesRegex(GATE.GateError, "differs from selected Main object"):
            self.execute("mutated-tool-binding.json", check_tool_binding=True)


if __name__ == "__main__":
    unittest.main()
