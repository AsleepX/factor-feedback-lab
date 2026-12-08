import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import v3_matrix
from scripts.build_v3_paper import package, verify_bundle
from scripts import verify_v3_project as project
from factorlab.experiment import digest, dump
from factorlab.v3.config import seal, sha256_file


class MatrixTests(unittest.TestCase):
    def test_paper_bundle_rejects_an_edit_made_during_compilation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paper = root / "source"
            paper.mkdir()
            (paper / "main.tex").write_text("verified draft")
            snapshot = root / "snapshot"
            shutil.copytree(paper, snapshot)
            bundle = root / "source.zip"
            package(snapshot, bundle)
            verify_bundle(paper, bundle)
            (paper / "main.tex").write_text("edited during rendering")
            with self.assertRaisesRegex(ValueError, "Source bundle differs"):
                verify_bundle(paper, bundle)
            (paper / "new-section.tex").write_text("new")
            with self.assertRaisesRegex(ValueError, "inventory"):
                verify_bundle(paper, bundle)

    def test_project_receipt_rejects_source_drift_and_cannot_adopt_earlier_studies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            architecture = root / "docs/期末论文/课程报告单栏版/figures/fig_architecture_v3.tex"
            architecture.parent.mkdir(parents=True)
            for path in (architecture, root / "pyproject.toml", root / "docs/V3_ARCHITECTURE_DESIGN.md"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            shutil.copytree(project.ROOT / "src/factorlab", root / "src/factorlab",
                            ignore=shutil.ignore_patterns("__pycache__"))
            checks = {}
            for name in ("first-run", "autoresearch-v2"):
                proof = root / "results" / name / "verification.json"
                dump(proof, {"fixture": name})
                checks[name] = sha256_file(proof)
            sources = project.project_sources(root)
            data = {"protocol": "phase7-project-v1", "passed": True, "tests_passed": 2,
                    "formal_model_calls": 0, "legacy_locked_sources": 8, "legacy_replays": checks,
                    "sources": sources, "source_digest": digest(sources),
                    "study_sources": project.study_source_hashes(root / "src/factorlab")}
            receipt = root / "accepted.json"
            dump(receipt, seal(data))
            check = project.check_receipt
            self.assertEqual(check(receipt, root), data)
            with patch.object(project, "check_receipt", side_effect=lambda p, *_: check(p, root)):
                old = root / "old"
                (old / v3_matrix.STUDIES[0][0]).mkdir(parents=True)
                with self.assertRaisesRegex(ValueError, "fresh output"):
                    v3_matrix.bind_project(old, receipt)
                matrix = root / "new"
                self.assertEqual(v3_matrix.bind_project(matrix, receipt), digest(data))
                self.assertEqual(check(matrix / "project.json", root), data)
                v3_matrix.bind_project(matrix, None)
                study = matrix / v3_matrix.STUDIES[0][0]
                archive = {"source_sha256": data["study_sources"]}
                dump(study / "manifest.json", seal(archive))
                with self.assertRaisesRegex(ValueError, "predates"):
                    project.check_study_sources(receipt, [study], root)
                dump(study / "manifest.json", seal({**archive, "project_sha256": digest(data)}))
                project.check_study_sources(receipt, [study], root)
                architecture.write_text("changed")
                with self.assertRaisesRegex(ValueError, "current sources"):
                    v3_matrix.bind_project(matrix, None)

    def test_budget_assigns_w3_trading_only_once(self):
        rows = v3_matrix.plan()
        self.assertEqual(len({r["study"] for r in rows}), 4)
        self.assertEqual(rows[2]["trading_calls"], [0, 0])
        self.assertEqual(rows[3]["research_calls"], [0, 0])
        self.assertEqual([sum(r["research_calls"][i] + r["trading_calls"][i] for r in rows)
                          for i in (0, 1)], [573, 759])

    def test_transaction_accounts_reject_a_different_research_freeze_before_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            name, command, cfg_file = v3_matrix.STUDIES[-1]
            cfg = json.loads((v3_matrix.ROOT / "configs" / cfg_file).read_text())
            trading = root / name
            dump(trading / "manifest.json", seal({"config": cfg}))
            dump(trading / "run.json", seal({"command": command, "external_freeze": True}))
            dump(trading / "source-freeze/frozen_v3.json", {"x": 1})
            dump(root / "v3-w3-ablation/frozen_v3.json", {"x": 2})
            with patch.object(v3_matrix, "invoke", side_effect=AssertionError("replay started")):
                with self.assertRaisesRegex(ValueError, "ablation freeze"):
                    v3_matrix.verify_study(root, root / "replay", name, command, cfg_file, root)
