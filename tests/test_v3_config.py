from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from factorlab.experiment import digest, dump, read
from factorlab.v3.config import lock_record, manifest, seal, study_source_hashes, unseal, validate, verify_freeze


class ExperimentProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = read(Path(__file__).resolve().parents[1] / "configs/v3_w3_main.json")

    def test_meta_policy_requires_an_explicit_boolean_switch(self):
        settings = self.config["research"]
        for flag in [True, False]:
            settings["enable_meta_evolution"] = flag
            validate(self.config)
        for flag in [None, 0, 1, "false", "true"]:
            settings["enable_meta_evolution"] = flag
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "enable_meta_evolution"):
                validate(self.config)
        del settings["enable_meta_evolution"]
        with self.assertRaisesRegex(ValueError, "enable_meta_evolution"):
            validate(self.config)

    def test_overlapping_splits_and_duplicate_groups_rejected(self):
        for path, value in [(("periods", "test"), ["2018-12-28", "2019-01-15"]),
                            (("research", "generations"), True)]:
            config = deepcopy(self.config)
            config[path[0]][path[1]] = value
            with self.assertRaises(ValueError):
                validate(config)
        self.config["arms"] *= 2
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_project_digest_is_optional_validated_and_bound_to_freeze(self):
        plain = manifest(self.config, {})
        self.assertNotIn("project_sha256", plain["data"])
        project = "a9" * 32
        bound = manifest(self.config, {}, project_sha256=project)
        self.assertEqual(bound["data"], {**plain["data"], "project_sha256": project})
        self.assertNotEqual(plain["sha256"], bound["sha256"])
        for invalid in ["", project.upper(), project[:-1], "g" * 64, project + "\n", 1]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "SHA-256"):
                manifest(self.config, {}, project_sha256=invalid)
        package = Path(__file__).resolve().parents[1] / "src/factorlab"
        self.assertEqual(study_source_hashes(package), bound["data"]["source_sha256"])
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            study_source_hashes(tmp)

    def test_freeze_rejects_missing_or_tampered_stage_inputs_and_reads_legacy_format(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            locked = manifest(self.config, {"provider": "demo"})
            dump(root / "manifest.json", locked)
            dump(root / "archive.json", [])
            legacy = {"manifest_sha256": locked["sha256"], "archive_digest": digest([]), "policies_digest": digest({})}
            dump(root / "frozen_v3.json", seal(legacy))
            self.assertEqual(verify_freeze(root), legacy)
            stages = {"development": "a" * 64, "validation": "b" * 64}
            frozen = {**legacy, "stage_input_sha256": stages}
            for stage, sha in stages.items():
                dump(root / f"{stage}-input.json", sha)
            dump(root / "frozen_v3.json", seal(frozen))
            self.assertEqual(verify_freeze(root), frozen)
            for stage, sha in stages.items():
                path = root / f"{stage}-input.json"
                path.unlink()
                with self.subTest(stage=stage, case="missing"), self.assertRaisesRegex(ValueError, path.name):
                    verify_freeze(root)
                dump(path, "c" * 64)
                with self.subTest(stage=stage, case="tampered"), self.assertRaisesRegex(ValueError, path.name):
                    verify_freeze(root)
                dump(path, sha)
            dump(root / "frozen_v3.json", seal({**legacy, "stage_input_sha256": {"development": stages["development"]}}))
            with self.assertRaisesRegex(ValueError, "both development and validation"):
                verify_freeze(root)

    def test_resume_and_test_gate_check_frozen_inputs(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            locked = manifest(self.config, {"provider": "demo"})
            lock_record(out / "manifest.json", locked)
            with self.assertRaises(ValueError):
                lock_record(out / "manifest.json", seal({}))
            with self.assertRaises(FileNotFoundError):
                verify_freeze(out)
            dump(out / "archive.json", [])
            frozen = {"manifest_sha256": locked["sha256"], "archive_digest": digest([]),
                      "policies_digest": digest({})}
            dump(out / "frozen_v3.json", seal(frozen))
            self.assertEqual(verify_freeze(out), frozen)
            dump(out / "policies/new.json", {"version": 1})
            with self.assertRaisesRegex(ValueError, "policies"):
                verify_freeze(out)
            altered = read(out / "frozen_v3.json")
            altered["data"]["pool"] = ["late addition"]
            dump(out / "frozen_v3.json", altered)
            with self.assertRaisesRegex(ValueError, "digest"):
                unseal(out / "frozen_v3.json")
