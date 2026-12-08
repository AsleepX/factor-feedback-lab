from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from factorlab.experiment import digest, dump, read
from factorlab.v3.config import lock_record, manifest, seal, unseal, validate, verify_freeze


class ExperimentProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = read(Path(__file__).resolve().parents[1] / "configs/v3_w3_main.json")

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
