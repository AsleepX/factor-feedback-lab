import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import v3_matrix
from factorlab.experiment import dump
from factorlab.v3.config import seal


class MatrixTests(unittest.TestCase):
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
