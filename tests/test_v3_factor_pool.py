import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.v3.config import seal, unseal
from factorlab.v3.dsl import cs_zscore
from factorlab.v3.factor_pool import combine_scores, select_factors


def metric(ir, turnover, ic=0.02):
    return {"information_ratio": ir, "turnover": turnover,
            "decay_curve": {"1": {"n_days": 15, "rank_ic": ic, "rank_ic_std": 0.1}}}


class FactorPoolTests(unittest.TestCase):
    def test_dev_absolute_correlation_and_validation_tie_break(self):
        rng = np.random.default_rng(42)
        base = pd.DataFrame(rng.normal(size=(18, 70)))
        independent = pd.DataFrame(rng.normal(size=base.shape))
        frames = {"A": base, "B": -base, "C": independent, "D": independent * 4}
        valid = {k: metric(1, v, 0.03 if k in ("B", "A") else -0.05)
                 for k, v in zip(frames, [0.2, 0.1, 0.3, 0.4])}
        rows = [{"id": k, "metrics": valid[k]} for k in frames]
        cfg = {"research": {"selection_metric": "information_ratio", "correlation_limit": 0.65, "pool_size": 5}}
        selections = select_factors(rows, valid, frames, cfg)
        self.assertEqual(selections["best_single"]["ids"], ["B"])
        pd.testing.assert_frame_equal(combine_scores(selections["best_single"], frames), -base)
        ew = selections["orthogonal_pool_ew"]
        self.assertEqual(ew["ids"], ["B", "C"])
        self.assertLess(abs(ew["dev_rank_correlations"]["C"]["B"]), 0.65)
        expected = (cs_zscore(-base) + cs_zscore(independent)) / 2
        pd.testing.assert_frame_equal(combine_scores(ew, frames), expected)
        weighted = selections["orthogonal_pool_icir_ridge"]
        self.assertEqual(weighted["weights"], [1.0, 0.0])
        frames["C"].iloc[0] = np.nan
        pd.testing.assert_frame_equal(combine_scores(weighted, frames), cs_zscore(-base))
        self.assertTrue(combine_scores(ew, frames).iloc[0].isna().all())
        for key in valid:
            valid[key]["information_ratio"] = -1
        self.assertEqual(select_factors(rows, valid, frames, cfg)["orthogonal_pool_ew"]["ids"], ["B"])

    def test_tampered_pool_selection_fails_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen_v3.json"
            record = seal({"selected_factors": {"ids": ["A"], "weights": [1.0]}})
            path.write_text(json.dumps(record))
            self.assertEqual(unseal(path), record["data"])
            record["data"]["selected_factors"]["ids"][0] = "B"
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                unseal(path)
