"""Exercise the complete CLI against a local Qlib binary fixture without a model."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from factorlab.experiment import dump, read
from factorlab.v3.cli import main
from factorlab.v3.replay import verify_replay


def fixture(root):
    dates = pd.bdate_range("2018-01-02", periods=420)
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    (root / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d"))+"\n")
    rng = np.random.default_rng(20)
    codes = [f"SH600{i:03d}" for i in range(15)]
    (root / "instruments/csi300.txt").write_text("".join(
        f"{code}\t{dates[0]:%Y-%m-%d}\t{dates[-1]:%Y-%m-%d}\n" for code in codes))
    for code in [*codes, "SH000300"]:
        p = root / "features" / code.lower()
        p.mkdir(parents=True)
        returns = np.clip(rng.normal(.0002,.013,len(dates)), -.08,.08)
        price = 10*np.cumprod(1+returns)
        fields = dict(close=price, open=price*(1-returns/3), high=price*1.01, low=price*.99,
                      volume=rng.uniform(1e5,2e6,len(dates)), factor=np.ones(len(dates)), change=returns)
        for name, data in fields.items():
            np.r_[0,data].astype("<f4").tofile(p / f"{name}.day.bin")
    return dates


class OfflineWorkflow(unittest.TestCase):
    def test_run_and_zero_model_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data, out, replay = base/"data", base/"demo", base/"replay"
            days = fixture(data)
            cfg = read(Path(__file__).resolve().parents[1] / "configs/v3_demo.json")
            for key in ("market_fingerprint", "index_close_sha256"):
                cfg.pop(key)
            for name, (lo,hi) in zip(cfg["periods"], [(100,135),(150,178),(300,346)]):
                cfg["periods"][name] = list(days[[lo,hi]].strftime("%Y-%m-%d"))
            cfg["portfolio"].update(topk=5,n_drop=2)
            cfg_path = base/"config.json"
            dump(cfg_path, cfg)
            main(["run","--provider","demo","--config",str(cfg_path),"--data",str(data),"--output",str(out)])
            with patch("factorlab.v3.cli.create_provider",side_effect=AssertionError("model access on replay")):
                main(["replay","--data",str(data),"--evidence",str(out),"--output",str(replay)])
            self.assertTrue(read(replay/"verification.json")["matched"])
            self.assertEqual(set(read(out/"stress.json")["scenarios"]), {"1x","2x","3x"})
            accounts = read(out/"accounts.json")
            self.assertEqual(len(accounts), 5)
            self.assertTrue(accounts["Full_Agent_Team"]["sessions"])
            altered = deepcopy(accounts)
            altered["Full_Agent_Team"]["nav"][1]["nav"] += .01
            dump(replay/"accounts.json", altered)
            with self.assertRaisesRegex(ValueError, "receipt mismatch|accounts.json"):
                verify_replay(out,replay)
