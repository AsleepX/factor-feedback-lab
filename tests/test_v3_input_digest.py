"""The research stage receipt includes the observable prefix used by Qlib and the DSL."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from factorlab.v3.market_v3 import MarketV3
from test_v3_end_to_end_demo import fixture


class StageMarketDigestTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.days = fixture(self.data)
        self.market = MarketV3(self.data)
        self.end_pos = 280
        self.stage = self.days[[220, self.end_pos]]

    def put(self, code, field, pos, value):
        with (self.data / "features" / code.lower() / f"{field}.day.bin").open("r+b") as stream:
            stream.seek(4 * (1 + pos))  # The fixture's first calendar position is zero.
            stream.write(np.asarray(value, dtype="<f4").tobytes())

    def test_old_history_index_and_qlib_execution_inputs_change_receipt(self):
        # Even a former constituent can enter historical cross-sectional EWM inputs.
        self.market.spans.loc[self.market.spans.code == "SH600001", "end"] = self.days[75]
        before = self.market.input_digest(*self.stage)
        for code, field, pos in [("SH600000", "close", 50), ("SH600001", "open", 30),
                                 ("SH000300", "close", 60), ("SH600000", "factor", 270),
                                 ("SH600000", "change", 260), ("SH600000", "volume", self.end_pos)]:
            with self.subTest(code=code, field=field):
                self.put(code, field, pos, 123.)
                after = self.market.input_digest(*self.stage)
                self.assertNotEqual(before, after)
                before = after
        self.market.spans.loc[self.market.spans.code == "SH600001", "end"] = self.days[65]
        self.assertNotEqual(before, self.market.input_digest(*self.stage))

    def test_future_quote_membership_and_entry_are_invisible(self):
        before = self.market.input_digest(*self.stage)
        self.put("SH600000", "close", self.end_pos + 1, 123.)
        self.put("SH000300", "close", self.end_pos + 1, 123.)
        self.market.spans.loc[self.market.spans.code == "SH600001", "end"] = self.days[self.end_pos + 2]
        self.market.spans.loc[len(self.market.spans)] = ["FUTURE", self.days[self.end_pos + 1], self.days[-1]]
        with patch.object(self.market, "_prices", wraps=self.market._prices) as prices:
            self.assertEqual(before, self.market.input_digest(*self.stage))
            self.assertTrue(prices.called)
            for call in prices.call_args_list:
                code, field, pos, count = call.args
                self.assertNotEqual(code, "FUTURE")
                self.assertLessEqual(pos + count - 1, self.end_pos, (code, field))
