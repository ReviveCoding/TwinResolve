import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tools.verify_transformer import REFERENCE, check_results


class TransformerResultsTests(unittest.TestCase):
    def test_registered_controls_and_rank4_are_checked(self):
        self.assertEqual(check_results(REFERENCE).shape, (3, 2))
        rows = pd.read_csv(REFERENCE, keep_default_na=False)
        with TemporaryDirectory() as tmp:
            result = Path(tmp) / "results.csv"
            for name in ("null", "rank4"):
                with self.subTest(intervention=name):
                    changed = rows.copy()
                    changed.loc[changed.intervention.eq(name), "effect_MAE_A"] += 0.1
                    changed.to_csv(result, index=False)
                    with self.assertRaises(AssertionError):
                        check_results(result)
