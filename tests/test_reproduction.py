"""Check duplicate-session weighting, uneven panel sizes, and exact geometry-invariant outputs."""
import unittest
import numpy as np

from twinresolve.__main__ import STUDIES, load_study
from twinresolve.field import session_weights


class RegressionTests(unittest.TestCase):
    def test_equal_weight_per_session(self):
        sessions = np.array([3, 4, 4, 3, 4, 7])
        weights = session_weights(sessions)
        totals = [weights[sessions == value].sum() for value in np.unique(sessions)]
        np.testing.assert_allclose(totals, np.full(3, 2.0))

    def test_tail_loss_with_unequal_noncontiguous_cases(self):
        module = load_study(STUDIES / 'metered/twin_dispatch_revision/verify.py')
        meta = np.array([[2, 9], [1, 8], [2, 4], [2, 9]])
        output = np.zeros((4, 12))
        reference = np.zeros_like(output)
        reference[:, 4:] = np.arange(32).reshape(4, 8)
        scores = module.scores(output, reference, meta)
        # Panel 1 contains one 8-value case. Panel 2 has cases of sizes 8 and 16.
        np.testing.assert_allclose(scores[:, 3], [15, (23 + (30 + 31) / 2) / 2])
        np.testing.assert_array_equal(scores[:, :3], np.zeros((2, 3)))


if __name__ == '__main__':
    unittest.main()
