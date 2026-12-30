import unittest

import numpy as np

from exoml.iatson.centroids import detrend_centroids


class TestCentroids(unittest.TestCase):
    def test_same_values_as_the_networks_were_trained_with(self):
        time = np.arange(12) * 0.02
        offsets = np.array([0.5, -1.2, 0.8, 1.5, -0.3, 0.2, -2.0, 1.1, 0.9, -0.7, 0.4, 1.3])
        # LcbuilderHelper.detrend with wotan 1.9
        expected = [0.7692307692, -1.3513558233, 0.9009038822, 1.8079582917, -0.3615916583, 0.2028799132,
                    -2.2168401928, 1.219262106, 1.0718364437, -0.8336505673, 0.6153846154, 3.25]
        np.testing.assert_allclose(detrend_centroids(time, offsets, 0.1), expected, rtol=1e-8)

    def test_missing_values_stay_missing(self):
        time = np.arange(20) * 0.02
        offsets = np.where(np.arange(20) % 2, 1.0, -0.5)
        offsets[5] = np.nan
        detrended = detrend_centroids(time, offsets, 0.1)
        self.assertTrue(np.isnan(detrended[5]))
        self.assertEqual(1, np.isnan(detrended).sum())
