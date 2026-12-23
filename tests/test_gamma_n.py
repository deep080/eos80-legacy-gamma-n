"""Check the Python port against the EOS-80 / gamma_n check values."""
import unittest

import numpy as np

from eos80_legacy_gamma_n import gamma_n
from eos80_legacy_gamma_n.core import _adiabatic_lapse_rate, _pt, _sigma

# eos80_legacy_gamma_n_check_function.m (long = 187.317, lat = -41.6667)
SP = [35.066, 35.086, 35.089, 35.078, 35.025, 34.851, 34.696, 34.572, 34.531, 34.509,
      34.496, 34.452, 34.458, 34.456, 34.488, 34.536, 34.579, 34.612, 34.642, 34.657,
      34.685, 34.707, 34.72, 34.729]
T = [12.25, 12.21, 12.09, 11.99, 11.69, 10.54, 9.35, 8.36, 7.86, 7.43, 6.87, 6.04, 5.5,
     4.9, 4.04, 3.29, 2.78, 2.45, 2.211, 2.011, 1.894, 1.788, 1.554, 1.38]
P = [1.0, 48.0, 97.0, 145.0, 194.0, 291.0, 388.0, 485.0, 581.0, 678.0, 775.0, 872.0,
     969.0, 1066.0, 1260.0, 1454.0, 1647.0, 1841.0, 2020.0, 2216.0, 2413.0, 2611.0,
     2878.0, 3000.0]
KNOWN = [26.657202583296442, 26.682830469203406, 26.710963096615604, 26.723242299110460,
         26.741488538021695, 26.825445912051336, 26.918689217252997, 26.989761790054338,
         27.039067923101946, 27.089143151019517, 27.166567035269665, 27.260376554533835,
         27.343619695291586, 27.421578895148251, 27.557338511940429, 27.698188932980081,
         27.798443363873236, 27.866285802482334, 27.920185440895871, 27.959264296723756,
         27.997866000490600, 28.031679411184577, 28.079958980601589, 28.117372360538731]


class TestCheckValues(unittest.TestCase):
    def test_eos80_helper_check_values(self):
        one = np.array([1.0])
        forty = np.array([40.0])
        ten_k = np.array([10000.0])
        zero = np.array([0.0])
        self.assertAlmostEqual(_adiabatic_lapse_rate(forty, forty, ten_k)[0],
                               3.255976e-4, places=10)
        self.assertAlmostEqual(_pt(forty, forty, ten_k, zero)[0], 36.89073, places=5)
        self.assertAlmostEqual(_sigma(forty, forty, ten_k)[0], 59.82037, places=5)

    def test_gamma_n_check_profile(self):
        g = gamma_n(SP, T, P, 187.317, -41.6667)
        self.assertEqual(np.shape(g), (len(SP),))
        self.assertTrue(np.all(np.abs(g - np.asarray(KNOWN)) <= 1e-6))

    def test_gamma_n_check_profile_2d(self):
        sp = np.asarray(SP).reshape(4, 6)
        t = np.asarray(T).reshape(4, 6)
        p = np.asarray(P).reshape(4, 6)
        g = gamma_n(sp, t, p, 187.317, -41.6667)
        self.assertEqual(g.shape, (4, 6))
        np.testing.assert_allclose(g, np.asarray(KNOWN).reshape(4, 6), atol=1e-6)


class TestInputHandling(unittest.TestCase):
    def test_negative_longitude_equivalence(self):
        g1 = gamma_n(35.066, 12.25, 1.0, 187.317, -41.6667)
        g2 = gamma_n(35.066, 12.25, 1.0, -172.683, -41.6667)
        self.assertAlmostEqual(float(g1), float(g2), places=12)
        self.assertAlmostEqual(float(g1), KNOWN[0], places=12)

    def test_negative_pressure_clamped_to_surface(self):
        g0 = gamma_n(35.066, 12.25, 0.0, 187.317, -41.6667)
        gm = gamma_n(35.066, 12.25, -0.5, 187.317, -41.6667)
        self.assertAlmostEqual(float(g0), float(gm), places=12)

    def test_out_of_range_gives_nan(self):
        self.assertTrue(np.isnan(gamma_n(35.0, 10.0, 1.0, 187.0, -85.0)))
        self.assertTrue(np.isnan(gamma_n(-1.0, 10.0, 1.0, 187.0, -41.0)))
        self.assertTrue(np.isnan(gamma_n(35.0, 10.0, 20000.0, 187.0, -41.0)))
        self.assertTrue(np.isnan(gamma_n(35.0, 10.0, 1.0, 187.0, 70.0)))
        with self.assertRaises(ValueError):
            gamma_n(35.0, 10.0, -2.0, 187.0, -41.0)
        with self.assertRaises(ValueError):
            gamma_n([35.0, 34.5], [10.0], [1.0, 1.0], 187.0, -41.0)

    def test_teos10_wrapper(self):
        try:
            import gsw
        except ImportError:
            self.skipTest("gsw is not installed (pip install '.[teos10]')")
        lon, lat = 187.317, -41.6667
        sp, t, p = 35.066, 12.25, 1.0
        sa = gsw.SA_from_SP(sp, p, lon, lat)
        ct = gsw.CT_from_t(sa, t, p)
        from eos80_legacy_gamma_n import gamma_n_from_SA_CT

        g = gamma_n_from_SA_CT(sa, ct, p, lon, lat)
        self.assertAlmostEqual(float(g), KNOWN[0], places=10)


if __name__ == "__main__":
    unittest.main()
