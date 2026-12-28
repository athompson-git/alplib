import os
import sys
import unittest

import numpy as np

try:
    from alplib.constants import M_E
    from alplib.fluxes import (
        FluxComptonIsotropic,
        FluxPrimakoffIsotropic,
        _target_photon_sigma_mev,
    )
    from alplib.materials import Material
except ModuleNotFoundError:
    _repo_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _added_path = _repo_parent not in sys.path
    if _added_path:
        sys.path.insert(0, _repo_parent)
    try:
        from alplib.constants import M_E
        from alplib.fluxes import (
            FluxComptonIsotropic,
            FluxPrimakoffIsotropic,
            _target_photon_sigma_mev,
        )
        from alplib.materials import Material
    finally:
        if _added_path and _repo_parent in sys.path:
            sys.path.remove(_repo_parent)


class TestIsotropicFluxAttenuationCoverage(unittest.TestCase):
    def setUp(self):
        self._rng_state = np.random.get_state()

    def tearDown(self):
        np.random.set_state(self._rng_state)

    def test_primakoff_at_and_above_upper_endpoint(self):
        flux_ok = FluxPrimakoffIsotropic(
            photon_flux=[[100_000.0, 1.0]],
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
        )
        flux_ok.simulate()
        self.assertEqual(len(flux_ok.axion_flux), 1)
        self.assertTrue(np.isfinite(flux_ok.axion_flux[0]))
        self.assertGreater(flux_ok.axion_flux[0], 0.0)
        flux_ok.propagate()
        self.assertTrue(np.all(np.isfinite(flux_ok.decay_axion_weight)))
        self.assertTrue(np.all(np.isfinite(flux_ok.scatter_axion_weight)))

        flux_oob = FluxPrimakoffIsotropic(
            photon_flux=[[100_001.0, 1.0]],
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
        )
        with self.assertRaises(ValueError) as ctx:
            flux_oob.simulate()
        msg = str(ctx.exception)
        self.assertIn("W", msg)
        self.assertIn("100001", msg)
        self.assertIn("0.001", msg)
        self.assertIn("100000", msg)

    def test_compton_at_and_above_upper_endpoint(self):
        np.random.seed(42)
        flux_ok = FluxComptonIsotropic(
            photon_flux=[[100_000.0, 1.0]],
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
            n_samples=100,
        )
        flux_ok.simulate()
        weights = np.asarray(flux_ok.axion_flux, dtype=float)
        self.assertEqual(len(weights), 100)
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertGreater(np.sum(weights), 0.0)
        flux_ok.propagate()
        self.assertTrue(np.all(np.isfinite(flux_ok.decay_axion_weight)))
        self.assertTrue(np.all(np.isfinite(flux_ok.scatter_axion_weight)))

        np.random.seed(42)
        flux_oob = FluxComptonIsotropic(
            photon_flux=[[100_001.0, 1.0]],
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
            n_samples=100,
        )
        with self.assertRaises(ValueError) as ctx:
            flux_oob.simulate()
        msg = str(ctx.exception)
        self.assertIn("W", msg)
        self.assertIn("100001", msg)
        self.assertIn("0.001", msg)
        self.assertIn("100000", msg)

    def test_zero_weight_rows_skipped_outside_table(self):
        flux_p = FluxPrimakoffIsotropic(
            photon_flux=[[100_001.0, 0.0], [0.0005, 0.0]],
            target=Material("W"),
            axion_mass=1e-4,
            axion_coupling=1e-3,
        )
        flux_p.simulate()
        self.assertEqual(flux_p.axion_energy, [])
        self.assertEqual(flux_p.axion_flux, [])

        np.random.seed(42)
        flux_c = FluxComptonIsotropic(
            photon_flux=[[100_001.0, 0.0], [0.0005, 0.0]],
            target=Material("W"),
            axion_mass=1e-4,
            axion_coupling=1e-3,
            n_samples=100,
        )
        flux_c.simulate()
        self.assertEqual(flux_c.axion_energy, [])
        self.assertEqual(flux_c.axion_flux, [])

    def test_at_and_below_lower_endpoint(self):
        flux_p_ok = FluxPrimakoffIsotropic(
            photon_flux=[[0.001, 1.0]],
            target=Material("W"),
            axion_mass=1e-4,
            axion_coupling=1e-3,
        )
        flux_p_ok.simulate()
        self.assertEqual(len(flux_p_ok.axion_flux), 1)
        self.assertTrue(np.isfinite(flux_p_ok.axion_flux[0]))

        flux_p_low = FluxPrimakoffIsotropic(
            photon_flux=[[0.0005, 1.0]],
            target=Material("W"),
            axion_mass=1e-4,
            axion_coupling=1e-3,
        )
        with self.assertRaises(ValueError) as ctx_p:
            flux_p_low.simulate()
        self.assertIn("W", str(ctx_p.exception))
        self.assertIn("0.0005", str(ctx_p.exception))
        self.assertIn("0.001", str(ctx_p.exception))

        np.random.seed(42)
        flux_c_ok = FluxComptonIsotropic(
            photon_flux=[[0.001, 1.0]],
            target=Material("W"),
            axion_mass=1e-4,
            axion_coupling=1e-3,
            n_samples=50,
        )
        flux_c_ok.simulate()
        weights_c = np.asarray(flux_c_ok.axion_flux, dtype=float)
        self.assertEqual(len(weights_c), 50)
        self.assertTrue(np.all(np.isfinite(weights_c)))

        np.random.seed(42)
        flux_c_low = FluxComptonIsotropic(
            photon_flux=[[0.0005, 1.0]],
            target=Material("W"),
            axion_mass=1e-4,
            axion_coupling=1e-3,
            n_samples=50,
        )
        with self.assertRaises(ValueError) as ctx_c:
            flux_c_low.simulate()
        self.assertIn("W", str(ctx_c.exception))
        self.assertIn("0.0005", str(ctx_c.exception))
        self.assertIn("0.001", str(ctx_c.exception))

    def test_exact_threshold_rows_inside_and_outside_table(self):
        for ma in (0.001, 0.0001):
            flux_p = FluxPrimakoffIsotropic(
                photon_flux=[[ma, 1.0]],
                target=Material("W"),
                axion_mass=ma,
                axion_coupling=1e-3,
            )
            flux_p.simulate()
            self.assertEqual(flux_p.axion_energy, [])
            self.assertEqual(flux_p.axion_flux, [])
            flux_p.propagate()
            self.assertEqual(len(flux_p.decay_axion_weight), 0)
            self.assertEqual(len(flux_p.scatter_axion_weight), 0)

            np.random.seed(42)
            eg_compton_thresh = ma + ma**2 / (2.0 * M_E)
            flux_c = FluxComptonIsotropic(
                photon_flux=[[eg_compton_thresh, 1.0]],
                target=Material("W"),
                axion_mass=ma,
                axion_coupling=1e-3,
                n_samples=50,
            )
            flux_c.simulate()
            self.assertEqual(flux_c.axion_energy, [])
            self.assertEqual(flux_c.axion_flux, [])
            flux_c.propagate()
            self.assertEqual(len(flux_c.decay_axion_weight), 0)
            self.assertEqual(len(flux_c.scatter_axion_weight), 0)

    def test_subthreshold_nonzero_rows_outside_table_are_skipped(self):
        flux_p_low = FluxPrimakoffIsotropic(
            photon_flux=[[0.0005, 1.0]],
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
        )
        flux_p_low.simulate()
        self.assertEqual(flux_p_low.axion_flux, [])

        flux_p_high = FluxPrimakoffIsotropic(
            photon_flux=[[100_001.0, 1.0]],
            target=Material("W"),
            axion_mass=200_000.0,
            axion_coupling=1e-3,
        )
        flux_p_high.simulate()
        self.assertEqual(flux_p_high.axion_flux, [])

        flux_c_low = FluxComptonIsotropic(
            photon_flux=[[0.0005, 1.0]],
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
            n_samples=50,
        )
        flux_c_low.simulate()
        self.assertEqual(flux_c_low.axion_flux, [])

        flux_c_high = FluxComptonIsotropic(
            photon_flux=[[100_001.0, 1.0]],
            target=Material("W"),
            axion_mass=1000.0,
            axion_coupling=1e-3,
            n_samples=50,
        )
        flux_c_high.simulate()
        self.assertEqual(flux_c_high.axion_flux, [])

    def test_multi_row_spectrum_mixed_valid_zero_weight_and_subthreshold(self):
        spectrum = [
            [0.0005, 1.0],
            [10.0, 2.0],
            [100_000.0, 1.0],
            [100_001.0, 0.0],
        ]
        flux_p = FluxPrimakoffIsotropic(
            photon_flux=spectrum,
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
        )
        flux_p.simulate()
        self.assertEqual(len(flux_p.axion_flux), 2)
        self.assertTrue(np.all(np.isfinite(flux_p.axion_flux)))

        np.random.seed(42)
        flux_c = FluxComptonIsotropic(
            photon_flux=spectrum,
            target=Material("W"),
            axion_mass=0.1,
            axion_coupling=1e-3,
            n_samples=25,
        )
        flux_c.simulate()
        self.assertEqual(len(flux_c.axion_flux), 50)
        self.assertTrue(np.all(np.isfinite(flux_c.axion_flux)))

    def test_material_specific_endpoint_nai(self):
        flux_ok = FluxPrimakoffIsotropic(
            photon_flux=[[10_000.0, 1.0]],
            target=Material("NaI"),
            axion_mass=0.1,
            axion_coupling=1e-3,
        )
        flux_ok.simulate()
        self.assertEqual(len(flux_ok.axion_flux), 1)
        self.assertTrue(np.isfinite(flux_ok.axion_flux[0]))

        flux_oob = FluxPrimakoffIsotropic(
            photon_flux=[[10_001.0, 1.0]],
            target=Material("NaI"),
            axion_mass=0.1,
            axion_coupling=1e-3,
        )
        with self.assertRaises(ValueError) as ctx:
            flux_oob.simulate()
        msg = str(ctx.exception)
        self.assertIn("NaI", msg)
        self.assertIn("10001", msg)
        self.assertIn("10000", msg)

    def test_custom_cross_section_without_pe_data_raises_value_error(self):
        class CustomXS:
            mat_name = "CustomMat"

            def sigma_mev(self, energy):
                return 0.0

        with self.assertRaises(ValueError) as ctx:
            _target_photon_sigma_mev(CustomXS(), 123.0)
        msg = str(ctx.exception)
        self.assertIn("CustomMat", msg)
        self.assertIn("123.0", msg)


if __name__ == "__main__":
    unittest.main()
