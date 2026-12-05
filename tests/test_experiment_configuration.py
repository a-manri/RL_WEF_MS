import unittest

import numpy as np

from environments.EnergyWaterMG import EnergyWaterMG


class ExperimentConfigurationTests(unittest.TestCase):
    def test_microgrid_start_uses_configured_initial_states(self):
        microgrid = EnergyWaterMG(
            tank_capacity_m3=3.0,
            tank_minimum_m3=0.5,
            initial_tank_m3=2.0,
            battery_capacity_kwh=20.0,
            battery_minimum_kwh=2.0,
            initial_soc_kwh=12.0,
            initial_height_m=30.0,
        )

        observation = microgrid.start()

        np.testing.assert_allclose(observation, [2.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0])

    def test_microgrid_records_bus_side_grid_import_after_battery_dispatch(self):
        microgrid = EnergyWaterMG(
            battery_capacity_kwh=40.0,
            battery_minimum_kwh=20.0,
            initial_soc_kwh=21.0,
            battery_maximum_power_kw=4.0,
            discharging_efficiency=0.9,
        )
        microgrid.start()

        microgrid.next_step(
            np.array([0.0, 0.0]),
            np.array([3.0, 8.0]),
        )

        self.assertAlmostEqual(microgrid.grid_import_kw, 1.0)
        self.assertAlmostEqual(microgrid.grid_import_kwh, 1.0 / 6.0)
        self.assertAlmostEqual(microgrid.e_residual, -(1.0 / 0.9) / 6.0)

    def test_microgrid_records_no_grid_import_when_pv_and_battery_cover_load(self):
        microgrid = EnergyWaterMG(
            battery_capacity_kwh=40.0,
            battery_minimum_kwh=20.0,
            initial_soc_kwh=21.0,
            battery_maximum_power_kw=10.0,
        )
        microgrid.start()

        microgrid.next_step(
            np.array([0.0, 0.0]),
            np.array([8.0, 3.0]),
        )

        self.assertEqual(microgrid.grid_import_kw, 0.0)
        self.assertEqual(microgrid.grid_import_kwh, 0.0)

    def test_microgrid_imports_power_when_battery_is_at_minimum_soc(self):
        microgrid = EnergyWaterMG(
            battery_capacity_kwh=40.0,
            battery_minimum_kwh=20.0,
            initial_soc_kwh=20.0,
            battery_maximum_power_kw=100.0,
            discharging_efficiency=0.9,
        )
        microgrid.start()

        microgrid.next_step(
            np.array([0.0, 0.0]),
            np.array([3.0, 8.0]),
        )

        self.assertAlmostEqual(microgrid.grid_import_kw, 5.0)
        self.assertAlmostEqual(microgrid.grid_import_kwh, 5.0 / 6.0)
        self.assertAlmostEqual(microgrid.soe, 20.0)

    def test_microgrid_applies_configured_flow_limits(self):
        microgrid = EnergyWaterMG(
            tank_capacity_m3=3.0,
            tank_minimum_m3=0.5,
            initial_tank_m3=2.0,
            battery_capacity_kwh=20.0,
            battery_minimum_kwh=2.0,
            initial_soc_kwh=12.0,
            maximum_pump_flow_ls=0.2,
            maximum_irrigation_flow_ls=0.3,
        )
        microgrid.start()

        observation = microgrid.next_step(
            np.array([10.0, 10.0]),
            np.array([0.0, 0.0]),
        )

        self.assertAlmostEqual(observation[0], 2.0 + (0.2 - 0.3) * 600 / 1000)
        self.assertAlmostEqual(observation[1], 0.3 * 600 / 1000)

    def test_microgrid_limits_irrigation_to_available_water_mid_step(self):
        microgrid = EnergyWaterMG(
            tank_capacity_m3=2.0,
            tank_minimum_m3=1.0,
            initial_tank_m3=1.0644541,
        )
        microgrid.start()
        microgrid.drawdowns[0] = 1.0593779

        observation = microgrid.next_step(
            np.array([0.26583451, 1.0]),
            np.array([0.0, 0.0]),
        )

        expected_irrigation_volume = 1.0644541 - 1.0
        expected_irrigation_flow = expected_irrigation_volume * 1000 / 600
        self.assertAlmostEqual(microgrid.prev_Qps[0], 0.0)
        self.assertAlmostEqual(microgrid.prev_Qirrs[0], expected_irrigation_flow)
        self.assertAlmostEqual(
            microgrid.drawdown_pump_reduction_lps[0],
            0.26583451,
        )
        self.assertAlmostEqual(observation[0], 1.0)
        self.assertAlmostEqual(observation[1], expected_irrigation_volume)

    def test_microgrid_can_irrigate_with_water_pumped_during_same_step(self):
        microgrid = EnergyWaterMG(
            tank_capacity_m3=2.0,
            tank_minimum_m3=1.0,
            initial_tank_m3=1.0,
        )
        microgrid.start()

        observation = microgrid.next_step(
            np.array([0.5, 1.0]),
            np.array([0.0, 0.0]),
        )

        expected_volume = 0.5 * 600 / 1000
        self.assertAlmostEqual(microgrid.prev_Qps[0], 0.5)
        self.assertAlmostEqual(microgrid.prev_Qirrs[0], 0.5)
        self.assertAlmostEqual(observation[0], 1.0)
        self.assertAlmostEqual(observation[1], expected_volume)

    def test_microgrid_scales_pumping_to_keep_drawdown_within_limit(self):
        microgrid = EnergyWaterMG(
            tank_capacity_m3=100.0,
            tank_minimum_m3=1.0,
            initial_tank_m3=1.0,
            battery_capacity_kwh=1000.0,
            initial_soc_kwh=1000.0,
        )
        microgrid.start()

        for _ in range(100):
            observation = microgrid.next_step(
                np.array([1.0, 0.0]),
                np.array([0.0, 0.0]),
            )
            self.assertLessEqual(abs(observation[2]), 1.0 + 1e-8)
            if microgrid.drawdown_pump_reduction_lps[0] > 0.0:
                break
        else:
            self.fail("Drawdown limiter did not curtail pumping within 100 intervals.")

        self.assertGreater(microgrid.drawdown_pump_reduction_lps[0], 0.0)
        self.assertGreater(microgrid.prev_Qps[0], 0.0)
        self.assertLess(microgrid.prev_Qps[0], 1.0)
        self.assertAlmostEqual(observation[2], 1.0 - 1e-9, places=7)

    def test_microgrid_records_irrigation_curtailed_by_tank_availability(self):
        microgrid = EnergyWaterMG(
            tank_capacity_m3=2.0,
            tank_minimum_m3=1.0,
            initial_tank_m3=1.0644541,
        )
        microgrid.start()
        microgrid.drawdowns[0] = 1.0593779

        microgrid.next_step(
            np.array([0.26583451, 1.0]),
            np.array([0.0, 0.0]),
        )

        available_flow = (1.0644541 - 1.0) * 1000 / 600
        self.assertAlmostEqual(
            microgrid.water_limited_irrigation_lps[0],
            1.0 - available_flow,
        )


if __name__ == "__main__":
    unittest.main()
