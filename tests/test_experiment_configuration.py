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


if __name__ == "__main__":
    unittest.main()
