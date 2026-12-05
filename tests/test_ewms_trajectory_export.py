import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from run_ewms_new_tests import (
    build_scenarios,
    build_trajectory_frame,
    write_trajectory_csv,
)


class EWMSCapacityScenarioTests(unittest.TestCase):
    def test_scenarios_keep_operating_limits_and_aquifer_at_baseline(self):
        scenarios = build_scenarios()
        baseline = scenarios["baseline_85d"][1]
        constrained = scenarios["constrained_resources"][1]
        stress = scenarios["stress_test"][1]

        self.assertEqual(constrained.battery.capacity_kwh, 70.0)
        self.assertEqual(constrained.battery.initial_soc_kwh, 70.0)
        self.assertEqual(constrained.tank.capacity_m3, 3.5)
        self.assertEqual(constrained.tank.initial_m3, 2.1)
        self.assertEqual(
            constrained.crop.initial_soil_moisture,
            (0.249, 0.18, 0.18, 0.18, 0.18),
        )
        self.assertEqual(stress.battery.capacity_kwh, 40.0)
        self.assertEqual(stress.battery.initial_soc_kwh, 40.0)
        self.assertEqual(stress.tank.capacity_m3, 2.0)
        self.assertEqual(stress.tank.initial_m3, 1.2)
        self.assertEqual(
            stress.crop.initial_soil_moisture,
            (0.198, 0.18, 0.18, 0.18, 0.18),
        )
        for scenario in (constrained, stress):
            self.assertEqual(scenario.battery.minimum_soc_kwh, baseline.battery.minimum_soc_kwh)
            self.assertEqual(scenario.battery.maximum_power_kw, baseline.battery.maximum_power_kw)
            self.assertEqual(scenario.tank.minimum_m3, baseline.tank.minimum_m3)
            self.assertEqual(scenario.tank.maximum_pump_flow_ls, baseline.tank.maximum_pump_flow_ls)
            self.assertEqual(
                scenario.tank.maximum_irrigation_flow_ls,
                baseline.tank.maximum_irrigation_flow_ls,
            )
            self.assertEqual(scenario.aquifer, baseline.aquifer)


class TenMinuteTrajectoryExportTests(unittest.TestCase):
    def setUp(self):
        self.total_days = 1
        self.initial_soil = np.array([0.249, 0.18, 0.18, 0.18, 0.18])
        self.soil_history = np.repeat(self.initial_soil[None, :], 144, axis=0)
        observations = np.zeros((145, 7), dtype=float)
        observations[0] = [2.1, 0.0, 0.0, 0.0, 70.0, 0.0, 0.0]
        observations[1:] = [2.2, 0.6, 0.4, 1.3, 69.8, 0.01, 1.0]
        self.mg_data = {
            "mg_obs": observations,
            "mg_dis": np.tile([0.8, 0.25], (144, 1)),
            "mg_actions": np.tile([0.5, 0.3], (144, 1)),
            "mg_executed_actions": np.tile([0.4, 0.2], (144, 1)),
            "mg_drawdown_pump_reduction_lps": np.full(144, 0.1),
            "mg_water_limited_irrigation_lps": np.full(144, 0.1),
            "mg_grid_import_kw": np.full(144, 0.5),
            "mg_grid_import_kwh": np.full(144, 1.0 / 12.0),
        }
        self.crop_data = {
            "initial_soil_moisture": self.initial_soil,
            "ET0": np.array([4.2]),
            "precipitation_mm": np.array([0.5]),
            "v_reqs": np.array([12.0]),
            "actual_crop_et_mm": np.array([3.1]),
            "potential_crop_et_mm": np.array([3.8]),
            "days_since_plantation": np.array([10]),
        }
        self.soil_data = {"soil_moisture_10min": self.soil_history}

    def test_frame_aligns_initial_state_actions_and_daily_values(self):
        frame = build_trajectory_frame(
            self.mg_data,
            self.crop_data,
            self.soil_data,
            self.total_days,
        )

        self.assertEqual(len(frame), 145)
        self.assertTrue(np.isnan(frame.loc[0, "commanded_pump_flow_lps"]))
        self.assertEqual(frame.loc[0, "battery_soc_kwh"], 70.0)
        self.assertEqual(frame.loc[1, "simulation_day"], 1)
        self.assertEqual(frame.loc[1, "interval_in_day"], 1)
        self.assertEqual(frame.loc[1, "commanded_pump_flow_lps"], 0.5)
        self.assertEqual(frame.loc[1, "executed_pump_flow_lps"], 0.4)
        self.assertEqual(frame.loc[1, "drawdown_pump_reduction_lps"], 0.1)
        self.assertAlmostEqual(frame.loc[1, "drawdown_pump_reduction_m3"], 0.06)
        self.assertEqual(frame.loc[1, "tank_water_limited_irrigation_lps"], 0.1)
        self.assertAlmostEqual(frame.loc[1, "tank_water_limited_irrigation_m3"], 0.06)
        self.assertEqual(frame.loc[1, "pv_generation_kw"], 0.8)
        self.assertTrue(np.isnan(frame.loc[0, "grid_import_kw"]))
        self.assertEqual(frame.loc[1, "grid_import_kw"], 0.5)
        self.assertAlmostEqual(frame.loc[1, "grid_import_kwh"], 1.0 / 12.0)
        self.assertEqual(frame.loc[144, "interval_in_day"], 144)
        self.assertEqual(frame.loc[144, "daily_ET0_mm"], 4.2)
        self.assertEqual(frame.loc[144, "soil_moisture_theta_top_to_bottom_0"], 0.249)

    def test_csv_writer_creates_controller_specific_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = write_trajectory_csv(
                "constrained_resources",
                "WMS RL + EMS MPC",
                self.mg_data,
                self.crop_data,
                self.soil_data,
                self.total_days,
                Path(temporary_directory),
            )

            self.assertEqual(path.name, "rl_mpc.csv")
            loaded = pd.read_csv(path)
            self.assertEqual(len(loaded), 145)
            self.assertEqual(loaded.loc[144, "simulation_step"], 144)


if __name__ == "__main__":
    unittest.main()
