import unittest

import numpy as np
import pandas as pd

from audit_ewms_constraint_respect import audit_trajectory


class ConstraintRespectAuditTests(unittest.TestCase):
    def test_detects_within_step_tank_shortfall_and_drawdown_cutoff(self):
        rows = 145
        tank = np.full(rows, 1.0)
        tank[0] = 1.05
        drawdown = np.zeros(rows)
        drawdown[1] = 0.9
        drawdown[2] = 1.1
        commanded_pump = np.full(rows, np.nan)
        executed_pump = np.full(rows, np.nan)
        commanded_irrigation = np.full(rows, np.nan)
        executed_irrigation = np.full(rows, np.nan)
        drawdown_pump_reduction = np.zeros(rows)
        water_limited_irrigation = np.zeros(rows)
        commanded_pump[1:] = 0.0
        executed_pump[1:] = 0.0
        commanded_irrigation[1:] = 0.0
        executed_irrigation[1:] = 0.0
        commanded_irrigation[1] = 0.2
        executed_irrigation[1] = 0.2
        commanded_pump[2] = 0.3
        executed_pump[2] = 0.2
        commanded_irrigation[2] = 0.3
        executed_irrigation[2] = 0.2
        drawdown_pump_reduction[2] = 0.1
        water_limited_irrigation[2] = 0.1
        commanded_pump[3] = 0.4
        drawdown_pump_reduction[3] = 0.4

        frame = pd.DataFrame(
            {
                "simulation_step": np.arange(rows),
                "simulation_day": np.r_[0, np.ones(144, dtype=int)],
                "interval_in_day": np.r_[0, np.arange(1, 145)],
                "tank_volume_m3": tank,
                "battery_soc_kwh": np.full(rows, 5.0),
                "drawdown_m": drawdown,
                "commanded_pump_flow_lps": commanded_pump,
                "executed_pump_flow_lps": executed_pump,
                "commanded_irrigation_flow_lps": commanded_irrigation,
                "executed_irrigation_flow_lps": executed_irrigation,
                "drawdown_pump_reduction_lps": drawdown_pump_reduction,
                "tank_water_limited_irrigation_lps": water_limited_irrigation,
            }
        )
        config = {
            "total_days": 1,
            "tank": {
                "minimum_m3": 1.0,
                "capacity_m3": 3.0,
                "maximum_pump_flow_ls": 1.0,
                "maximum_irrigation_flow_ls": 1.0,
            },
            "battery": {
                "minimum_soc_kwh": 2.0,
                "capacity_kwh": 10.0,
                "maximum_power_kw": 100.0,
                "charging_efficiency": 0.85,
                "discharging_efficiency": 1.15,
            },
        }

        summary, events = audit_trajectory(
            frame,
            "stress_test",
            "WMS RL + EMS RL",
            config,
        )

        self.assertEqual(summary["tank_water_shortfall_intervals"], 1)
        self.assertAlmostEqual(
            summary["maximum_tank_water_shortfall_m3"],
            0.07,
            places=6,
        )
        self.assertEqual(summary["drawdown_cutoff_commanded_intervals"], 1)
        self.assertEqual(summary["drawdown_interlock_violations"], 0)
        self.assertEqual(summary["drawdown_state_limit_violations"], 1)
        self.assertEqual(summary["drawdown_pump_limited_intervals"], 2)
        self.assertAlmostEqual(summary["total_drawdown_pump_reduction_m3"], 0.30)
        self.assertEqual(summary["tank_water_limited_irrigation_intervals"], 1)
        self.assertAlmostEqual(
            summary["total_tank_water_limited_irrigation_m3"],
            0.06,
        )
        self.assertEqual(summary["tank_empty_cutoff_violations"], 0)
        self.assertEqual(summary["tank_state_bound_violations"], 0)
        self.assertEqual(summary["battery_state_bound_violations"], 0)
        self.assertEqual(summary["pump_flow_limit_violations"], 0)
        self.assertEqual(summary["irrigation_flow_limit_violations"], 0)
        self.assertEqual(
            {event["event_type"] for event in events},
            {
                "tank_water_shortfall",
                "drawdown_pump_cutoff",
                "drawdown_pump_limit",
                "tank_water_limited_irrigation",
            },
        )
        drawdown_event = next(
            event for event in events if event["event_type"] == "drawdown_pump_limit"
        )
        irrigation_event = next(
            event
            for event in events
            if event["event_type"] == "tank_water_limited_irrigation"
        )
        self.assertAlmostEqual(drawdown_event["drawdown_pump_reduction_lps"], 0.1)
        self.assertAlmostEqual(drawdown_event["drawdown_pump_reduction_m3"], 0.06)
        self.assertAlmostEqual(
            irrigation_event["tank_water_limited_irrigation_m3"],
            0.06,
        )


if __name__ == "__main__":
    unittest.main()
