import argparse
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from environments.SimuEnv import SimuEnv
from environments.WMS_policies import MPCIrrigationPolicy
from run_ewms_new_tests import (
    BASELINE_DAYS,
    build_scenarios,
    parse_et0_season,
    run_ideal_reference,
    validate_et0_seasons,
)


class ET0SeasonConfigurationTests(unittest.TestCase):
    def test_season_parser_accepts_year_and_start_day(self):
        self.assertEqual(parse_et0_season("2018:120"), (2018, 120))

    def test_season_parser_rejects_malformed_and_out_of_range_values(self):
        for value in ("2018", "2018:day", "2018:0", "2018:366"):
            with self.subTest(value=value), self.assertRaises(
                argparse.ArgumentTypeError
            ):
                parse_et0_season(value)

    def test_scenarios_share_the_selected_season_and_keep_85_day_horizon(self):
        scenarios = build_scenarios(2017, 120)

        self.assertEqual(len(scenarios), 3)
        for _, config in scenarios.values():
            self.assertEqual(config.year, 2017)
            self.assertEqual(config.initial_day_of_year, 120)
            self.assertEqual(config.total_days, BASELINE_DAYS)

    def test_climate_season_validation_checks_available_year_and_day(self):
        validate_et0_seasons([(2018, 295)])

        with self.assertRaisesRegex(ValueError, "complete 85-day climate window"):
            validate_et0_seasons([(1900, 120)])

    def test_ideal_reference_uses_selected_weather_window(self):
        baseline = build_scenarios()["baseline_85d"][1]

        canonical = run_ideal_reference(baseline)
        alternate = run_ideal_reference(
            replace(baseline, initial_day_of_year=120)
        )

        self.assertEqual(alternate["et0_year"], 2018)
        self.assertEqual(alternate["et0_start_doy"], 120)
        self.assertNotEqual(
            canonical["stage_actual_et_mm"],
            alternate["stage_actual_et_mm"],
        )

    def test_simulation_start_rejects_missing_climate_day(self):
        simulation = SimuEnv.__new__(SimuEnv)
        simulation.init_year = 2018
        simulation.global_weather_data = pd.DataFrame(
            {"year": [2018], "doy": [295]}
        )

        with self.assertRaisesRegex(ValueError, "year 2018, day 120"):
            simulation.start(120)

    def test_mpc_weather_forecast_wraps_from_day_365_to_day_1(self):
        policy = MPCIrrigationPolicy.__new__(MPCIrrigationPolicy)
        policy.year = 2019
        policy.horizon = 7
        policy.weather_data = pd.DataFrame(
            {
                "ET_0": np.arange(1, 366),
                "precipitation": np.arange(1, 366),
            },
            index=np.arange(1, 366),
        )

        et_history, precipitation, forecast_doys = policy._weather_window(360)

        self.assertEqual(forecast_doys, [360, 361, 362, 363, 364, 365, 1])
        np.testing.assert_array_equal(et_history, np.arange(353, 360))
        np.testing.assert_array_equal(
            precipitation,
            np.array([360, 361, 362, 363, 364, 365, 1]),
        )


if __name__ == "__main__":
    unittest.main()
