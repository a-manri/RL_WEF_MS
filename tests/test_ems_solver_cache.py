import unittest
from unittest import mock

import numpy as np

from environments.EMS_policies import MPCPumpingPolicy


class FixedForecast:
    def __init__(self, value: float):
        self.value = value

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        return np.full(horizon, self.value, dtype=float)


class MPCPumpingPolicySolverCacheTests(unittest.TestCase):
    def create_policy(self) -> MPCPumpingPolicy:
        policy = MPCPumpingPolicy(
            FixedForecast(0.7),
            FixedForecast(0.25),
            days_ahead=0,
        )
        policy.init_buffer(np.zeros(288), np.full(288, 0.25))
        return policy

    def test_reuses_solver_for_repeated_horizon_with_new_parameters(self):
        policy = self.create_policy()
        observation = np.array([3.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0])

        with mock.patch.object(
            policy, "_build_solver", wraps=policy._build_solver
        ) as build_solver:
            first_action = policy.get_action(
                np.array([0.05]), observation.copy(), np.array([0.7, 0.25])
            )
            second_action = policy.get_action(
                np.array([0.04]), observation.copy(), np.array([0.6, 0.3])
            )

        build_solver.assert_called_once_with(144)
        self.assertEqual(set(policy._solver_cache), {144})
        self.assertTrue(np.all(np.isfinite(first_action)))
        self.assertTrue(np.all(np.isfinite(second_action)))

    def test_caches_distinct_horizons_as_the_day_advances(self):
        policy = self.create_policy()
        observation = np.array([3.0, 0.0, 0.0, 0.0, 100.0, 0.0, 142.0])
        actions = []

        for interval in (142, 143):
            observation[6] = interval
            actions.append(
                policy.get_action(
                    np.array([0.05]), observation.copy(), np.array([0.7, 0.25])
                )
            )

        self.assertEqual(set(policy._solver_cache), {1, 2})
        self.assertTrue(all(np.all(np.isfinite(action)) for action in actions))


if __name__ == "__main__":
    unittest.main()
