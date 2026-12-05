import numpy as np
import numpy.typing as npt
from abc import ABC, abstractmethod
from environments.utils.funcionesEMS import *
import torch

from scipy.special import exp1

class EnergyWaterMG:
    def __init__(
        self,
        n_crops: int = 1,
        tank_capacity_m3: float = Vt_max,
        tank_minimum_m3: float = Vt_min,
        initial_tank_m3: float | None = None,
        initial_soc_kwh: float = SoE_max,
        battery_capacity_kwh: float = SoE_max,
        battery_minimum_kwh: float = SoE_min,
        battery_maximum_power_kw: float = Pbat_max,
        charging_efficiency: float = n_c,
        discharging_efficiency: float = n_d,
        aquifer_transmissivity: float = T,
        aquifer_storage: float = S,
        well_radius: float = r_wells,
        initial_height_m: float = 50.0,
        maximum_pump_flow_ls: float = Q_p_max,
        maximum_irrigation_flow_ls: float = I_max,
    ):

        # setting up the environment
        self.n_crops: int = n_crops
        self.v_tanks_min: list[float] = [tank_minimum_m3] * n_crops
        self.v_tanks_max: list[float] = [tank_capacity_m3] * n_crops

        # ss variables
        self.initial_tank_m3 = (
            (tank_capacity_m3 + tank_minimum_m3) / 2
            if initial_tank_m3 is None
            else initial_tank_m3
        )
        self.initial_soc_kwh = float(
            np.clip(initial_soc_kwh, battery_minimum_kwh, battery_capacity_kwh)
        )
        self.v_tanks: np.ndarray[np.float32] = np.ones(n_crops) * self.initial_tank_m3
        self.v_irrs: np.ndarray[np.float32] = np.zeros(n_crops)
        self.h_0: np.ndarray[np.float32] = initial_height_m * np.ones(n_crops)
        self.drawdowns: np.ndarray[np.float32] = np.zeros(n_crops)
        self.soe: float = self.initial_soc_kwh
        self.soe_max = battery_capacity_kwh
        self.soe_min = battery_minimum_kwh
        self.pbat_max = battery_maximum_power_kw
        self.charging_efficiency = charging_efficiency
        self.discharging_efficiency = discharging_efficiency
        self.aquifer_transmissivity = aquifer_transmissivity
        self.aquifer_storage = aquifer_storage
        self.well_radius = well_radius
        self.maximum_pump_flow_ls = maximum_pump_flow_ls
        self.maximum_irrigation_flow_ls = maximum_irrigation_flow_ls
        self.p_pumps: np.ndarray[np.float32] = np.zeros(n_crops)  # power of the pumps [kW]

        # drawdown relevant variables
        self.prev_Qps: np.ndarray[np.float32] = np.zeros(n_crops)
        self.prev_Qirrs: np.ndarray[np.float32] = np.zeros(n_crops)
        self.dQs: list[np.ndarray] = [np.array([], dtype=float) for _ in range(n_crops)]
        drawdown_argument = (
            self.well_radius**2
            * self.aquifer_storage
            / (4 * self.aquifer_transmissivity * dt)
        )
        # The newest Theis response is linear in this interval's pump-flow change.
        self._drawdown_flow_sensitivity = float(
            exp1(drawdown_argument)
            / (4 * np.pi * self.aquifer_transmissivity * 1000)
        )
        self.drawdown_pump_reduction_lps = np.zeros(n_crops, dtype=float)
        self.water_limited_irrigation_lps = np.zeros(n_crops, dtype=float)
        self.e_residual: float = 0.0  # residual energy [kWh]
        self.grid_import_kw: float = 0.0
        self.grid_import_kwh: float = 0.0

        # 10-minutes counter
        self.k: int = 0

    def next_step(self, actions: np.ndarray, disturbances:np.ndarray) -> np.ndarray[np.float32, int]:
        """
        note: the pbat action is computed from an external policy
        :param actions: array of actions [q_p, ..., q_irr]
        :param disturbances: array of disturbances [p_fv, p_d]
        :return: Tuple of (v_tanks, v_irrs, drawdowns, soe, k)
        """
        assert len(actions) == 2*self.n_crops
        if (self.k % 144) == 0:  # The time at s is 00:00 i.e. a new day is starting
            for idx in range(self.n_crops):
                self.v_irrs[idx] = 0.0


        # unpacking the actions
        q_ps = np.clip(
            np.asarray(actions[:self.n_crops], dtype=float),
            0,
            self.maximum_pump_flow_ls,
        )
        q_irrs = np.clip(
            np.asarray(actions[self.n_crops:], dtype=float),
            0,
            self.maximum_irrigation_flow_ls,
        )
        self.drawdown_pump_reduction_lps.fill(0.0)
        self.water_limited_irrigation_lps.fill(0.0)

        # loop over the crops
        for idx, v_tank in enumerate(self.v_tanks):

            if self.v_tanks[idx] + q_ps[idx]*600/1000 > self.v_tanks_max[idx]:  # If the tank is full, there is no pumping
                q_ps[idx] = (self.v_tanks_max[idx] - self.v_tanks[idx])*1000/600

            pump_flow_before_drawdown_limit = q_ps[idx]
            if abs(self.drawdowns[idx]) > 1.0:
                q_ps[idx] = 0.0
                drawdown_after_step = drawdown(
                    self.k + 1,
                    np.append(
                        self.dQs[idx],
                        q_ps[idx] - self.prev_Qps[idx],
                    )
                    / 1e3,
                    transmissivity=self.aquifer_transmissivity,
                    storage=self.aquifer_storage,
                    radius=self.well_radius,
                )
            else:
                candidate_dQs = np.append(
                    self.dQs[idx],
                    q_ps[idx] - self.prev_Qps[idx],
                )
                drawdown_after_step = drawdown(
                    self.k + 1,
                    candidate_dQs / 1e3,
                    transmissivity=self.aquifer_transmissivity,
                    storage=self.aquifer_storage,
                    radius=self.well_radius,
                )
                if drawdown_after_step > 1.0:
                    reduction = (
                        drawdown_after_step - (1.0 - 1e-9)
                    ) / self._drawdown_flow_sensitivity
                    q_ps[idx] = max(0.0, q_ps[idx] - reduction)
                    drawdown_after_step -= (
                        pump_flow_before_drawdown_limit - q_ps[idx]
                    ) * self._drawdown_flow_sensitivity

            self.drawdown_pump_reduction_lps[idx] = max(
                pump_flow_before_drawdown_limit - q_ps[idx],
                0.0,
            )

            available_water = max(
                v_tank - self.v_tanks_min[idx] + q_ps[idx] * 600 / 1000,
                0.0,
            )
            requested_irrigation_flow = q_irrs[idx]
            q_irrs[idx] = min(
                q_irrs[idx],
                available_water * 1000 / 600,
            )
            self.water_limited_irrigation_lps[idx] = max(
                requested_irrigation_flow - q_irrs[idx],
                0.0,
            )

            self.v_tanks[idx] = np.clip(v_tank + (q_ps[idx] - q_irrs[idx]) * 600 / 1000, self.v_tanks_min[idx],
                                        self.v_tanks_max[idx])

            self.v_irrs[idx] = np.clip(self.v_irrs[idx] + q_irrs[idx] * 600 / 1000, 0, np.inf)
            self.dQs[idx] = np.append(self.dQs[idx], q_ps[idx] - self.prev_Qps[idx])
            self.drawdowns[idx] = drawdown_after_step
            self.prev_Qps[idx] = q_ps[idx]
            self.prev_Qirrs[idx] = q_irrs[idx]

            self.p_pumps[idx] = get_p_q_p(q_ps[idx], self.h_0[idx] + self.drawdowns[idx])  # [kW]
        p_bat, next_soe, self.e_residual = manage_batteries(
            self.soe,
            disturbances[0],
            disturbances[1],
            self.p_pumps,
            soe_max=self.soe_max,
            soe_min=self.soe_min,
            pbat_max=self.pbat_max,
            charging_efficiency=self.charging_efficiency,
            discharging_efficiency=self.discharging_efficiency,
        )
        self.grid_import_kw = max(
            float(disturbances[1] + np.sum(self.p_pumps) + p_bat - disturbances[0]),
            0.0,
        )
        self.grid_import_kwh = self.grid_import_kw * (dt / 3600)
        delta_SoE = (
            np.max([p_bat, 0]) * self.charging_efficiency * (dt / 3600)
            + np.min([p_bat, 0]) / self.discharging_efficiency * (dt / 3600)
        )  # [kWh]
        self.soe = np.clip(self.soe + delta_SoE, self.soe_min, self.soe_max)
        assert np.isclose(self.soe, next_soe) 

        self.k += 1

        return self.get_observation()
    
    def get_observation(self) -> np.ndarray[np.float32, int]:
        """ Get the observation of the environment
        Returns: Array of v_tanks, v_irrs, drawdowns, p_pumps, soe, e_residual, k"""

        observation = np.concatenate((self.v_tanks, self.v_irrs, self.drawdowns, self.p_pumps, [self.soe, self.e_residual, self.k % 144]))
        return observation

    def set_state(self, observation: np.ndarray[np.float32], dQs:list[np.ndarray[np.float32]]=None) -> None:
        """ Set the state of the environment """
        self.v_tanks = observation[:self.n_crops]
        self.v_irrs = observation[self.n_crops:2*self.n_crops]
        self.drawdowns = observation[2*self.n_crops:3*self.n_crops]
        self.soe = observation[4*self.n_crops]
        self.k = int(observation[6*self.n_crops])
        if dQs is not None:
            self.dQs = [np.asarray(changes, dtype=float) for changes in dQs]
        else:
            self.dQs = [
                np.zeros(self.k, dtype=float) for _ in range(self.n_crops)
            ]
        self.prev_Qps = np.array(
            [np.sum(changes) for changes in self.dQs],
            dtype=float,
        )
        self.prev_Qirrs = np.zeros(self.n_crops, dtype=float)
        self.drawdown_pump_reduction_lps.fill(0.0)
        self.water_limited_irrigation_lps.fill(0.0)
        self.grid_import_kw = 0.0
        self.grid_import_kwh = 0.0

    def start(self) -> np.ndarray[np.float32, int]:
        """ Start the model in a certain day of year
        Returns: tuple of (v_tanks, v_irrs, drawdowns, soe, k)"""
        self.k = 0
        self.v_tanks = np.ones(self.n_crops) * self.initial_tank_m3
        self.v_irrs = np.zeros(self.n_crops)
        self.drawdowns = np.zeros(self.n_crops)
        self.soe = self.initial_soc_kwh
        self.p_pumps = np.zeros(self.n_crops)
        self.grid_import_kw = 0.0
        self.grid_import_kwh = 0.0
        self.prev_Qps = np.zeros(self.n_crops)
        self.prev_Qirrs = np.zeros(self.n_crops)
        self.e_residual = 0.0
        self.dQs = [np.array([], dtype=float) for _ in range(self.n_crops)]
        self.drawdown_pump_reduction_lps.fill(0.0)
        self.water_limited_irrigation_lps.fill(0.0)
        return self.get_observation()

    def get_state(self) -> tuple[
        np.ndarray[np.float32], np.ndarray[np.float32], np.ndarray[np.float32], float, float]:
        """ Get the state of the environment 
        Returns: Tuple of (v_tanks, v_irrs, drawdowns, soe, k)"""

        return self.v_tanks, self.v_irrs, self.drawdowns, self.soe, self.k


def obs_to_array(obs: tuple[list[float], list[float], list[float], float, int]) -> tuple[np.ndarray, int]:
    v_tanks, v_irrs, drawdowns, soe, k = obs
    n = len(v_tanks)  # number of crops
    return np.array(v_tanks + v_irrs + drawdowns + [soe, k]), n

def mg_tuple2array(mg_tuple):
    v_tanks, v_irrs, drawdowns, soe, k = mg_tuple
    mg_array = np.concatenate((v_tanks, v_irrs, drawdowns, [soe, k]))
    return mg_array


def map_action(policy_output: Union[torch.Tensor, np.ndarray]) -> np.ndarray[np.float32]:
    if torch.is_tensor(policy_output):
        return policy_output.detach().cpu().numpy()
    else:
        return policy_output
    
def drawdown(
    k: int,
    dQ: Union[np.ndarray, list],
    transmissivity: float = T,
    storage: float = S,
    radius: float = r_wells,
):  # drawdown of the well
    """
    Computes the drawdown of the well according the theis equation
    :param k: time instant
    :param dQ: delta flow rate [m3/s2]
    :return: drawdown
    """
    assert k == len(dQ), "The length of dQ should match the number of temporal k points"
    if type(dQ) == list:
        dQ = np.array(dQ)
    l = np.arange(1, k + 1)
    arg = (radius ** 2 * storage) / (4 * transmissivity * (k - l + 1) * 600)
    sum_ = np.dot(dQ, exp1(arg))
    s_val = 1 / (4 * np.pi * transmissivity) * sum_
    return s_val

def drawdown2(k: int, Q: Iterable):  # drawdown of the well
    """
    Computes the drawdown of the well according the theis equation
    :param k: time instant
    :param Q: flow rate [l/s]
    :return: drawdown
    """

    assert k == len(Q), "The length of dQ should match the number of temporal k points"
    
    l = np.arange(1, k + 1)
    arg = (r_wells ** 2 * S) / (4 * T * (k - l + 1) * 600) 
    arg0 = (r_wells ** 2 * S) / (4 * T * k * 600) if k > 0 else np.inf
    arg = np.concatenate(([arg0], arg))
    dW = np.diff(exp1(arg))
    sum_ = 0.0
    for i in range(k):
        sum_ += Q[i] * dW[i] * 1e-3
    s_val = 1 / (4 * np.pi * T) * sum_
    return s_val

