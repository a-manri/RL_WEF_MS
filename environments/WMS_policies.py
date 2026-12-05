import numpy as np
from typing import Dict, List
from abc import ABC, abstractmethod, ABCMeta   
from predictive_models.utils import NN_soil_mdl, MLP
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
import pyswarms as ps
import copy
import pandas as pd
from environments.Cultivates import Cultivates
from typing import Any
from environments.utils.predict_utils import *


def obs_dict_2_obs_array(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Turns an observation dictionary into a flattened array. 
    It works for centralized WMS agents. It can be used for single crop RL agents as well."""
    return np.array([obs[crop_name] for crop_name in obs.keys()]).flatten()


class Policy(metaclass = ABCMeta):
    """Abstract Class for policies"""

    @abstractmethod
    def get_action(self, observation, disturbances):
        pass


class IrrigationPolicy(Policy, metaclass = ABCMeta):
    def __init__(self, n_crops: int, year:int):
        self.n_crops:int = n_crops
        self.year:int = year

    @abstractmethod
    def get_action(self, obs: dict[str, np.ndarray[np.floating, int]], 
                   disturbances: np.ndarray[np.floating, int], 
                   doy:int) -> np.ndarray[np.floating, int]:

        """ Returns the irrigation action [m] for each crop in the setup. 
        :param obs: dictionary with the observations for each crop
        :param disturbances: array with the disturbances for each crop
        :param doy: day of the year
        :return: irrigation action [m] for each crop in the setup"""
        pass

class PPOIrrigationPolicy(IrrigationPolicy):
    pass


class RLIrrigationPolicy(IrrigationPolicy):
    """Irrigation manager implemented by RL agent"""
    def __init__(self, n_crops: int, rl_policy: BaseAlgorithm, year:int, 
                 days_ahead:int = 1, isNormalized:float=True):
        
        super().__init__(n_crops, year)
        self.rl_policy:BaseAlgorithm = rl_policy
        self.isNormalized:float = isNormalized
        self.count:int = 1
        self.relative_yield:float = 1.0
        self.days_ahead: int = 1 
        self.weather_data = pd.read_csv("environments/Data/WMS/extracted_data.csv")
        self.days_ahead = days_ahead
    
    def get_action(self, obs: dict[str, np.ndarray[np.floating, int]], 
                   disturbances: np.ndarray[np.floating, int], 
                   doy:int) -> np.ndarray[np.floating, int]:
        
        index = int(self.weather_data.loc[(self.weather_data["year"] == self.year) & (self.weather_data["doy"] == doy)].index.values[0])
        
        precipitations = self.weather_data.iloc[index:index+self.days_ahead]["precipitation"].values
        obs_array = obs_dict_2_obs_array(obs)
        obs_array_ = np.zeros(len(obs_array) + 1 + self.days_ahead)
        for i in range(self.n_crops): 
            obs_array_[:11*self.n_crops] = obs_array  # assign the observations (length = 11)
            obs_array_[8] = 0.0 if obs_array_[8] < 3 else 1.0 # normalize the drought indicator
            obs_array_[9] = obs_array_[9] / 114 # normalize the time component
            self.relative_yield = self.relative_yield*obs_array[7]
            obs_array_[11] = self.relative_yield**(1/self.count) # assign relative yield to the 12th component
        
        obs_array_[-self.days_ahead:] = np.abs(precipitations*(1.0 + np.random.randn(self.days_ahead)*0.1)) # add noise to the precipitation predictions
        action, _ = self.rl_policy.predict(obs_array_, deterministic=True)
        action = action*20.0/1000 # denormalise the action [m3]
        assert action.ndim == 1, "Action should be a 1D array"
        self.count += 1
        return action


class RuleBasedIrrigationPolicy(IrrigationPolicy):
    """Class for Irrigation Policy Based on Predictions for the soil moisture"""
    def __init__(self, n_crops, neural_model: NN_soil_mdl, root_length_model: MLP, theta_fc: float = 0.3, theta_wp: float = 0.13, mad: float = .5):
        """
        : param n_crops: number of crops
        : param neural_model: neural network model for theta_a
        : param root_length_model: neural network model for root length
        """
        super().__init__(n_crops)
        self.theta_model:NN_soil_mdl = neural_model
        self.root_length_model: MLP = root_length_model
        self.theta_fc:float = theta_fc
        self.theta_wp:float = theta_wp
        self.mad:float = mad
        self.prev_irrigation:float = 0.0

    def get_action(self, obs_dict: dict[str, np.ndarray[np.floating, int]], 
                   disturbances: np.ndarray[np.floating, int], 
                   doy:int) -> np.ndarray[np.floating, int]:
        """
        :param obs: observation array
        :param prev_irrigation: previous irrigation  [m3]
        :param evapotranspiration: evapotranspiration [m3]
        :param expected_water: expected water [m3]
        """
        pass
    
class RBIrrigationPolicy(IrrigationPolicy):
    def __init__(self, n_crops, model: Cultivates, year:int):
        super().__init__(n_crops, year)
        self.weather_data = pd.read_csv("environments/Data/WMS/extracted_data.csv")
        self.model:Cultivates = model
        self.index:int = int(self.weather_data.loc[(self.weather_data["year"] == self.year) & (self.weather_data["doy"] == self.model.crops[0].plantation_day)].index.values[0])
        self.days_since_plantation:int = 0
        
    
    def get_action(self, obs: dict[str, np.ndarray[np.floating, int]], 
                   disturbances: np.ndarray[np.floating, int], 
                   doy:int) -> np.ndarray[np.floating, int]:

        disturbances_dict = self.weather_data.iloc[self.index + self.days_since_plantation].to_dict()
        self.model.set_state(obs, doy)
        obs_dict, _ = self.model.step([0.0], disturbances_dict)
        expected_water = self.weather_data.iloc[self.index + self.days_since_plantation:self.index + self.days_since_plantation + 4]["precipitation"].values
        # add 10% of uncertainty to expected water
        expected_water = np.abs(expected_water*(1.0 + np.random.randn(len(expected_water))*0.1))

        expected_water = sum(expected_water)*0.001 # [mm] -> [m]
        actions = np.zeros(self.n_crops)
        
        for idx, crop in enumerate(self.model.crops):
            obs_array = obs_dict[crop.crop_name]
            n_layers = len(crop.soil.get_reversed_layers())
            reversed_layers = crop.soil.get_reversed_layers()
            a_ = []
            cummulative_depth = 0.0
            i = 0
            while cummulative_depth < crop.root_depth:
                layer = reversed_layers[i]
                if cummulative_depth + layer.depth > crop.root_depth:
                    break
                a_.append(layer.get_theta()*layer.depth)
                cummulative_depth += layer.depth
                i+=1
            a_.append(layer.get_theta()*(crop.root_depth - cummulative_depth))
            theta_a = np.sum(a_)/crop.root_depth
            threshold = crop.soil.get_theta_fc() - crop.MAD*(crop.soil.get_theta_fc() - crop.soil.get_theta_wp())
            if theta_a < threshold:
                action = (crop.soil.get_theta_fc() - theta_a)*abs(crop.root_depth) - expected_water
            else:
                action = 0.0

            actions[idx] = action
        
        self.days_since_plantation += 1

        return actions


class ScheduledIrrigationPolicy(IrrigationPolicy):
    """Class that defines policies with a fixed irrigation schedule"""
    def __init__(self, n_crops: int, frequency: int, irr_amount: float = 5.0):
        """
        :param n_crops: number of crops
        :param frequency: frequency of irrigation
        :param irr_amount: amount of irrigation [mm]
        """
        super().__init__(n_crops, year = 1)
        self.days_count: int = 1
        self.irr_amount:float = irr_amount
        self.frequency:int = frequency

    def __call__(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        irrigation = np.zeros(self.n_crops)
        if self.days_count >= self.frequency:
            irrigation = np.ones(self.n_crops)*self.irr_amount*.001 # [mm] -> [m]
            self.days_count = 0
        self.days_count += 1
        return irrigation
    
    def get_action(self, obs: dict[str, np.ndarray[np.floating, int]], 
                   disturbances: np.ndarray[np.floating, int], 
                   doy:int) -> np.ndarray[np.floating, int]:
        
        irrigation = self.__call__(obs)  
        return irrigation

class MPCIrrigationPolicy(IrrigationPolicy):
    """Class that defines policies via Model Predictive Control"""
    def __init__(self, n_crops:int, model:Cultivates, year:int, horizon: int = 7, 
                 reward_weights:np.ndarray = np.array([1.0, 1.0, 1.0])):

        super().__init__(n_crops, year)

        self.horizon = horizon
        self.weather_data = (
            pd.read_csv("environments/Data/WMS/extracted_data.csv")
            .loc[lambda data: (data["year"] == year) & (data["doy"] <= 365)]
            .set_index("doy")
        )
        self.previous_solution:np.ndarray = np.zeros(self.horizon)
        self.model:Cultivates = model
        self.et_model: Forecaster = Forecaster(load_model("predictive_models/et_model.pt"))
        self.reward_weights = reward_weights

    def _weather_window(
        self,
        doy: int,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        historical_doys = [
            ((doy - self.horizon + offset - 1) % 365) + 1
            for offset in range(self.horizon)
        ]
        forecast_doys = [
            ((doy + offset - 1) % 365) + 1
            for offset in range(self.horizon)
        ]
        try:
            et_regressors = self.weather_data.loc[
                historical_doys, "ET_0"
            ].to_numpy(dtype=float)
            precipitation = self.weather_data.loc[
                forecast_doys, "precipitation"
            ].to_numpy(dtype=float)
        except KeyError as error:
            raise ValueError(
                f"Climate data for year {self.year} does not cover the "
                f"{self.horizon}-day MPC window at day {doy}."
            ) from error
        return et_regressors, precipitation, forecast_doys
    
    def get_action(self, obs: dict[str, np.ndarray[np.floating, int]], 
                   disturbances: np.ndarray[np.floating, int], 
                   doy:int) -> np.ndarray[np.floating, int]:

        self.model.set_state(obs, int(obs["potato"][-1]))
        # Set-up hyperparameters
        init_position_ = np.concatenate((self.previous_solution[1:], np.zeros(1)))
        init_position = np.random.uniform(low=0, high=0.02, size=(10*self.horizon, self.horizon)) 
        init_position[0, :] = init_position_
        options = {'c1': 0.5, 'c2': 0.3, 'w':0.9, 'k': 2, 'p': 2}
        # Create bounds
        max_bound = .02 * np.ones(self.horizon)
        min_bound = np.zeros(self.horizon) 
        bounds = (min_bound, max_bound)
        pred_disturbances = []
        et_regressors, precipitation_preds, forecast_doys = self._weather_window(doy)
        et_predictions = self.et_model.predict(et_regressors, n_steps=self.horizon)
        
        precipitation_preds[0:5] = np.abs(np.random.normal(precipitation_preds[0:5], 0.1*precipitation_preds[0:5]))
        precipitation_preds[5:] = np.abs(np.random.normal(precipitation_preds[5:], 0.2*precipitation_preds[5:]))
        precipitation_preds = np.abs(precipitation_preds)
        for j in range(self.horizon):
            weather_dict = {"ET_0":et_predictions[j],
                            "precipitation": precipitation_preds[j],
                            "doy": forecast_doys[j]}
            pred_disturbances.append(weather_dict)

        # Call instance of PSO
        optimizer = ps.single.LocalBestPSO(n_particles=10*self.horizon, 
                                           dimensions=self.horizon, init_pos=init_position, 
                                           options=options, bounds=bounds)

        cost_fun = lambda x: self.cost_function(obs, x, pred_disturbances=pred_disturbances, 
                                                   weights=self.reward_weights)

        # Perform optimization
        cost, action = optimizer.optimize(cost_fun, iters=20, n_processes=None)
        self.previous_solution = action
        return action  # [m]
    
    def cost_function(self, obs: dict[str, np.ndarray], actions: np.ndarray, pred_disturbances: List[dict],
                      weights:np.ndarray = np.array([1.0, 1.0, 1.25])) -> float:
        """Cost function for the PSO"""
        cost = np.zeros(actions.shape[0])
        prev_obs = obs["potato"]
        self.model.set_state(obs, pred_disturbances[0]["doy"])
        for particle, action in enumerate(actions):
            pso_model = copy.deepcopy(self.model)
            for crop in self.model.crops:
                for idx in range(self.horizon):
                    obs_dict, _ = pso_model.step([action[idx]], pred_disturbances[idx])
                    obs_array = obs_dict["potato"]
                    Ks = obs_array[7]
                    Ky = obs_array[10]
                    delta_Ks = Ks - prev_obs[7] 
                    cost[particle] += -weights[0]*(1-Ky*(1-Ks))**2 + weights[1]*(delta_Ks)**2 + weights[2]*(action[idx]*1000/20)**2
                    prev_obs = obs_array
        return cost
    
    def get_predicted_disturbances(self, measured_disturbances: np.ndarray):
        pass

###### Classes for the observation handlers   

class ObservationHandler(metaclass = ABCMeta):
    """Abstract Class for observation handlers"""
    @abstractmethod
    def get_observation(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        pass