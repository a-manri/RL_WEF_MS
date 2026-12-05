from environments.WMS_policies import IrrigationPolicy 
from environments.Cultivates import Cultivates
from environments.EMS_policies import PumpingPolicy
from environments.EMS_env import EnergyWaterMG
from typing import Callable
import pandas as pd
import numpy as np
from environments.utils.funcionesEMS import *
import copy
import random
from environments.Data.WMS.WMS_profile import potato
from experiment_config import ExperimentConfig


class SimuEnv:
    def __init__(self, irrigation_policy: Callable, ems_policy: PumpingPolicy, 
                 year:int = 2018,
                 seed: int = None,
                 experiment_config: ExperimentConfig | None = None):

        self.config = experiment_config or ExperimentConfig(
            year=year,
            seed=seed if seed is not None else 42,
        )
        self.seed = seed if seed is not None else self.config.seed
        self.profile_rng = random.Random(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        battery = self.config.battery
        tank = self.config.tank
        aquifer = self.config.aquifer
        self.microgrid_env: EnergyWaterMG = EnergyWaterMG(
            n_crops=1,
            tank_capacity_m3=tank.capacity_m3,
            tank_minimum_m3=tank.minimum_m3,
            initial_tank_m3=tank.initial_m3,
            initial_soc_kwh=battery.initial_soc_kwh,
            battery_capacity_kwh=battery.capacity_kwh,
            battery_minimum_kwh=battery.minimum_soc_kwh,
            battery_maximum_power_kw=battery.maximum_power_kw,
            charging_efficiency=battery.charging_efficiency,
            discharging_efficiency=battery.discharging_efficiency,
            aquifer_transmissivity=aquifer.transmissivity_m2_s,
            aquifer_storage=aquifer.storage_coefficient,
            well_radius=aquifer.well_radius_m,
            initial_height_m=tank.initial_height_m,
            maximum_pump_flow_ls=tank.maximum_pump_flow_ls,
            maximum_irrigation_flow_ls=tank.maximum_irrigation_flow_ls,
        )
        crop_profile = (
            copy.deepcopy(self.config.crop.profile)
            if self.config.crop.profile
            else copy.deepcopy(potato)
        )
        if self.config.crop.plantation_day is not None:
            crop_profile["plantation_day"] = self.config.crop.plantation_day
        self.cultivate_env: Cultivates = Cultivates(crop_params=[crop_profile])

        self.irrigation_policy: IrrigationPolicy = irrigation_policy
        self.ems_policy: PumpingPolicy = ems_policy

        self.global_weather_data: pd.DataFrame = pd.read_csv("environments/Data/WMS/extracted_data.csv", index_col=None)
        self.daily_weather_data: pd.DataFrame = None
        
        profile_config = self.config.microgrid_profiles
        if profile_config.pv_profile_10min_kw is not None:
            self.ten_min_weather_data = np.asarray(
                profile_config.pv_profile_10min_kw, dtype=float
            ).ravel()
        elif profile_config.pv_profile_path is not None:
            self.ten_min_weather_data = np.genfromtxt(
                profile_config.pv_profile_path,
                delimiter=",",
            ).ravel()
        else:
            self.ten_min_weather_data = solar_power(
                get_rad("ver"), get_temperatura("ver")
            )

        if profile_config.load_profile_10min_kw is not None:
            self.ten_min_demand = np.asarray(
                profile_config.load_profile_10min_kw, dtype=float
            ).ravel()
        elif profile_config.load_profile_path is not None:
            self.ten_min_demand = np.genfromtxt(
                profile_config.load_profile_path,
                delimiter=",",
            ).ravel()
        else:
            self.ten_min_demand = get_demand()

        if (
            self.ten_min_weather_data.size < 144
            or self.ten_min_demand.size < 144
        ):
            raise ValueError("PV and load profiles must each contain at least one full day.")
        if not (
            np.all(np.isfinite(self.ten_min_weather_data))
            and np.all(np.isfinite(self.ten_min_demand))
        ):
            raise ValueError("PV and load profiles must contain only finite values.")
        if not 0.0 <= profile_config.profile_mix_fraction <= 1.0:
            raise ValueError("profile_mix_fraction must be between 0 and 1.")
        
        self.pv_daily_profile: np.ndarray[np.floating, int] = None
        self.prev_pv_daily_profile: np.ndarray[np.floating, int] = None
        self.pd_daily_profile: np.ndarray[np.floating, int] = None

        self.days_since_started: int = 0
        self.doy: int = 0
        self.year: int = 0
        self.mg_data: dict[str, np.ndarray[np.floating, int]] = {}
        self.crop_data: dict[str, np.ndarray[np.floating, int]] = {}
        self.soil_data: dict[str, np.ndarray[np.floating, int]] = {}
        self.init_year = self.config.year


        self.surface_area: float = self.config.field_area_m2
        self.update_10_min_weather()
        self.update_10_min_weather()

    def start(self, doy: int):
        self.year = self.init_year
        self.daily_weather_data = self.global_weather_data[self.global_weather_data["year"] == self.year].copy()
        if self.daily_weather_data.empty:
            raise ValueError(f"No daily climate data is available for year {self.year}.")
        if not 1 <= doy <= 365:
            raise ValueError("The ET0 start day must be between 1 and 365.")
        if not self.daily_weather_data["doy"].eq(doy).any():
            raise ValueError(
                f"No daily climate data is available for year {self.year}, day {doy}."
            )
        self.doy = doy
        self.days_since_started = 1
        return self.days_since_started

    def run(self, init_doy: int, total_days: int, seed: int = None):
        run_seed = self.seed if seed is None else seed
        np.random.seed(run_seed)
        random.seed(run_seed)
        self.profile_rng.seed(run_seed)

        self.start(init_doy)

        cultivate_obs_hist = np.zeros((total_days+1, 11), dtype=np.float32)  # 11 crop features
        end_of_day_samples = np.zeros((total_days, 7), dtype=np.float32)  # 7 microgrid features
        v_reqs_hist = np.zeros(total_days, dtype=np.float32)
        v_irrs_hist = np.zeros(total_days, dtype=np.float32)
        et0_hist = np.zeros(total_days, dtype=np.float32)
        actual_crop_et_hist = np.zeros(total_days, dtype=np.float32)
        potential_crop_et_hist = np.zeros(total_days, dtype=np.float32)
        crop_days_hist = np.zeros(total_days, dtype=np.int32)


        cultivate_obs, doy = self.cultivate_env.start(seed=seed)
        initial_moisture = self.config.crop.initial_soil_moisture
        if initial_moisture is not None:
            self.cultivate_env.set_initial_thetas(initial_moisture)
            cultivate_obs = self.cultivate_env.get_obs()
        cultivate_obs_hist[0, :] = copy.deepcopy(cultivate_obs["potato"])    
        initial_soil_moisture = self.cultivate_env.crops[0].soil.get_thetas().copy()
        soil_moisture_10min = np.zeros(
            (total_days * 144, len(initial_soil_moisture)),
            dtype=np.float32,
        )
        
        mg_observations = np.zeros((total_days * 144 + 1, 7), dtype=np.float32)  
        mg_dis_hist = np.zeros((total_days * 144, 2), dtype=np.float32)
        mg_actions = np.zeros((total_days * 144, 2))
        mg_executed_actions = np.zeros((total_days * 144, 2))
        mg_drawdown_pump_reduction_lps = np.zeros(total_days * 144)
        mg_water_limited_irrigation_lps = np.zeros(total_days * 144)
        mg_grid_import_kw = np.zeros(total_days * 144)
        mg_grid_import_kwh = np.zeros(total_days * 144)
        precipitation_hist = np.zeros(total_days, dtype=np.float32)
        
        mg_obs = self.microgrid_env.start()
        mg_observations[0, :] = mg_obs
        for day in range(total_days):

            # Get the action from the policies
            weather_data = self.update_daily_weather(self.doy)
            wms_disturbances = np.array([weather_data["precipitation"], weather_data["ET0"]])
            mm_reqs = self.irrigation_policy.get_action(cultivate_obs, wms_disturbances, doy)  # water requirement [m]
            
            v_reqs = mm_reqs*self.surface_area  # water requirement [m3]
            et0_hist[day] = weather_data["ET0"]
            precipitation_hist[day] = weather_data["precipitation"]
            
            self.update_10_min_weather()

            for i in range(144):
                prev_mg_obs = copy.deepcopy(mg_obs)
                disturbances = self.get_disturbances(self.doy, i)
                soil_moisture_10min[day * 144 + i, :] = (
                    self.cultivate_env.crops[0].soil.get_thetas()
                )
                
                mg_action = self.ems_policy.get_action(v_reqs, mg_obs, disturbances)
                mg_obs = self.microgrid_env.next_step(mg_action, disturbances)

                mg_observations[day*144 + i + 1, :] = mg_obs
                mg_dis_hist[day*144 + i, :] = disturbances
                mg_actions[day*144 + i, :] = mg_action
                mg_executed_actions[day*144 + i, :] = np.concatenate(
                    (
                        self.microgrid_env.prev_Qps,
                        self.microgrid_env.prev_Qirrs,
                    )
                )
                mg_drawdown_pump_reduction_lps[day * 144 + i] = (
                    self.microgrid_env.drawdown_pump_reduction_lps[0]
                )
                mg_water_limited_irrigation_lps[day * 144 + i] = (
                    self.microgrid_env.water_limited_irrigation_lps[0]
                )
                mg_grid_import_kw[day * 144 + i] = (
                    self.microgrid_env.grid_import_kw
                )
                mg_grid_import_kwh[day * 144 + i] = (
                    self.microgrid_env.grid_import_kwh
                )

                print(f"Day {day+1}, 10-min interval {i+1}/144 completed.", end="\r")
        
            v_irrs = mg_obs[1]
            v_irrs_hist[day] = v_irrs
            v_reqs_hist[day] = v_reqs[0]
            end_of_day_samples[day, :] = mg_obs

            crop = self.cultivate_env.crops[0]
            crop_was_active = crop.is_active()
            cultivate_obs, doy = self.cultivate_env.step([v_irrs/1000], weather_data)
            if crop_was_active:
                actual_crop_et_hist[day] = crop.crop_evapotranspiration
                potential_crop_et_hist[day] = crop.potential_crop_evapotranspiration
                crop_days_hist[day] = crop.days_since_plantation
            cultivate_obs_hist[day+1,:] = copy.deepcopy(cultivate_obs["potato"])

            self.doy = np.clip((self.doy + 1) % 365, 1, 365)
            self.days_since_started += 1

        end_of_day_samples = np.array(end_of_day_samples)
        self.soil_data = self.cultivate_env.crops[0].soil.get_hist_data()
        self.soil_data["soil_moisture_10min"] = soil_moisture_10min
        # self.crop_data = [crop.ge for crop in self.cultivate_env.crops]
        self.mg_data = {
                        "mg_obs": mg_observations, 
                        "mg_dis": mg_dis_hist,
                        "mg_actions": mg_actions,
                        "mg_executed_actions": mg_executed_actions,
                        "mg_drawdown_pump_reduction_lps": mg_drawdown_pump_reduction_lps,
                        "mg_water_limited_irrigation_lps": mg_water_limited_irrigation_lps,
                        "mg_grid_import_kw": mg_grid_import_kw,
                        "mg_grid_import_kwh": mg_grid_import_kwh,
                        "end_of_day_samples": end_of_day_samples
                        }
        
        self.crop_data = {"cultivate_obs": cultivate_obs_hist,
                          "v_reqs": v_reqs_hist,
                          "v_irrs": v_irrs_hist,
                          "ET0": et0_hist,
                          "precipitation_mm": precipitation_hist,
                          "initial_soil_moisture": initial_soil_moisture,
                          "actual_crop_et_mm": actual_crop_et_hist,
                          "potential_crop_et_mm": potential_crop_et_hist,
                          "days_since_plantation": crop_days_hist,
                          }
        
        return

    def update_daily_weather(self, doy: int) -> dict:

        #np.random.seed(seed)
        #random.seed(seed)

        data = self.daily_weather_data.loc[self.daily_weather_data["doy"] == doy]
        precipitation = data["precipitation"].values[0]
        try:
            ET0 = data["ET_0"].iloc[0]
        except KeyError:
            ET0 = np.nan
        if np.isnan(ET0):
            wind_speed = data["w_speed"].iloc[0]
            max_temperature = data["t_max"].iloc[0]
            min_temperature = data["t_min"].iloc[0]
            RH_max_temperature = data["RH_tmax"].iloc[0]
            RH_min_temperature = data["RH_tmin"].iloc[0]
            solar_radiation = data["rad"].iloc[0]
            ET0 = data["ET0"].iloc[0]
        else:
            wind_speed = np.nan
            max_temperature = np.nan
            min_temperature = np.nan
            RH_max_temperature = np.nan
            RH_min_temperature = np.nan
            solar_radiation = np.nan

        weather = {"precipitation": precipitation, "ET0": ET0, "wind_speed": wind_speed,
                   "max_temperature": max_temperature, "min_temperature": min_temperature,
                   "RH_max_temperature": RH_max_temperature, "RH_min_temperature": RH_min_temperature,
                   "solar_radiation": solar_radiation}

        return weather

    def get_disturbances(self, doy: int, day_instant: int) -> np.ndarray:
        """
        Get the P_pv and P_res disturbances for the microgrid.
        """
        p_pv = self.pv_daily_profile[day_instant]  # solar power [kW]
        p_d = self.pd_daily_profile[day_instant]  # demand [kW]
        disturbances = np.array([p_pv, p_d])
        return disturbances

    def get_simu_data(self) -> tuple[dict[str, np.ndarray[np.floating, int]], 
                                     dict[str, np.ndarray[np.floating, int]], 
                                     dict[str, np.ndarray[np.floating, int]]]:
        """Returns the simulation data from the microgrid, crop, and soil."""
        
        return self.mg_data, self.crop_data, self.soil_data

    def get_soil_data(self):
        return self.soil_data
    
    def update_10_min_weather(self):
        """Pick a weather data time series for an entire day.
        It uses mixed-up signals for data augmentation."""
        
        n_days = min(
            self.ten_min_weather_data.shape[0],
            self.ten_min_demand.shape[0],
        ) // 144

        j = self.profile_rng.randint(0, n_days - 1) # pick a random day
        jdex = 144*j # index of the start of a daily profile
        
        i = self.profile_rng.randint(0, n_days-1)
        index = 144*i

        lambda_ = self.profile_rng.uniform(
            0,
            self.config.microgrid_profiles.profile_mix_fraction,
        )

        pv_day_val = self.ten_min_weather_data[jdex:jdex+144]
        other_pv_day_val = self.ten_min_weather_data[index:index+144]

        pd_day_val = self.ten_min_demand[jdex:jdex+144]
        other_pd_day_val = self.ten_min_demand[index:index+144]

        self.pv_daily_profile = pv_day_val*(1-lambda_) + other_pv_day_val*(lambda_)
        self.prev_pv_daily_profile = self.pv_daily_profile
        
        self.pd_daily_profile = pd_day_val*(1-lambda_) + other_pd_day_val*(lambda_)


def isDone(mg_obs, cultivate_obs) -> bool:
    return False
