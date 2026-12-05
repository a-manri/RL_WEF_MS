import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC, TD3

from environments.Cultivates import Cultivates
from environments.Data.WMS.WMS_profile import potato
from environments.EMS_policies import MPCPumpingPolicy, RLPumpingPolicy
from environments.SimuEnv import SimuEnv
from environments.WMS_policies import MPCIrrigationPolicy, RLIrrigationPolicy
from environments.utils.predict_utils import Forecaster, load_model
from experiment_config import (
    CropConfig,
    ExperimentConfig,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "ewms_85d_capacity_scenarios"
BASELINE_DAYS = 85
DEFAULT_ET0_YEAR = 2018
DEFAULT_ET0_START_DOY = 295
BASELINE_SOIL_MOISTURE = (
    0.3,
    0.1936718202040516,
    0.1936718202040516,
    0.1936718202040516,
    0.1936718202040516,
)
CONTROLLER_NAMES = (
    "WMS RL + EMS RL",
    "WMS RL + EMS MPC",
    "WMS MPC + EMS RL",
    "WMS MPC + EMS MPC",
)
BASELINE_METRIC_TOLERANCES = {
    "legacy_relative_yield_percent": ("relative_yield_percent", 0.005, 0.02),
    "water_delivered_m3": ("water_usage_m3", 0.01, 0.1),
    "water_requirement_m3": ("water_requirement_m3", 0.01, 0.1),
    "water_tracking_error_percent": (
        "reference_tracking_error_percent",
        0.01,
        0.05,
    ),
    "energy_deficit_proxy_kwh": ("energy_deficit_proxy_kwh", 0.01, 0.1),
    "energy_surplus_proxy_kwh": ("energy_surplus_proxy_kwh", 0.001, 0.5),
    "net_electrical_energy_kwh": ("net_electrical_energy_kwh", 0.001, 0.5),
    "net_residual_energy_kwh": ("net_energy_residual_kwh", 0.001, 0.5),
}


def parse_et0_season(value: str) -> tuple[int, int]:
    try:
        year_text, day_text = value.split(":")
        year = int(year_text)
        start_doy = int(day_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "ET0 seasons must use YEAR:START_DOY, for example 2018:295."
        ) from error
    if not 1 <= start_doy <= 365:
        raise argparse.ArgumentTypeError("ET0 start day must be between 1 and 365.")
    return year, start_doy


def validate_et0_seasons(seasons: list[tuple[int, int]]) -> None:
    climate_days = pd.read_csv(
        ROOT / "environments" / "Data" / "WMS" / "extracted_data.csv",
        usecols=["year", "doy"],
    )
    available_days = {
        int(year): set(days.astype(int))
        for year, days in climate_days.groupby("year")["doy"]
    }
    for year, start_doy in seasons:
        season_days = {
            ((start_doy + offset - 1) % 365) + 1
            for offset in range(BASELINE_DAYS)
        }
        if year not in available_days or not season_days.issubset(available_days[year]):
            raise ValueError(
                f"The complete 85-day climate window is unavailable for year {year}, "
                f"starting day {start_doy}."
            )


def build_scenarios(
    et0_year: int = DEFAULT_ET0_YEAR,
    et0_start_doy: int = DEFAULT_ET0_START_DOY,
) -> dict[str, tuple[str, ExperimentConfig]]:
    base = ExperimentConfig(
        year=et0_year,
        seed=42,
        initial_day_of_year=et0_start_doy,
        total_days=BASELINE_DAYS,
        field_area_m2=1000.0,
        crop=CropConfig(
            profile=dict(potato),
            initial_soil_moisture=BASELINE_SOIL_MOISTURE,
        ),
    )
    constrained = replace(
        base,
        battery=replace(
            base.battery,
            capacity_kwh=70.0,
            initial_soc_kwh=70.0,
        ),
        tank=replace(
            base.tank,
            capacity_m3=3.5,
            initial_m3=2.1,
        ),
        crop=replace(
            base.crop,
            initial_soil_moisture=(0.249, 0.18, 0.18, 0.18, 0.18),
        ),
    )
    stress = replace(
        base,
        battery=replace(
            base.battery,
            capacity_kwh=40.0,
            initial_soc_kwh=40.0,
        ),
        tank=replace(
            base.tank,
            capacity_m3=2.0,
            initial_m3=1.2,
        ),
        crop=replace(
            base.crop,
            initial_soil_moisture=(0.198, 0.18, 0.18, 0.18, 0.18),
        ),
    )
    scenarios = {
        "baseline_85d": (
            "Matched baseline: same 85-day horizon, seed, weather, crop, initial soil state, "
            "tank, battery and aquifer settings as the regenerated comparison.",
            base,
        ),
        "constrained_resources": (
            "Reduced battery and tank capacities with approved initial states and soil moisture; "
            "operating limits, aquifer, crop, and profiles remain at baseline.",
            constrained,
        ),
        "stress_test": (
            "Further reduced battery and tank capacities with approved initial states and soil moisture; "
            "operating limits, aquifer, crop, and profiles remain at baseline.",
            stress,
        ),
    }
    return scenarios


def build_trajectory_frame(
    mg_data: dict[str, np.ndarray],
    crop_data: dict[str, np.ndarray],
    soil_data: dict[str, np.ndarray],
    total_days: int,
) -> pd.DataFrame:
    step_count = total_days * 144
    observations = np.asarray(mg_data["mg_obs"], dtype=float)
    disturbances = np.asarray(mg_data["mg_dis"], dtype=float)
    commanded_actions = np.asarray(mg_data["mg_actions"], dtype=float)
    executed_actions = np.asarray(mg_data["mg_executed_actions"], dtype=float)
    drawdown_pump_reduction = np.asarray(
        mg_data.get("mg_drawdown_pump_reduction_lps", np.zeros(step_count)),
        dtype=float,
    )
    water_limited_irrigation = np.asarray(
        mg_data.get("mg_water_limited_irrigation_lps", np.zeros(step_count)),
        dtype=float,
    )
    grid_import_kw = np.asarray(mg_data["mg_grid_import_kw"], dtype=float)
    grid_import_kwh = np.asarray(mg_data["mg_grid_import_kwh"], dtype=float)
    soil_moisture = np.asarray(soil_data["soil_moisture_10min"], dtype=float)
    initial_soil_moisture = np.asarray(
        crop_data["initial_soil_moisture"], dtype=float
    )
    if observations.shape != (step_count + 1, 7):
        raise ValueError("Microgrid observations do not match the expected 10-minute horizon.")
    if any(
        values.shape != (step_count, 2)
        for values in (disturbances, commanded_actions, executed_actions)
    ):
        raise ValueError("Disturbances and actions do not match the expected 10-minute horizon.")
    if any(
        values.shape != (step_count,)
        for values in (
            drawdown_pump_reduction,
            water_limited_irrigation,
            grid_import_kw,
            grid_import_kwh,
        )
    ):
        raise ValueError("Per-interval records do not match the expected 10-minute horizon.")
    if soil_moisture.ndim != 2 or soil_moisture.shape[0] != step_count:
        raise ValueError("Soil-moisture samples do not match the expected 10-minute horizon.")
    if initial_soil_moisture.shape != (soil_moisture.shape[1],):
        raise ValueError("Initial and 10-minute soil-moisture layer counts differ.")

    def align_steps(values: np.ndarray) -> np.ndarray:
        aligned = np.full(step_count + 1, np.nan)
        aligned[1:] = values
        return aligned

    def align_daily(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.shape != (total_days,):
            raise ValueError("Daily crop data does not match the configured experiment length.")
        return align_steps(np.repeat(values, 144))

    steps = np.arange(step_count + 1)
    soil_moisture_aligned = np.empty(
        (step_count + 1, soil_moisture.shape[1]), dtype=float
    )
    soil_moisture_aligned[0] = initial_soil_moisture
    soil_moisture_aligned[1:] = soil_moisture
    data: dict[str, np.ndarray] = {
        "simulation_step": steps,
        "simulation_day": np.concatenate(
            ([0], np.repeat(np.arange(1, total_days + 1), 144))
        ),
        "interval_in_day": np.concatenate(
            ([0], np.tile(np.arange(1, 145), total_days))
        ),
        "elapsed_minutes": steps * 10,
        "tank_volume_m3": observations[:, 0],
        "irrigation_cumulative_m3": observations[:, 1],
        "drawdown_m": observations[:, 2],
        "pump_power_kw": observations[:, 3],
        "battery_soc_kwh": observations[:, 4],
        "energy_residual_kwh": observations[:, 5],
        "grid_import_kw": align_steps(grid_import_kw),
        "grid_import_kwh": align_steps(grid_import_kwh),
        "microgrid_interval_counter": observations[:, 6],
        "pv_generation_kw": align_steps(disturbances[:, 0]),
        "load_power_kw": align_steps(disturbances[:, 1]),
        "commanded_pump_flow_lps": align_steps(commanded_actions[:, 0]),
        "commanded_irrigation_flow_lps": align_steps(commanded_actions[:, 1]),
        "executed_pump_flow_lps": align_steps(executed_actions[:, 0]),
        "executed_irrigation_flow_lps": align_steps(executed_actions[:, 1]),
        "drawdown_pump_reduction_lps": align_steps(drawdown_pump_reduction),
        "drawdown_pump_reduction_m3": align_steps(
            drawdown_pump_reduction * (10 * 60 / 1000)
        ),
        "tank_water_limited_irrigation_lps": align_steps(water_limited_irrigation),
        "tank_water_limited_irrigation_m3": align_steps(
            water_limited_irrigation * (10 * 60 / 1000)
        ),
        "daily_ET0_mm": align_daily(crop_data["ET0"]),
        "daily_precipitation_mm": align_daily(crop_data["precipitation_mm"]),
        "daily_water_requirement_m3": align_daily(crop_data["v_reqs"]),
        "daily_actual_crop_et_mm": align_daily(crop_data["actual_crop_et_mm"]),
        "daily_potential_crop_et_mm": align_daily(crop_data["potential_crop_et_mm"]),
        "days_since_plantation": align_daily(crop_data["days_since_plantation"]),
    }
    for layer_index in range(soil_moisture_aligned.shape[1]):
        data[f"soil_moisture_theta_top_to_bottom_{layer_index}"] = (
            soil_moisture_aligned[:, layer_index]
        )
    return pd.DataFrame(data)


def write_trajectory_csv(
    scenario_name: str,
    controller_name: str,
    mg_data: dict[str, np.ndarray],
    crop_data: dict[str, np.ndarray],
    soil_data: dict[str, np.ndarray],
    total_days: int,
    output_dir: Path | None = None,
) -> Path:
    controller_slug = {
        "WMS RL + EMS RL": "rl_rl",
        "WMS RL + EMS MPC": "rl_mpc",
        "WMS MPC + EMS RL": "mpc_rl",
        "WMS MPC + EMS MPC": "mpc_mpc",
    }[controller_name]
    output_path = (
        (output_dir or OUTPUT_DIR)
        / "ten_minute_trajectories"
        / scenario_name
        / f"{controller_slug}.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_trajectory_frame(mg_data, crop_data, soil_data, total_days).to_csv(
        output_path,
        index=False,
        float_format="%.8g",
    )
    return output_path


def make_controllers():
    wms_rl_model = SAC.load(str(ROOT / "logs/wms/weights_5/sac/best_model.zip"))
    ems_rl_model = TD3.load(str(ROOT / "logs/ems/weights_6/td3/best_model.zip"))
    pv_model = Forecaster(load_model(str(ROOT / "predictive_models/pv_model.pt")))
    pd_model = Forecaster(load_model(str(ROOT / "predictive_models/pd_model.pt")))

    return wms_rl_model, ems_rl_model, pv_model, pd_model


def profile_fingerprint(config: ExperimentConfig) -> str:
    simulation = SimuEnv(
        irrigation_policy=None,
        ems_policy=None,
        seed=config.seed,
        experiment_config=config,
    )
    simulation.profile_rng.seed(config.seed)
    profile = np.zeros((config.total_days * 144, 2), dtype=np.float32)
    for day in range(config.total_days):
        simulation.update_10_min_weather()
        start = day * 144
        profile[start : start + 144, 0] = simulation.pv_daily_profile
        profile[start : start + 144, 1] = simulation.pd_daily_profile
    return hashlib.sha256(profile.tobytes()).hexdigest()


def compare_baseline_metrics(
    metrics: dict[str, float],
    reference: dict[str, float],
) -> tuple[dict[str, dict[str, float | bool]], list[str]]:
    comparison = {}
    failures = []
    for current_key, (reference_key, relative_tolerance, absolute_tolerance) in (
        BASELINE_METRIC_TOLERANCES.items()
    ):
        actual = metrics[current_key]
        expected = reference[reference_key]
        tolerance = max(abs(expected) * relative_tolerance, absolute_tolerance)
        matches = abs(actual - expected) <= tolerance
        comparison[current_key] = {
            "current": float(actual),
            "saved": float(expected),
            "difference": float(actual - expected),
            "allowed_difference": tolerance,
            "within_tolerance": matches,
        }
        if not matches:
            failures.append(current_key)
    return comparison, failures


def stage_et_totals(
    actual_et: np.ndarray,
    crop_days: np.ndarray,
    stage_durations: list[int],
) -> list[float]:
    stage_indices = np.searchsorted(np.cumsum(stage_durations), crop_days, side="left")
    return [
        float(np.sum(actual_et[(crop_days > 0) & (stage_indices == stage)]))
        for stage in range(len(stage_durations))
    ]


def run_ideal_reference(config: ExperimentConfig) -> dict[str, Any]:
    crop_profile = dict(config.crop.profile or potato)
    if config.crop.plantation_day is not None:
        crop_profile["plantation_day"] = config.crop.plantation_day
    cultivate_env = Cultivates(crop_params=[crop_profile])
    cultivate_env.start(seed=config.seed)
    weather_doy = config.initial_day_of_year
    crop = cultivate_env.crops[0]
    weather_data = (
        pd.read_csv(ROOT / "environments/Data/WMS/extracted_data.csv")
        .loc[lambda data: data["year"] == config.year]
        .set_index("doy")
    )
    field_capacity = np.array(
        [layer.theta_fc for layer in crop.soil.get_reversed_layers()],
        dtype=float,
    )
    actual_et = np.zeros(config.total_days, dtype=float)
    crop_days = np.zeros(config.total_days, dtype=int)

    for day in range(config.total_days):
        row = weather_data.loc[weather_doy]
        crop_was_active = crop.is_active()
        if crop_was_active:
            cultivate_env.set_initial_thetas(field_capacity)
        cultivate_env.step(
            [0.0],
            {
                "ET0": float(row["ET_0"]),
                "precipitation": float(row["precipitation"]),
            },
        )
        if crop_was_active:
            actual_et[day] = crop.crop_evapotranspiration
            crop_days[day] = crop.days_since_plantation
        weather_doy = max(1, (weather_doy + 1) % 365)

    ideal_stage_et = stage_et_totals(
        actual_et,
        crop_days,
        crop_profile["stages_duration"],
    )
    return {
        "description": (
            "Same crop and weather; soil moisture is restored to field capacity "
            "before each active crop day to represent an unconstrained, no-water-stress reference."
        ),
        "et0_year": config.year,
        "et0_start_doy": config.initial_day_of_year,
        "stage_actual_et_mm": ideal_stage_et,
    }


def calculate_metrics(
    simulation: SimuEnv,
    config: ExperimentConfig,
    ideal_stage_et: list[float],
) -> tuple[dict[str, float], dict[str, list[float]], list[dict[str, float]]]:
    mg_data, crop_data, _ = simulation.get_simu_data()
    observations = mg_data["mg_obs"]
    daily = mg_data["end_of_day_samples"]
    requirements = crop_data["v_reqs"]
    crop_observations = crop_data["cultivate_obs"]

    nonzero_demand = np.abs(requirements) > 1e-8
    errors = np.divide(
        np.abs(requirements - daily[:, 1]),
        np.maximum(np.abs(requirements), 1e-8),
        out=np.zeros_like(requirements),
        where=nonzero_demand,
    )
    ks = np.clip(crop_observations[:, 7], 0.0, 1.0)
    ky = crop_observations[1:, 10]
    legacy_daily_yield_factors = np.clip(1.0 - ky * (1.0 - ks[1:]), 0.0, 1.0)
    legacy_relative_yield = (
        0.0
        if np.any(legacy_daily_yield_factors == 0)
        else float(np.exp(np.mean(np.log(legacy_daily_yield_factors))))
    )
    stage_durations = config.crop.profile.get("stages_duration", potato["stages_duration"])
    ky_by_stage = config.crop.profile.get("Ky", potato["Ky"])
    stage_actual_et = stage_et_totals(
        crop_data["actual_crop_et_mm"],
        crop_data["days_since_plantation"],
        stage_durations,
    )
    stage_yield = []
    yield_factors = []
    for index, (actual_et, ideal_et, ky_stage) in enumerate(
        zip(stage_actual_et, ideal_stage_et, ky_by_stage, strict=True),
        start=1,
    ):
        actual_to_ideal_et = (
            float(np.clip(actual_et / ideal_et, 0.0, 1.0))
            if ideal_et > 0
            else 1.0
        )
        yield_factor = float(
            np.clip(1.0 - ky_stage * (1.0 - actual_to_ideal_et), 0.0, 1.0)
        )
        yield_factors.append(yield_factor)
        stage_yield.append(
            {
                "stage": index,
                "ky": float(ky_stage),
                "actual_et_mm": actual_et,
                "ideal_et_mm": ideal_et,
                "actual_to_ideal_et_percent": actual_to_ideal_et * 100,
                "yield_factor_percent": yield_factor * 100,
            }
        )
    metrics = {
        "legacy_relative_yield_percent": legacy_relative_yield * 100,
        "relative_yield_to_ideal_percent": float(np.prod(yield_factors) * 100),
        "season_actual_to_potential_et_percent": float(
            np.sum(crop_data["actual_crop_et_mm"])
            / max(np.sum(crop_data["potential_crop_et_mm"]), 1e-8)
            * 100
        ),
        "days_with_crop_water_stress": int(np.count_nonzero(ks[1:] < 0.999)),
        "water_requirement_m3": float(np.sum(requirements)),
        "water_delivered_m3": float(np.sum(daily[:, 1])),
        "water_tracking_error_percent": float(
            np.mean(errors[nonzero_demand]) * 100 if np.any(nonzero_demand) else 0.0
        ),
        "energy_deficit_proxy_kwh": float(
            np.sum(np.clip(-observations[:, 5], 0.0, np.inf))
        ),
        "grid_import_kwh": float(np.sum(mg_data["mg_grid_import_kwh"])),
        "energy_surplus_proxy_kwh": float(
            np.sum(np.clip(observations[:, 5], 0.0, np.inf))
        ),
        "net_electrical_energy_kwh": float(
            np.sum(
                (mg_data["mg_dis"][:, 0] - mg_data["mg_dis"][:, 1] - observations[1:, 3])
                * 600
                / 3600
            )
        ),
        "net_residual_energy_kwh": float(np.sum(observations[:, 5])),
        "final_battery_soc_kwh": float(observations[-1, 4]),
        "minimum_battery_soc_kwh": float(np.min(observations[:, 4])),
        "minimum_tank_volume_m3": float(np.min(observations[:, 0])),
        "maximum_drawdown_m": float(np.max(observations[:, 2])),
    }
    series = {
        "daily_water_requirement_m3": requirements.astype(float).tolist(),
        "daily_water_delivered_m3": daily[:, 1].astype(float).tolist(),
        "daily_battery_soc_kwh": daily[:, 4].astype(float).tolist(),
        "daily_tank_volume_m3": daily[:, 0].astype(float).tolist(),
        "daily_drawdown_m": daily[:, 2].astype(float).tolist(),
        "daily_crop_water_stress_coefficient": ks[1:].astype(float).tolist(),
        "daily_et0_mm_day": crop_data["ET0"].astype(float).tolist(),
        "daily_actual_crop_et_mm": crop_data["actual_crop_et_mm"].astype(float).tolist(),
        "daily_potential_crop_et_mm": crop_data["potential_crop_et_mm"].astype(float).tolist(),
        "days_since_plantation": crop_data["days_since_plantation"].astype(int).tolist(),
    }
    return metrics, series, stage_yield


def run_scenario(
    name: str,
    description: str,
    config: ExperimentConfig,
    controller_assets: tuple[Any, ...],
    baseline_metrics: dict[str, dict[str, float]],
    expected_profile_hash: str,
    expected_initial_state: list[float],
    expected_initial_soil: list[float],
    validate_reference_baseline: bool,
    existing_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wms_rl_model, ems_rl_model, pv_model, pd_model = controller_assets
    ideal_reference_started = time.perf_counter()
    ideal_reference = run_ideal_reference(config)
    results: dict[str, Any] = existing_results or {
        "description": description,
        "configuration": json.loads(json.dumps(asdict(config))),
        "ideal_reference": ideal_reference,
        "controllers": {},
    }
    results.setdefault("scenario_name", name)
    results["in_progress"] = True
    results.setdefault(
        "ideal_reference_wall_seconds",
        time.perf_counter() - ideal_reference_started,
    )
    ideal_stage_et = results["ideal_reference"]["stage_actual_et_mm"]

    combinations = (
        ("WMS RL + EMS RL", "rl", "rl"),
        ("WMS RL + EMS MPC", "rl", "mpc"),
        ("WMS MPC + EMS RL", "mpc", "rl"),
        ("WMS MPC + EMS MPC", "mpc", "mpc"),
    )
    fingerprints: dict[str, Any] | None = None
    for existing_label, existing_case in results["controllers"].items():
        if "grid_import_kwh" not in existing_case.get("metrics", {}):
            raise RuntimeError(
                f"Saved {name}/{existing_label} result predates grid-import accounting; "
                "rerun without --resume."
            )
        current_fingerprints = existing_case["input_fingerprints"]
        if "daily_precipitation_sha256" not in current_fingerprints:
            raise RuntimeError(
                f"Saved {name}/{existing_label} result predates climate-season tracking; "
                "rerun without --resume."
            )
        if current_fingerprints["pv_load_profile_sha256"] != expected_profile_hash:
            raise RuntimeError(
                f"Saved {name}/{existing_label} result used a different PV/load profile."
            )
        if name == "baseline_85d":
            if not np.allclose(
                current_fingerprints["initial_microgrid_state"],
                expected_initial_state,
            ) or not np.allclose(
                current_fingerprints["initial_soil_moisture_by_layer"],
                expected_initial_soil,
            ):
                raise RuntimeError(
                    f"Saved {name}/{existing_label} result has different initial states."
                )
            if validate_reference_baseline:
                comparison, failures = compare_baseline_metrics(
                    existing_case["metrics"],
                    baseline_metrics[existing_label],
                )
                results.setdefault("baseline_metric_comparison", {})[
                    existing_label
                ] = comparison
                if failures:
                    results.setdefault("baseline_validation_failures", {})[
                        existing_label
                    ] = failures
                else:
                    results.setdefault("baseline_validation_failures", {}).pop(
                        existing_label, None
                    )
        if fingerprints is None:
            fingerprints = current_fingerprints
        elif (
            current_fingerprints["daily_et0_sha256"]
            != fingerprints["daily_et0_sha256"]
            or current_fingerprints["daily_precipitation_sha256"]
            != fingerprints["daily_precipitation_sha256"]
            or current_fingerprints["pv_load_profile_sha256"]
            != fingerprints["pv_load_profile_sha256"]
            or not np.allclose(
                current_fingerprints["initial_microgrid_state"],
                fingerprints["initial_microgrid_state"],
            )
            or not np.allclose(
                current_fingerprints["initial_soil_moisture_by_layer"],
                fingerprints["initial_soil_moisture_by_layer"],
            )
        ):
            raise RuntimeError(
                f"Saved {name} controller cases used different profiles or initial states."
            )
    for label, wms_kind, ems_kind in combinations:
        if label in results["controllers"]:
            continue
        np.random.seed(config.seed)
        random.seed(config.seed)

        if wms_kind == "rl":
            irrigation = RLIrrigationPolicy(
                1, wms_rl_model, isNormalized=True, year=config.year
            )
        else:
            crop_profile = dict(config.crop.profile or potato)
            if config.crop.plantation_day is not None:
                crop_profile["plantation_day"] = config.crop.plantation_day
            irrigation = MPCIrrigationPolicy(
                1,
                Cultivates(crop_params=[crop_profile]),
                year=config.year,
            )

        if ems_kind == "rl":
            pumping = RLPumpingPolicy(
                1,
                ems_rl_model,
                isNormalized=True,
            )
        else:
            pumping = MPCPumpingPolicy(
                pv_model=pv_model,
                pd_model=pd_model,
                tank_capacity_m3=config.tank.capacity_m3,
                tank_minimum_m3=config.tank.minimum_m3,
                battery_capacity_kwh=config.battery.capacity_kwh,
                battery_minimum_kwh=config.battery.minimum_soc_kwh,
                battery_maximum_power_kw=config.battery.maximum_power_kw,
                charging_efficiency=config.battery.charging_efficiency,
                discharging_efficiency=config.battery.discharging_efficiency,
                maximum_pump_flow_ls=config.tank.maximum_pump_flow_ls,
                maximum_irrigation_flow_ls=config.tank.maximum_irrigation_flow_ls,
            )

        simulation = SimuEnv(
            irrigation_policy=irrigation,
            ems_policy=pumping,
            seed=config.seed,
            experiment_config=config,
        )
        if ems_kind == "mpc":
            pumping.init_buffer(
                np.concatenate(
                    (simulation.prev_pv_daily_profile, simulation.pv_daily_profile)
                ),
                simulation.pd_daily_profile,
            )

        print(
            f"[{name}] Running {label} for {config.total_days} days...",
            flush=True,
        )
        simulation_started = time.perf_counter()
        process_started = time.process_time()
        simulation.run(
            init_doy=config.initial_day_of_year,
            total_days=config.total_days,
            seed=config.seed,
        )
        simulation_wall_seconds = time.perf_counter() - simulation_started
        simulation_cpu_seconds = time.process_time() - process_started
        mg_data, crop_data, soil_data = simulation.get_simu_data()
        if not np.all(np.isfinite(crop_data["ET0"])) or np.any(crop_data["ET0"] <= 0):
            raise RuntimeError(f"{name}/{label} has invalid daily ET0 values.")
        if len(crop_data["ET0"]) != config.total_days:
            raise RuntimeError(f"{name}/{label} did not record ET0 for every simulated day.")
        initial_state = mg_data["mg_obs"][0].astype(float)
        initial_soil = crop_data["initial_soil_moisture"].astype(float)
        profile_hash = hashlib.sha256(mg_data["mg_dis"].tobytes()).hexdigest()
        et0_hash = hashlib.sha256(crop_data["ET0"].tobytes()).hexdigest()
        precipitation_hash = hashlib.sha256(
            crop_data["precipitation_mm"].tobytes()
        ).hexdigest()
        if profile_hash != expected_profile_hash:
            raise RuntimeError(
                f"{name}/{label} PV/load profile hash {profile_hash} does not match "
                f"the 85-day baseline {expected_profile_hash}."
            )
        current_fingerprints = {
            "pv_load_profile_sha256": profile_hash,
            "daily_et0_sha256": et0_hash,
            "daily_precipitation_sha256": precipitation_hash,
            "initial_microgrid_state": initial_state.tolist(),
            "initial_soil_moisture_by_layer": initial_soil.tolist(),
        }
        if name == "baseline_85d":
            if not np.allclose(initial_state, expected_initial_state):
                raise RuntimeError(
                    f"{label} initial microgrid state does not match the saved baseline."
                )
            if not np.allclose(initial_soil, expected_initial_soil):
                raise RuntimeError(
                    f"{label} initial soil moisture does not match the saved baseline."
                )
        if fingerprints is None:
            fingerprints = current_fingerprints
        else:
            if profile_hash != fingerprints["pv_load_profile_sha256"]:
                raise RuntimeError(f"{name}/{label} used a different PV/load profile.")
            if (
                et0_hash != fingerprints["daily_et0_sha256"]
                or precipitation_hash
                != fingerprints["daily_precipitation_sha256"]
            ):
                raise RuntimeError(f"{name}/{label} used a different daily climate profile.")
            if not np.allclose(initial_state, fingerprints["initial_microgrid_state"]):
                raise RuntimeError(f"{name}/{label} started from a different microgrid state.")
            if not np.allclose(initial_soil, fingerprints["initial_soil_moisture_by_layer"]):
                raise RuntimeError(f"{name}/{label} started from different soil moisture.")

        metrics, series, stage_yield = calculate_metrics(
            simulation,
            config,
            ideal_stage_et,
        )
        trajectory_path = write_trajectory_csv(
            name,
            label,
            mg_data,
            crop_data,
            soil_data,
            config.total_days,
        )
        commanded_actions_by_day = mg_data["mg_actions"].reshape(
            config.total_days, 144, 2
        )
        executed_actions_by_day = mg_data["mg_executed_actions"].reshape(
            config.total_days, 144, 2
        )
        observations_by_day = mg_data["mg_obs"][1:].reshape(config.total_days, 144, 7)
        grid_import_by_day = mg_data["mg_grid_import_kwh"].reshape(
            config.total_days, 144
        )
        series.update(
            {
                "daily_aquifer_pumping_m3": (
                    np.sum(executed_actions_by_day[:, :, 0], axis=1) * (600 / 1000)
                ).astype(float).tolist(),
                "daily_irrigation_flow_m3": (
                    np.sum(executed_actions_by_day[:, :, 1], axis=1) * (600 / 1000)
                ).astype(float).tolist(),
                "daily_pumping_command_m3": (
                    np.sum(commanded_actions_by_day[:, :, 0], axis=1) * (600 / 1000)
                ).astype(float).tolist(),
                "daily_irrigation_command_m3": (
                    np.sum(commanded_actions_by_day[:, :, 1], axis=1) * (600 / 1000)
                ).astype(float).tolist(),
                "daily_energy_deficit_proxy_kwh": np.sum(
                    np.clip(-observations_by_day[:, :, 5], 0.0, np.inf),
                    axis=1,
                )
                .astype(float)
                .tolist(),
                "daily_grid_import_kwh": np.sum(grid_import_by_day, axis=1)
                .astype(float)
                .tolist(),
                "daily_energy_surplus_proxy_kwh": np.sum(
                    np.clip(observations_by_day[:, :, 5], 0.0, np.inf),
                    axis=1,
                )
                .astype(float)
                .tolist(),
            }
        )
        series["soil_moisture_by_layer"] = {
            key: values.astype(float).tolist()
            for key, values in soil_data.items()
            if key.endswith("_0")
        }
        solver_calls = getattr(pumping, "solver_calls", 0)
        timing = {
            "simulation_wall_seconds": float(simulation_wall_seconds),
            "simulation_cpu_seconds": float(simulation_cpu_seconds),
            "simulated_days_per_second": float(config.total_days / simulation_wall_seconds),
            "ten_minute_steps_per_second": float(
                config.total_days * 144 / simulation_wall_seconds
            ),
            "solver_build_seconds": float(getattr(pumping, "solver_build_seconds", 0.0)),
            "solver_solve_seconds": float(getattr(pumping, "solver_solve_seconds", 0.0)),
            "solver_calls": int(solver_calls),
            "solver_cache_hits": int(getattr(pumping, "solver_cache_hits", 0)),
            "solver_cache_misses": int(getattr(pumping, "solver_cache_misses", 0)),
            "solver_cache_size": len(getattr(pumping, "_solver_cache", {})),
            "solver_cache_hit_ratio": float(
                getattr(pumping, "solver_cache_hits", 0) / solver_calls
                if solver_calls
                else 0.0
            ),
        }
        baseline_comparison: dict[str, dict[str, float | bool]] = {}
        baseline_failures = []
        if name == "baseline_85d" and validate_reference_baseline:
            baseline_comparison, baseline_failures = compare_baseline_metrics(
                metrics,
                baseline_metrics[label],
            )
        results["controllers"][label] = {
            "metrics": metrics,
            "timing": timing,
            "stage_yield_components": stage_yield,
            "daily_series": series,
            "input_fingerprints": current_fingerprints,
            "ten_minute_trajectory_csv": trajectory_path.relative_to(ROOT).as_posix(),
        }
        if name == "baseline_85d" and validate_reference_baseline:
            results.setdefault("baseline_metric_comparison", {})[label] = (
                baseline_comparison
            )
            if baseline_failures:
                results.setdefault("baseline_validation_failures", {})[
                    label
                ] = baseline_failures
            else:
                results.setdefault("baseline_validation_failures", {}).pop(
                    label, None
                )
        results["completed_controller_pairings"] = list(results["controllers"])
        (OUTPUT_DIR / f"{name}.json").write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )
        if baseline_failures:
            print(
                f"[{name}] Baseline comparison warning for {label}: "
                f"{', '.join(baseline_failures)} exceed configured tolerances.",
                flush=True,
            )
        print(f"[{name}] Completed {label}: {metrics}", flush=True)

    results["input_fingerprints"] = fingerprints
    results["scenario_wall_seconds"] = results["ideal_reference_wall_seconds"] + sum(
        case["timing"]["simulation_wall_seconds"]
        for case in results["controllers"].values()
    )
    results["in_progress"] = False
    if name != "baseline_85d":
        results["baseline_validation"] = "not applicable"
    elif validate_reference_baseline:
        if results.get("baseline_validation_failures"):
            failure_details = "; ".join(
                f"{controller}: {', '.join(metrics)}"
                for controller, metrics in results[
                    "baseline_validation_failures"
                ].items()
            )
            results["baseline_validation"] = (
                "completed with metric differences beyond tolerance: "
                f"{failure_details}"
            )
        else:
            results["baseline_validation"] = (
                "passed against simu_results/wef_ms/summary.csv"
            )
    else:
        results["baseline_validation"] = (
            "not performed; ET0 year/start day differs from the reference run"
        )
    output_path = OUTPUT_DIR / f"{name}.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def write_summary(results: dict[str, dict[str, Any]]) -> None:
    rows = []
    for run_label, scenario_data in results.items():
        config = scenario_data["configuration"]
        for controller, result in scenario_data["controllers"].items():
            rows.append(
                {
                    "scenario": scenario_data.get("scenario_name", run_label),
                    "et0_year": config["year"],
                    "et0_start_doy": config["initial_day_of_year"],
                    "controller_pair": controller,
                    **result["metrics"],
                    **result["timing"],
                }
            )

    columns = list(rows[0])
    csv_path = OUTPUT_DIR / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    metric_labels = (
        ("relative_yield_to_ideal_percent", "Stage-wise ET yield vs ideal (%)"),
        ("legacy_relative_yield_percent", "Legacy relative-yield proxy (%)"),
        ("water_tracking_error_percent", "Water tracking error (%)"),
        ("energy_deficit_proxy_kwh", "Energy-deficit proxy (kWh)"),
        ("grid_import_kwh", "Grid imports (kWh)"),
        ("water_delivered_m3", "Water delivered (m³)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    for axis, (metric, title) in zip(axes.flat, metric_labels):
        x = np.arange(len(CONTROLLER_NAMES))
        width = 0.8 / len(results)
        for scenario_index, (scenario, scenario_data) in enumerate(results.items()):
            config = scenario_data["configuration"]
            values = [
                scenario_data["controllers"][controller]["metrics"][metric]
                for controller in CONTROLLER_NAMES
            ]
            axis.bar(
                x - 0.4 + width / 2 + scenario_index * width,
                values,
                width,
                label=(
                    f"{scenario_data.get('scenario_name', scenario)} / "
                    f"ET0 {config['year']} DOY {config['initial_day_of_year']}"
                ),
            )
        axis.set_title(title)
        axis.set_xticks(x, ["RL/RL", "RL/MPC", "MPC/RL", "MPC/MPC"], rotation=15)
        axis.grid(axis="y", alpha=0.3)
    axes[0, 0].legend()
    figure.suptitle("Crop-season controller comparison across ET0 profiles and scenarios")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "controller_comparison.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(rows))
    labels = [
        f"ET0 {row['et0_year']} DOY {row['et0_start_doy']}\n"
        f"{row['scenario']} / {row['controller_pair']}"
        for row in rows
    ]
    axes[0].bar(x, [row["simulation_wall_seconds"] for row in rows])
    axes[0].set_title("Simulation wall time")
    axes[0].set_ylabel("Seconds")
    axes[1].bar(
        x - 0.2,
        [row["solver_build_seconds"] for row in rows],
        width=0.4,
        label="Solver build",
    )
    axes[1].bar(
        x + 0.2,
        [row["solver_solve_seconds"] for row in rows],
        width=0.4,
        label="Solver solve",
    )
    axes[1].set_title("EMS MPC solver time")
    axes[1].set_ylabel("Seconds")
    axes[1].legend()
    for axis in axes:
        axis.set_xticks(x, labels, rotation=75, ha="right", fontsize=7)
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "computation_time.png", dpi=180)
    plt.close(figure)

    for run_label, scenario_data in results.items():
        scenario = scenario_data.get("scenario_name", run_label)
        figure, axes = plt.subplots(7, 1, figsize=(13, 21), sharex=True)
        et0_axis = axes[6].twinx()
        for controller in CONTROLLER_NAMES:
            series = scenario_data["controllers"][controller]["daily_series"]
            axes[0].plot(
                series["daily_water_requirement_m3"],
                linestyle="--",
                alpha=0.45,
                label=f"{controller} required",
            )
            axes[0].plot(
                series["daily_water_delivered_m3"],
                label=f"{controller} delivered",
            )
            axes[1].plot(
                series["daily_aquifer_pumping_m3"],
                label=f"{controller} pumped",
            )
            axes[1].plot(
                series["daily_irrigation_flow_m3"],
                linestyle="--",
                label=f"{controller} irrigation flow",
            )
            axes[2].plot(series["daily_tank_volume_m3"], label=controller)
            axes[3].plot(series["daily_drawdown_m"], label=controller)
            axes[4].plot(series["daily_battery_soc_kwh"], label=controller)
            axes[5].plot(
                series["daily_crop_water_stress_coefficient"],
                label=controller,
            )
            for layer, values in series["soil_moisture_by_layer"].items():
                axes[6].plot(values, label=f"{controller} {layer}")
        et0_axis.plot(
            next(iter(scenario_data["controllers"].values()))["daily_series"][
                "daily_et0_mm_day"
            ],
            linestyle=":",
            color="black",
            label="ET₀",
        )
        axes[0].set_ylabel("Delivered / required (m³/day)")
        axes[1].set_ylabel("Executed flow (m³/day)")
        axes[2].set_ylabel("Tank volume (m³)")
        axes[3].set_ylabel("Aquifer drawdown (m)")
        axes[4].set_ylabel("Battery SoC (kWh)")
        axes[5].set_ylabel("Crop Ks")
        axes[6].set_ylabel("Soil volumetric water content θ")
        et0_axis.set_ylabel("ET₀ (mm/day)")
        axes[6].set_xlabel("Crop-season day")
        for axis in axes:
            axis.grid(alpha=0.3)
            axis.legend(fontsize=6, ncol=3)
        et0_axis.legend(fontsize=7, loc="upper right")
        config = scenario_data["configuration"]
        figure.suptitle(
            f"Daily states: {scenario.replace('_', ' ')} / ET0 "
            f"{config['year']} DOY {config['initial_day_of_year']}"
        )
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{run_label}_daily_traces.png", dpi=180)
        plt.close(figure)

    selected_profiles = sorted(
        {
            (
                scenario_data["configuration"]["year"],
                scenario_data["configuration"]["initial_day_of_year"],
            )
            for scenario_data in results.values()
        }
    )
    profile_description = ", ".join(
        f"year {year}, DOY {start_doy}" for year, start_doy in selected_profiles
    )
    markdown = [
        "# WEF system scenario results",
        "",
        f"Each run simulates an 85-day potato season. Selected ET0/precipitation windows: {profile_description}.",
        "Each window uses daily climate records from the selected year and starting day-of-year; all resource",
        "scenarios within that window share the same climate sequence. The reference baseline check applies only",
        "to the original 2018, day-295 window. Resource scenarios retain seed 42.",
        "ET-stage yield is a model estimate relative to an ideal reference, not measured harvested mass.",
        "Grid imports assume an unlimited grid and are calculated from the bus-side residual after PV and actual battery dispatch. "
        "The battery-manager energy-deficit proxy is retained as a separate diagnostic.",
        "Aquifer drawdown is modeled, but finite aquifer storage capacity is not.",
        "Water-flow plots show executed controller flows; daily irrigation volume is the model's cumulative tank outflow.",
        "",
        "## Scenario settings",
    ]
    for run_label, scenario_data in results.items():
        config = scenario_data["configuration"]
        scenario = scenario_data.get("scenario_name", run_label)
        markdown.extend(
            [
                f"- **{scenario}** — {scenario_data['description']} "
                f"ET0/precipitation year {config['year']}, start DOY "
                f"{config['initial_day_of_year']}; "
                f"Battery: {config['battery']['capacity_kwh']:g} kWh "
                f"(initial SoC {config['battery']['initial_soc_kwh']:g} kWh); "
                f"tank: {config['tank']['capacity_m3']:g} m³ "
                f"(initial {config['tank']['initial_m3']:g} m³); "
                f"initial soil moisture by layer: "
                f"{', '.join(f'{value:g}' for value in config['crop']['initial_soil_moisture'])}; "
                f"aquifer transmissivity: {config['aquifer']['transmissivity_m2_s']:.3g} m²/s; "
                f"baseline validation: {scenario_data['baseline_validation']}; "
                f"ideal ET by crop stage: "
                f"{', '.join(f'{value:.1f}' for value in scenario_data['ideal_reference']['stage_actual_et_mm'])} mm.",
            ]
        )
    markdown.extend(
        [
            "",
            "| ET0 year | Start DOY | Scenario | Controller pairing | Legacy yield proxy (%) | ET-stage yield (%) | Water tracking error (%) | Energy deficit proxy (kWh) | Grid imports (kWh) | Water delivered (m³) |",
            "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        markdown.append(
            f"| {row['et0_year']} | {row['et0_start_doy']} | "
            f"{row['scenario']} | {row['controller_pair']} | "
            f"{row['legacy_relative_yield_percent']:.2f} | "
            f"{row['relative_yield_to_ideal_percent']:.2f} | "
            f"{row['water_tracking_error_percent']:.2f} | "
            f"{row['energy_deficit_proxy_kwh']:.2f} | "
            f"{row['grid_import_kwh']:.2f} | "
            f"{row['water_delivered_m3']:.2f} | "
        )
    reference_baselines = [
        (run_label, scenario_data)
        for run_label, scenario_data in results.items()
        if scenario_data.get("scenario_name", run_label) == "baseline_85d"
        and scenario_data.get("baseline_metric_comparison")
    ]
    if reference_baselines:
        markdown.extend(
            [
                "",
                "## Reference baseline replay differences",
                "",
                "PV/load and initial-state fingerprints match the saved run. The cached MPC replay is not bit-for-bit "
                "identical; the table lists metric deltas larger than 0.01 in their respective units. "
                "Per-metric acceptance limits and all deltas are recorded in the canonical "
                "ET0-window folder's `baseline_85d.json`.",
                "",
                "| Controller pairing | Metric | Saved run | Cached replay | Difference | Allowed difference |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for run_label, baseline in reference_baselines:
            config = baseline["configuration"]
            for controller, comparisons in baseline["baseline_metric_comparison"].items():
                for metric, comparison in comparisons.items():
                    if abs(comparison["difference"]) > 0.01:
                        markdown.append(
                            f"| ET0 {config['year']} DOY {config['initial_day_of_year']} / "
                            f"{controller} | {metric} | "
                            f"{comparison['saved']:.4f} | {comparison['current']:.4f} | "
                            f"{comparison['difference']:+.4f} | "
                            f"±{comparison['allowed_difference']:.4f} |"
                        )
    markdown.extend(
        [
            "",
            "## Computation time",
            "",
            "| ET0 year | Start DOY | Scenario | Controller pairing | Simulation wall time (s) | Simulated days/s | EMS solver build (s) | EMS solver solve (s) | Solver calls | Cache hits/misses | Cache size |",
            "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        markdown.append(
            f"| {row['et0_year']} | {row['et0_start_doy']} | "
            f"{row['scenario']} | {row['controller_pair']} | "
            f"{row['simulation_wall_seconds']:.2f} | "
            f"{row['simulated_days_per_second']:.4f} | "
            f"{row['solver_build_seconds']:.2f} | "
            f"{row['solver_solve_seconds']:.2f} | "
            f"{row['solver_calls']} | "
            f"{row['solver_cache_hits']}/{row['solver_cache_misses']} | "
            f"{row['solver_cache_size']} |"
        )
    markdown.extend(
        [
            "",
            "Season-specific configurations and daily time series are in JSON files under each ET0-window folder.",
            "Plots: `controller_comparison.png`, `computation_time.png`, and one `*_daily_traces.png` per scenario.",
        ]
    )
    (OUTPUT_DIR / "results.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def main() -> None:
    global OUTPUT_DIR

    parser = argparse.ArgumentParser(description="Run WEF crop-season scenarios.")
    parser.add_argument(
        "--scenario",
        choices=("baseline_85d", "constrained_resources", "stress_test"),
        help="Run only one fixed 85-day scenario.",
    )
    parser.add_argument(
        "--et0-seasons",
        nargs="+",
        type=parse_et0_season,
        default=[(DEFAULT_ET0_YEAR, DEFAULT_ET0_START_DOY)],
        metavar="YEAR:START_DOY",
        help=(
            "Run each selected 85-day ET0/precipitation window, for example "
            "--et0-seasons 2018:295 2018:120 2018:210."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from matching per-scenario JSON checkpoints in the output folder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for scenario JSON, summaries, plots, and trajectories.",
    )
    args = parser.parse_args()
    if len(set(args.et0_seasons)) != len(args.et0_seasons):
        parser.error("--et0-seasons cannot contain duplicate year/start-day pairs.")
    try:
        validate_et0_seasons(args.et0_seasons)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    OUTPUT_DIR = args.output_dir.resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "trajectory_metadata.json").write_text(
        json.dumps(
            {
                "sample_interval_minutes": 10,
                "rows_per_controller": BASELINE_DAYS * 144 + 1,
                "row_alignment": (
                    "Row 0 is the initial state. Each later row contains the microgrid "
                    "state after the interval, with that interval's disturbances and "
                    "commanded/executed actions aligned to it."
                ),
                "soil_moisture": (
                    "Recorded at the start of each 10-minute interval. Soil and crop "
                    "dynamics update daily, so soil values repeat within each day; "
                    "columns are ordered top-to-bottom."
                ),
                "daily_fields": (
                    "Daily ET0, precipitation, water requirement, actual/potential crop ET, "
                    "and days since plantation are repeated across that day's 144 intervals."
                ),
                "constraint_curtailment_fields": (
                    "Per-interval drawdown_pump_reduction_lps and "
                    "tank_water_limited_irrigation_lps record commanded flow "
                    "curtailed by the 1 m drawdown limit and tank water availability; "
                    "matching volume columns use each 10-minute interval."
                ),
                "energy_accounting": (
                    "grid_import_kw and grid_import_kwh are the bus-side deficit after "
                    "PV, domestic load, pump load, and actual battery dispatch; grid "
                    "imports are unlimited. energy_residual_kwh remains a separate "
                    "battery-manager proxy."
                ),
                "initial_row_action_fields": "NaN",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    reference_path = ROOT / "simu_results/wef_ms/summary.csv"
    metadata_path = ROOT / "simu_results/wef_ms/run_metadata.json"
    with reference_path.open(encoding="utf-8", newline="") as stream:
        reference_rows = list(csv.DictReader(stream))
    reference_by_case = {
        row["simulation_case"]: {
            key: float(value)
            for key, value in row.items()
            if key not in {"simulation_case", "days"}
        }
        for row in reference_rows
    }
    controller_reference_names = {
        "WMS RL + EMS RL": "RL_RL",
        "WMS RL + EMS MPC": "RL_MPC",
        "WMS MPC + EMS RL": "MPC_RL",
        "WMS MPC + EMS MPC": "MPC_MPC",
    }
    baseline_metrics = {
        controller: reference_by_case[reference_name]
        for controller, reference_name in controller_reference_names.items()
    }
    with metadata_path.open(encoding="utf-8") as stream:
        reference_metadata = json.load(stream)
    if (
        reference_metadata["simulation_days"] != BASELINE_DAYS
        or reference_metadata["seed"] != 42
        or reference_metadata["year"] != 2018
        or reference_metadata["initial_day_of_year"] != 295
    ):
        raise RuntimeError(f"{metadata_path} does not describe the expected 85-day baseline.")
    baseline_config = build_scenarios()["baseline_85d"][1]
    configured_initial_state = [
        baseline_config.tank.initial_m3,
        0.0,
        0.0,
        0.0,
        baseline_config.battery.initial_soc_kwh,
        0.0,
        0.0,
    ]
    if not np.allclose(
        configured_initial_state,
        reference_metadata["initial_microgrid_state"],
    ):
        raise RuntimeError("The configured baseline microgrid state differs from the saved run.")
    if not np.allclose(
        baseline_config.crop.initial_soil_moisture,
        reference_metadata["initial_soil_moisture_by_layer"],
    ):
        raise RuntimeError("The configured baseline soil moisture differs from the saved run.")
    if profile_fingerprint(baseline_config) != reference_metadata["pv_load_profile_sha256"]:
        raise RuntimeError("The configured PV/load profiles do not reproduce the saved baseline.")
    root_output_dir = OUTPUT_DIR
    completed: dict[str, dict[str, Any]] = {}
    for et0_year, et0_start_doy in args.et0_seasons:
        window_label = f"et0_{et0_year}_doy{et0_start_doy:03d}"
        OUTPUT_DIR = root_output_dir / window_label
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        season_scenarios = build_scenarios(et0_year, et0_start_doy)
        if args.scenario:
            season_scenarios = {
                args.scenario: season_scenarios[args.scenario]
            }
        season_completed: dict[str, dict[str, Any]] = {}
        for name, (description, config) in season_scenarios.items():
            print(
                f"Preparing scenario: {name} "
                f"(ET0 year {et0_year}, start DOY {et0_start_doy})",
                flush=True,
            )
            existing_results = None
            checkpoint_path = OUTPUT_DIR / f"{name}.json"
            if args.resume and checkpoint_path.exists():
                existing_results = json.loads(
                    checkpoint_path.read_text(encoding="utf-8")
                )
                expected_config = json.loads(json.dumps(asdict(config)))
                if existing_results["configuration"] != expected_config:
                    raise RuntimeError(
                        f"Cannot resume {window_label}/{name}: its saved "
                        "configuration differs from this suite."
                    )
            assets = make_controllers()
            scenario_result = run_scenario(
                name,
                description,
                config,
                assets,
                baseline_metrics,
                reference_metadata["pv_load_profile_sha256"],
                reference_metadata["initial_microgrid_state"],
                reference_metadata["initial_soil_moisture_by_layer"],
                validate_reference_baseline=(
                    name == "baseline_85d"
                    and et0_year == DEFAULT_ET0_YEAR
                    and et0_start_doy == DEFAULT_ET0_START_DOY
                ),
                existing_results=existing_results,
            )
            season_completed[name] = scenario_result
            completed[f"{window_label}_{name}"] = scenario_result
            for earlier_scenario, earlier_results in season_completed.items():
                earlier_fingerprints = earlier_results["input_fingerprints"]
                current_fingerprints = scenario_result["input_fingerprints"]
                if (
                    current_fingerprints["pv_load_profile_sha256"]
                    != earlier_fingerprints["pv_load_profile_sha256"]
                    or current_fingerprints["daily_et0_sha256"]
                    != earlier_fingerprints["daily_et0_sha256"]
                    or current_fingerprints["daily_precipitation_sha256"]
                    != earlier_fingerprints["daily_precipitation_sha256"]
                ):
                    raise RuntimeError(
                        f"{window_label}/{name} and {earlier_scenario} used "
                        "different PV/load or climate profiles."
                    )
        OUTPUT_DIR = root_output_dir
        (root_output_dir / window_label / "suite_metadata.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "reference_run": str(reference_path.relative_to(ROOT)),
                    "reference_metadata": str(metadata_path.relative_to(ROOT)),
                    "et0_year": et0_year,
                    "et0_start_doy": et0_start_doy,
                    "completed_scenarios": list(season_completed),
                    "comparison_basis": (
                        f"85 days, seed 42, year {et0_year}, day-of-year "
                        f"{et0_start_doy}, potato, matched PV/load, ET0, "
                        "and precipitation profiles"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    write_summary(completed)
    (root_output_dir / "suite_metadata.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "reference_run": str(reference_path.relative_to(ROOT)),
                "reference_metadata": str(metadata_path.relative_to(ROOT)),
                "selected_et0_seasons": [
                    {"year": year, "start_doy": start_doy}
                    for year, start_doy in args.et0_seasons
                ],
                "completed_runs": list(completed),
                "comparison_basis": (
                    "85 days per run, seed 42, potato, matched PV/load profiles; "
                    "daily ET0 and precipitation vary by selected climate window"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
