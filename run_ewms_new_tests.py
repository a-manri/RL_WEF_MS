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
    AquiferConfig,
    BatteryConfig,
    CropConfig,
    ExperimentConfig,
    TankConfig,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "ewms_85d_scenarios"
BASELINE_DAYS = 85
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


def build_scenarios() -> dict[str, tuple[str, ExperimentConfig]]:
    base = ExperimentConfig(
        year=2018,
        seed=42,
        initial_day_of_year=295,
        total_days=BASELINE_DAYS,
        field_area_m2=1000.0,
        crop=CropConfig(
            profile=dict(potato),
            initial_soil_moisture=BASELINE_SOIL_MOISTURE,
        ),
    )
    constrained = replace(
        base,
        battery=BatteryConfig(
            capacity_kwh=75.0,
            minimum_soc_kwh=15.0,
            maximum_power_kw=75.0,
            initial_soc_kwh=45.0,
        ),
        tank=TankConfig(
            capacity_m3=3.0,
            minimum_m3=0.3,
            initial_m3=0.8,
        ),
        aquifer=AquiferConfig(
            transmissivity_m2_s=base.aquifer.transmissivity_m2_s * 0.5,
            storage_coefficient=0.19,
            well_radius_m=base.aquifer.well_radius_m,
        ),
        crop=replace(
            base.crop,
            initial_soil_moisture=(0.16, 0.17, 0.18, 0.19, 0.20),
        ),
    )
    stress = replace(
        base,
        battery=BatteryConfig(
            capacity_kwh=40.0,
            minimum_soc_kwh=8.0,
            maximum_power_kw=35.0,
            initial_soc_kwh=10.0,
        ),
        tank=TankConfig(
            capacity_m3=2.2,
            minimum_m3=0.2,
            initial_m3=0.35,
            maximum_pump_flow_ls=0.7,
            maximum_irrigation_flow_ls=0.7,
        ),
        aquifer=AquiferConfig(
            transmissivity_m2_s=base.aquifer.transmissivity_m2_s * 0.3,
            storage_coefficient=0.25,
            well_radius_m=base.aquifer.well_radius_m,
        ),
        crop=replace(
            base.crop,
            initial_soil_moisture=(0.132, 0.14, 0.15, 0.16, 0.17),
        ),
    )
    scenarios = {
        "baseline_85d": (
            "Matched baseline: same 85-day horizon, seed, weather, crop, initial soil state, "
            "tank, battery and aquifer settings as the regenerated comparison.",
            base,
        ),
        "constrained_resources": (
            "Smaller battery/tank, lower initial SoC and drier soil; aquifer transmissivity halved.",
            constrained,
        ),
        "stress_test": (
            "Low battery/SoC and tank storage, reduced flow limits, very dry soil and low aquifer transmissivity.",
            stress,
        ),
    }
    return scenarios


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
    _, doy = cultivate_env.start(seed=config.seed)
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
        row = weather_data.loc[doy]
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
        doy = max(1, (doy + 1) % 365)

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
        current_fingerprints = existing_case["input_fingerprints"]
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
            comparison, failures = compare_baseline_metrics(
                existing_case["metrics"],
                baseline_metrics[existing_label],
            )
            results.setdefault("baseline_metric_comparison", {})[existing_label] = comparison
            if failures:
                raise RuntimeError(
                    f"Saved baseline {existing_label} is outside tolerance for: "
                    f"{', '.join(failures)}."
                )
        if fingerprints is None:
            fingerprints = current_fingerprints
        elif (
            current_fingerprints["daily_et0_sha256"]
            != fingerprints["daily_et0_sha256"]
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
        if profile_hash != expected_profile_hash:
            raise RuntimeError(
                f"{name}/{label} PV/load profile hash {profile_hash} does not match "
                f"the 85-day baseline {expected_profile_hash}."
            )
        current_fingerprints = {
            "pv_load_profile_sha256": profile_hash,
            "daily_et0_sha256": et0_hash,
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
            if et0_hash != fingerprints["daily_et0_sha256"]:
                raise RuntimeError(f"{name}/{label} used a different daily ET0 profile.")
            if not np.allclose(initial_state, fingerprints["initial_microgrid_state"]):
                raise RuntimeError(f"{name}/{label} started from a different microgrid state.")
            if not np.allclose(initial_soil, fingerprints["initial_soil_moisture_by_layer"]):
                raise RuntimeError(f"{name}/{label} started from different soil moisture.")

        metrics, series, stage_yield = calculate_metrics(
            simulation,
            config,
            ideal_stage_et,
        )
        commanded_actions_by_day = mg_data["mg_actions"].reshape(
            config.total_days, 144, 2
        )
        executed_actions_by_day = mg_data["mg_executed_actions"].reshape(
            config.total_days, 144, 2
        )
        observations_by_day = mg_data["mg_obs"][1:].reshape(config.total_days, 144, 7)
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
        if name == "baseline_85d":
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
        }
        if name == "baseline_85d":
            results.setdefault("baseline_metric_comparison", {})[label] = (
                baseline_comparison
            )
        results["completed_controller_pairings"] = list(results["controllers"])
        (OUTPUT_DIR / f"{name}.json").write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )
        if baseline_failures:
            raise RuntimeError(
                f"Baseline validation failed for {label}: "
                f"{', '.join(baseline_failures)} exceed the configured numerical tolerance."
            )
        print(f"[{name}] Completed {label}: {metrics}", flush=True)

    results["input_fingerprints"] = fingerprints
    results["scenario_wall_seconds"] = results["ideal_reference_wall_seconds"] + sum(
        case["timing"]["simulation_wall_seconds"]
        for case in results["controllers"].values()
    )
    results["in_progress"] = False
    results["baseline_validation"] = (
        "passed against simu_results/wef_ms/summary.csv"
        if name == "baseline_85d"
        else "not applicable"
    )
    output_path = OUTPUT_DIR / f"{name}.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def write_summary(results: dict[str, dict[str, Any]]) -> None:
    rows = []
    for scenario, scenario_data in results.items():
        for controller, result in scenario_data["controllers"].items():
            rows.append(
                {
                    "scenario": scenario,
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
        ("water_delivered_m3", "Water delivered (m³)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    for axis, (metric, title) in zip(axes.flat, metric_labels):
        x = np.arange(len(CONTROLLER_NAMES))
        width = 0.8 / len(results)
        for scenario_index, (scenario, scenario_data) in enumerate(results.items()):
            values = [
                scenario_data["controllers"][controller]["metrics"][metric]
                for controller in CONTROLLER_NAMES
            ]
            axis.bar(
                x - 0.4 + width / 2 + scenario_index * width,
                values,
                width,
                label=scenario.replace("_", " "),
            )
        axis.set_title(title)
        axis.set_xticks(x, ["RL/RL", "RL/MPC", "MPC/RL", "MPC/MPC"], rotation=15)
        axis.grid(axis="y", alpha=0.3)
    axes[0, 0].legend()
    figure.suptitle("Crop-season controller comparison across scenarios")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "controller_comparison.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(rows))
    labels = [f"{row['scenario']}\n{row['controller_pair']}" for row in rows]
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

    for scenario, scenario_data in results.items():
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
        figure.suptitle(f"Daily states: {scenario.replace('_', ' ')}")
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{scenario}_daily_traces.png", dpi=180)
        plt.close(figure)

    markdown = [
        "# WEF system scenario results",
        "",
        "Each scenario uses the fixed, regenerated 85-day potato experiment settings for seed, year,",
        "start day, PV/load profile, and ET₀. The baseline case is checked against the saved regenerated",
        "metrics before it is accepted. Resource scenarios retain seed 42 to isolate configuration changes.",
        "ET-stage yield is a model estimate relative to an ideal reference, not measured harvested mass.",
        "The simulator does not model grid imports: the energy-deficit proxy is not measured energy purchased.",
        "Aquifer drawdown is modeled, but finite aquifer storage capacity is not.",
        "Water-flow plots show executed controller flows; daily irrigation volume is the model's cumulative tank outflow.",
        "",
        "## Scenario settings",
    ]
    for scenario, scenario_data in results.items():
        config = scenario_data["configuration"]
        markdown.extend(
            [
                f"- **{scenario}** — {scenario_data['description']} "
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
            "| Scenario | Controller pairing | Legacy yield proxy (%) | ET-stage yield (%) | Water tracking error (%) | Energy deficit proxy (kWh) | Water delivered (m³) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        markdown.append(
            f"| {row['scenario']} | {row['controller_pair']} | "
            f"{row['legacy_relative_yield_percent']:.2f} | "
            f"{row['relative_yield_to_ideal_percent']:.2f} | "
            f"{row['water_tracking_error_percent']:.2f} | "
            f"{row['energy_deficit_proxy_kwh']:.2f} | "
            f"{row['water_delivered_m3']:.2f} | "
        )
    baseline = results.get("baseline_85d")
    if baseline is not None:
        markdown.extend(
            [
                "",
                "## Baseline replay differences",
                "",
                "PV/load and initial-state fingerprints match the saved run. The cached MPC replay is not bit-for-bit "
                "identical; the table lists metric deltas larger than 0.01 in their respective units. "
                "Per-metric acceptance limits and all deltas are recorded in `baseline_85d.json`.",
                "",
                "| Controller pairing | Metric | Saved run | Cached replay | Difference | Allowed difference |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for controller, comparisons in baseline["baseline_metric_comparison"].items():
            for metric, comparison in comparisons.items():
                if abs(comparison["difference"]) > 0.01:
                    markdown.append(
                        f"| {controller} | {metric} | "
                        f"{comparison['saved']:.4f} | {comparison['current']:.4f} | "
                        f"{comparison['difference']:+.4f} | "
                        f"±{comparison['allowed_difference']:.4f} |"
                    )
    markdown.extend(
        [
            "",
            "## Computation time",
            "",
            "| Scenario | Controller pairing | Simulation wall time (s) | Simulated days/s | EMS solver build (s) | EMS solver solve (s) | Solver calls | Cache hits/misses | Cache size |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        markdown.append(
            f"| {row['scenario']} | {row['controller_pair']} | "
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
            "Scenario-specific configurations and daily time series are in the matching JSON files.",
            "Plots: `controller_comparison.png`, `computation_time.png`, and one `*_daily_traces.png` per scenario.",
        ]
    )
    (OUTPUT_DIR / "results.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WEF crop-season scenarios.")
    parser.add_argument(
        "--scenario",
        choices=("baseline_85d", "constrained_resources", "stress_test"),
        help="Run only one fixed 85-day scenario.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from matching per-scenario JSON checkpoints in the output folder.",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    scenarios = build_scenarios()
    if args.scenario:
        scenarios = {args.scenario: scenarios[args.scenario]}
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
    completed: dict[str, dict[str, Any]] = {}
    for name, (description, config) in scenarios.items():
        print(f"Preparing scenario: {name}", flush=True)
        existing_results = None
        checkpoint_path = OUTPUT_DIR / f"{name}.json"
        if args.resume and checkpoint_path.exists():
            existing_results = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            expected_config = json.loads(json.dumps(asdict(config)))
            if existing_results["configuration"] != expected_config:
                raise RuntimeError(
                    f"Cannot resume {name}: its saved configuration differs from this suite."
                )
        assets = make_controllers()
        completed[name] = run_scenario(
            name,
            description,
            config,
            assets,
            baseline_metrics,
            reference_metadata["pv_load_profile_sha256"],
            reference_metadata["initial_microgrid_state"],
            reference_metadata["initial_soil_moisture_by_layer"],
            existing_results,
        )
        for earlier_scenario, earlier_results in completed.items():
            earlier_fingerprints = earlier_results["input_fingerprints"]
            current_fingerprints = completed[name]["input_fingerprints"]
            if (
                current_fingerprints["pv_load_profile_sha256"]
                != earlier_fingerprints["pv_load_profile_sha256"]
                or current_fingerprints["daily_et0_sha256"]
                != earlier_fingerprints["daily_et0_sha256"]
            ):
                raise RuntimeError(
                    f"{name} and {earlier_scenario} used different PV/load or ET0 profiles."
                )
        write_summary(completed)
        (OUTPUT_DIR / "suite_metadata.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "reference_run": str(reference_path.relative_to(ROOT)),
                    "reference_metadata": str(metadata_path.relative_to(ROOT)),
                    "completed_scenarios": list(completed),
                    "comparison_basis": (
                        "85 days, seed 42, year 2018, day-of-year 295, potato, "
                        "matched PV/load and ET0 profiles"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
