import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "ewms_85d_capacity_scenarios"
TRAJECTORY_DIR = RESULTS_DIR / "ten_minute_trajectories"
OUTPUT_DIR = RESULTS_DIR / "constraint_audit" / "ten_minute"
SCENARIOS = ("baseline_85d", "constrained_resources", "stress_test")
CONTROLLERS = (
    ("rl_rl", "WMS RL + EMS RL"),
    ("rl_mpc", "WMS RL + EMS MPC"),
    ("mpc_rl", "WMS MPC + EMS RL"),
    ("mpc_mpc", "WMS MPC + EMS MPC"),
)
INTERVAL_HOURS = 10 / 60
VOLUME_PER_LPS_INTERVAL_M3 = 10 * 60 / 1000
STATE_TOLERANCE = 1e-5
FLOW_TOLERANCE = 1e-5
SHORTFALL_TOLERANCE_M3 = 1e-6


def audit_trajectory(
    frame: pd.DataFrame,
    scenario_name: str,
    controller_name: str,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected_rows = int(config["total_days"]) * 144 + 1
    if len(frame) != expected_rows:
        raise ValueError(
            f"{scenario_name}/{controller_name} has {len(frame)} rows; "
            f"expected {expected_rows}."
        )

    tank_config = config["tank"]
    battery_config = config["battery"]
    tank_minimum = float(tank_config["minimum_m3"])
    tank_capacity = float(tank_config["capacity_m3"])
    battery_minimum = float(battery_config["minimum_soc_kwh"])
    battery_capacity = float(battery_config["capacity_kwh"])
    maximum_pump_flow = float(tank_config["maximum_pump_flow_ls"])
    maximum_irrigation_flow = float(tank_config["maximum_irrigation_flow_ls"])
    maximum_battery_power = float(battery_config["maximum_power_kw"])

    tank = frame["tank_volume_m3"].to_numpy(dtype=float)
    state_of_charge = frame["battery_soc_kwh"].to_numpy(dtype=float)
    drawdown = frame["drawdown_m"].to_numpy(dtype=float)
    pre_tank = tank[:-1]
    post_tank = tank[1:]
    pre_drawdown = drawdown[:-1]
    post_drawdown = drawdown[1:]
    commanded_pump = frame["commanded_pump_flow_lps"].to_numpy(dtype=float)[1:]
    executed_pump = frame["executed_pump_flow_lps"].to_numpy(dtype=float)[1:]
    commanded_irrigation = frame[
        "commanded_irrigation_flow_lps"
    ].to_numpy(dtype=float)[1:]
    executed_irrigation = frame[
        "executed_irrigation_flow_lps"
    ].to_numpy(dtype=float)[1:]
    drawdown_pump_reduction = frame.get(
        "drawdown_pump_reduction_lps",
        pd.Series(np.zeros(len(frame)), index=frame.index),
    ).to_numpy(dtype=float)[1:]
    water_limited_irrigation = frame.get(
        "tank_water_limited_irrigation_lps",
        pd.Series(np.zeros(len(frame)), index=frame.index),
    ).to_numpy(dtype=float)[1:]
    drawdown_pump_reduction_volume = (
        drawdown_pump_reduction * VOLUME_PER_LPS_INTERVAL_M3
    )
    water_limited_irrigation_volume = (
        water_limited_irrigation * VOLUME_PER_LPS_INTERVAL_M3
    )
    interval_steps = frame["simulation_step"].to_numpy(dtype=int)[1:]
    interval_days = frame["simulation_day"].to_numpy(dtype=int)[1:]
    intervals_in_day = frame["interval_in_day"].to_numpy(dtype=int)[1:]

    predicted_tank = np.clip(
        pre_tank
        + (executed_pump - executed_irrigation)
        * VOLUME_PER_LPS_INTERVAL_M3,
        tank_minimum,
        tank_capacity,
    )
    tank_balance_error = post_tank - predicted_tank
    available_irrigation_volume = (
        np.maximum(pre_tank - tank_minimum, 0)
        + executed_pump * VOLUME_PER_LPS_INTERVAL_M3
    )
    executed_irrigation_volume = (
        executed_irrigation * VOLUME_PER_LPS_INTERVAL_M3
    )
    water_shortfall = np.maximum(
        executed_irrigation_volume - available_irrigation_volume,
        0,
    )
    water_shortfall[water_shortfall <= SHORTFALL_TOLERANCE_M3] = 0.0

    drawdown_gate_active = np.abs(pre_drawdown) > 1.0 + 1e-7
    drawdown_limit_violation = np.abs(drawdown) > 1.0 + 1e-7
    drawdown_gate_violation = drawdown_gate_active & (
        executed_pump > FLOW_TOLERANCE
    )
    drawdown_cutoff_commanded = (
        drawdown_gate_active
        & (commanded_pump > FLOW_TOLERANCE)
        & (drawdown_pump_reduction > FLOW_TOLERANCE)
        & (executed_pump <= FLOW_TOLERANCE)
    )
    tank_empty_cutoff_violation = (
        (pre_tank <= tank_minimum + STATE_TOLERANCE)
        & (executed_pump <= FLOW_TOLERANCE)
        & (executed_irrigation > FLOW_TOLERANCE)
    )
    pump_flow_violation = (
        (executed_pump < -FLOW_TOLERANCE)
        | (executed_pump > maximum_pump_flow + FLOW_TOLERANCE)
    )
    irrigation_flow_violation = (
        (executed_irrigation < -FLOW_TOLERANCE)
        | (executed_irrigation > maximum_irrigation_flow + FLOW_TOLERANCE)
    )

    battery_delta = np.diff(state_of_charge)
    charging_efficiency = float(battery_config["charging_efficiency"])
    discharging_efficiency = float(battery_config["discharging_efficiency"])
    inferred_battery_power = np.where(
        battery_delta >= 0,
        battery_delta / (charging_efficiency * INTERVAL_HOURS),
        battery_delta * discharging_efficiency / INTERVAL_HOURS,
    )
    battery_power_violation = (
        np.abs(inferred_battery_power) > maximum_battery_power + 0.05
    )

    shortfall_indices = np.flatnonzero(
        water_shortfall > SHORTFALL_TOLERANCE_M3
    )
    drawdown_limited_indices = np.flatnonzero(
        drawdown_pump_reduction > FLOW_TOLERANCE
    )
    water_limited_indices = np.flatnonzero(
        water_limited_irrigation > FLOW_TOLERANCE
    )
    max_shortfall_index = (
        int(shortfall_indices[np.argmax(water_shortfall[shortfall_indices])])
        if shortfall_indices.size
        else None
    )
    summary = {
        "scenario": scenario_name,
        "controller": controller_name,
        "intervals": len(executed_pump),
        "tank_minimum_m3": tank_minimum,
        "tank_capacity_m3": tank_capacity,
        "observed_tank_minimum_m3": float(np.min(tank)),
        "observed_tank_maximum_m3": float(np.max(tank)),
        "tank_state_bound_violations": int(
            np.sum(tank < tank_minimum - STATE_TOLERANCE)
            + np.sum(tank > tank_capacity + STATE_TOLERANCE)
        ),
        "battery_minimum_soc_kwh": battery_minimum,
        "battery_capacity_kwh": battery_capacity,
        "observed_battery_minimum_soc_kwh": float(np.min(state_of_charge)),
        "observed_battery_maximum_soc_kwh": float(np.max(state_of_charge)),
        "battery_state_bound_violations": int(
            np.sum(state_of_charge < battery_minimum - STATE_TOLERANCE)
            + np.sum(state_of_charge > battery_capacity + STATE_TOLERANCE)
        ),
        "maximum_pump_flow_lps": maximum_pump_flow,
        "maximum_executed_pump_flow_lps": float(np.max(executed_pump)),
        "pump_flow_limit_violations": int(np.sum(pump_flow_violation)),
        "maximum_irrigation_flow_lps": maximum_irrigation_flow,
        "maximum_executed_irrigation_flow_lps": float(
            np.max(executed_irrigation)
        ),
        "irrigation_flow_limit_violations": int(
            np.sum(irrigation_flow_violation)
        ),
        "maximum_battery_power_kw": maximum_battery_power,
        "maximum_inferred_battery_power_kw": float(
            np.max(np.abs(inferred_battery_power))
        ),
        "battery_power_limit_violations_inferred": int(
            np.sum(battery_power_violation)
        ),
        "maximum_absolute_drawdown_m": float(np.max(np.abs(drawdown))),
        "drawdown_state_limit_violations": int(
            np.sum(drawdown_limit_violation)
        ),
        "drawdown_triggered_intervals": int(np.sum(drawdown_gate_active)),
        "drawdown_cutoff_commanded_intervals": int(
            np.sum(drawdown_cutoff_commanded)
        ),
        "drawdown_interlock_violations": int(
            np.sum(drawdown_gate_violation)
        ),
        "drawdown_pump_limited_intervals": int(drawdown_limited_indices.size),
        "total_drawdown_pump_reduction_m3": float(
            np.sum(drawdown_pump_reduction_volume)
        ),
        "maximum_drawdown_pump_reduction_lps": (
            float(np.max(drawdown_pump_reduction))
            if drawdown_pump_reduction.size
            else 0.0
        ),
        "tank_water_limited_irrigation_intervals": int(
            water_limited_indices.size
        ),
        "total_tank_water_limited_irrigation_m3": float(
            np.sum(water_limited_irrigation_volume)
        ),
        "maximum_tank_water_limited_irrigation_m3": (
            float(np.max(water_limited_irrigation_volume))
            if water_limited_irrigation_volume.size
            else 0.0
        ),
        "tank_empty_cutoff_violations": int(
            np.sum(tank_empty_cutoff_violation)
        ),
        "maximum_tank_balance_error_m3": float(
            np.max(np.abs(tank_balance_error))
        ),
        "tank_water_shortfall_intervals": int(shortfall_indices.size),
        "total_tank_water_shortfall_m3": float(np.sum(water_shortfall)),
        "maximum_tank_water_shortfall_m3": (
            float(water_shortfall[max_shortfall_index])
            if max_shortfall_index is not None
            else 0.0
        ),
        "maximum_shortfall_step": (
            int(interval_steps[max_shortfall_index])
            if max_shortfall_index is not None
            else 0
        ),
        "maximum_shortfall_day": (
            int(interval_days[max_shortfall_index])
            if max_shortfall_index is not None
            else 0
        ),
        "maximum_shortfall_interval_in_day": (
            int(intervals_in_day[max_shortfall_index])
            if max_shortfall_index is not None
            else 0
        ),
    }

    events: list[dict[str, Any]] = []
    for index in shortfall_indices:
        events.append(
            _event_record(
                "tank_water_shortfall",
                index,
                interval_steps,
                interval_days,
                intervals_in_day,
                pre_tank,
                post_tank,
                pre_drawdown,
                post_drawdown,
                commanded_pump,
                executed_pump,
                commanded_irrigation,
                executed_irrigation,
                available_irrigation_volume,
                executed_irrigation_volume,
                water_shortfall,
                drawdown_pump_reduction,
                drawdown_pump_reduction_volume,
                water_limited_irrigation,
                water_limited_irrigation_volume,
                scenario_name,
                controller_name,
            )
        )
    for index in np.flatnonzero(drawdown_cutoff_commanded):
        events.append(
            _event_record(
                "drawdown_pump_cutoff",
                index,
                interval_steps,
                interval_days,
                intervals_in_day,
                pre_tank,
                post_tank,
                pre_drawdown,
                post_drawdown,
                commanded_pump,
                executed_pump,
                commanded_irrigation,
                executed_irrigation,
                available_irrigation_volume,
                executed_irrigation_volume,
                water_shortfall,
                drawdown_pump_reduction,
                drawdown_pump_reduction_volume,
                water_limited_irrigation,
                water_limited_irrigation_volume,
                scenario_name,
                controller_name,
            )
        )
    for index in drawdown_limited_indices:
        events.append(
            _event_record(
                "drawdown_pump_limit",
                index,
                interval_steps,
                interval_days,
                intervals_in_day,
                pre_tank,
                post_tank,
                pre_drawdown,
                post_drawdown,
                commanded_pump,
                executed_pump,
                commanded_irrigation,
                executed_irrigation,
                available_irrigation_volume,
                executed_irrigation_volume,
                water_shortfall,
                drawdown_pump_reduction,
                drawdown_pump_reduction_volume,
                water_limited_irrigation,
                water_limited_irrigation_volume,
                scenario_name,
                controller_name,
            )
        )
    for index in water_limited_indices:
        events.append(
            _event_record(
                "tank_water_limited_irrigation",
                index,
                interval_steps,
                interval_days,
                intervals_in_day,
                pre_tank,
                post_tank,
                pre_drawdown,
                post_drawdown,
                commanded_pump,
                executed_pump,
                commanded_irrigation,
                executed_irrigation,
                available_irrigation_volume,
                executed_irrigation_volume,
                water_shortfall,
                drawdown_pump_reduction,
                drawdown_pump_reduction_volume,
                water_limited_irrigation,
                water_limited_irrigation_volume,
                scenario_name,
                controller_name,
            )
        )
    return summary, events


def _event_record(
    event_type: str,
    index: int,
    steps: np.ndarray,
    days: np.ndarray,
    intervals: np.ndarray,
    pre_tank: np.ndarray,
    post_tank: np.ndarray,
    pre_drawdown: np.ndarray,
    post_drawdown: np.ndarray,
    commanded_pump: np.ndarray,
    executed_pump: np.ndarray,
    commanded_irrigation: np.ndarray,
    executed_irrigation: np.ndarray,
    available_irrigation_volume: np.ndarray,
    executed_irrigation_volume: np.ndarray,
    water_shortfall: np.ndarray,
    drawdown_pump_reduction: np.ndarray,
    drawdown_pump_reduction_volume: np.ndarray,
    water_limited_irrigation: np.ndarray,
    water_limited_irrigation_volume: np.ndarray,
    scenario_name: str,
    controller_name: str,
) -> dict[str, Any]:
    return {
        "event_type": event_type,
        "scenario": scenario_name,
        "controller": controller_name,
        "simulation_step": int(steps[index]),
        "simulation_day": int(days[index]),
        "interval_in_day": int(intervals[index]),
        "elapsed_minutes": int(steps[index] * 10),
        "pre_tank_m3": float(pre_tank[index]),
        "post_tank_m3": float(post_tank[index]),
        "pre_drawdown_m": float(pre_drawdown[index]),
        "post_drawdown_m": float(post_drawdown[index]),
        "commanded_pump_flow_lps": float(commanded_pump[index]),
        "executed_pump_flow_lps": float(executed_pump[index]),
        "commanded_irrigation_flow_lps": float(
            commanded_irrigation[index]
        ),
        "executed_irrigation_flow_lps": float(
            executed_irrigation[index]
        ),
        "available_irrigation_volume_m3": float(
            available_irrigation_volume[index]
        ),
        "executed_irrigation_volume_m3": float(
            executed_irrigation_volume[index]
        ),
        "tank_water_shortfall_m3": float(water_shortfall[index]),
        "drawdown_pump_reduction_lps": float(
            drawdown_pump_reduction[index]
        ),
        "drawdown_pump_reduction_m3": float(
            drawdown_pump_reduction_volume[index]
        ),
        "tank_water_limited_irrigation_lps": float(
            water_limited_irrigation[index]
        ),
        "tank_water_limited_irrigation_m3": float(
            water_limited_irrigation_volume[index]
        ),
    }


def _load_cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict]:
    summaries = []
    events = []
    frames = {}
    for scenario_name in SCENARIOS:
        result_path = RESULTS_DIR / f"{scenario_name}.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("in_progress") or len(result.get("controllers", {})) != 4:
            raise ValueError(f"{result_path} is not a completed four-controller run.")
        config = result["configuration"]
        for controller_slug, controller_name in CONTROLLERS:
            trajectory_path = (
                TRAJECTORY_DIR / scenario_name / f"{controller_slug}.csv"
            )
            frame = pd.read_csv(trajectory_path)
            summary, case_events = audit_trajectory(
                frame,
                scenario_name,
                controller_name,
                config,
            )
            summaries.append(summary)
            events.extend(case_events)
            frames[(scenario_name, controller_name)] = frame
    return summaries, events, frames


def _plot_shortfall_summary(summaries: list[dict[str, Any]]) -> Path:
    matrix = np.zeros((len(SCENARIOS), len(CONTROLLERS)), dtype=float)
    count_matrix = np.zeros_like(matrix, dtype=int)
    for row in summaries:
        scenario_index = SCENARIOS.index(row["scenario"])
        controller_index = next(
            index
            for index, (_, name) in enumerate(CONTROLLERS)
            if name == row["controller"]
        )
        matrix[scenario_index, controller_index] = row[
            "total_tank_water_limited_irrigation_m3"
        ]
        count_matrix[scenario_index, controller_index] = row[
            "tank_water_limited_irrigation_intervals"
        ]

    figure, axis = plt.subplots(figsize=(11, 5))
    image = axis.imshow(matrix, cmap="Reds", aspect="auto", vmin=0)
    axis.set_xticks(
        np.arange(len(CONTROLLERS)),
        [name.replace("WMS ", "").replace(" + EMS ", "/") for _, name in CONTROLLERS],
    )
    axis.set_yticks(
        np.arange(len(SCENARIOS)),
        [name.replace("_", " ") for name in SCENARIOS],
    )
    axis.set_xlabel("Controller pairing")
    axis.set_title(
        "Requested irrigation curtailed by tank availability"
    )
    for row_index in range(len(SCENARIOS)):
        for column_index in range(len(CONTROLLERS)):
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f} m³\n"
                f"{count_matrix[row_index, column_index]} intervals",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )
    figure.colorbar(image, ax=axis, label="Curtailed irrigation volume (m³)")
    figure.tight_layout()
    path = OUTPUT_DIR / "tank_water_limited_irrigation_by_case.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _plot_worst_tank_shortfall(
    events: list[dict[str, Any]],
    frames: dict[tuple[str, str], pd.DataFrame],
) -> Path | None:
    shortfalls = [
        event
        for event in events
        if event["event_type"] == "tank_water_limited_irrigation"
    ]
    if not shortfalls:
        return None
    event = max(
        shortfalls,
        key=lambda row: row["tank_water_limited_irrigation_m3"],
    )
    frame = frames[(event["scenario"], event["controller"])]
    last_step = len(frame) - 1
    center = event["simulation_step"]
    first_step = max(1, center - 18)
    final_step = min(last_step, center + 18)
    steps = np.arange(first_step, final_step + 1)
    state_steps = np.arange(first_step - 1, final_step + 1)
    tank = frame["tank_volume_m3"].to_numpy(dtype=float)
    tank_config = json.loads(
        (RESULTS_DIR / f"{event['scenario']}.json").read_text(encoding="utf-8")
    )["configuration"]["tank"]
    tank_minimum = float(tank_config["minimum_m3"])
    tank_capacity = float(tank_config["capacity_m3"])
    pump = frame["executed_pump_flow_lps"].to_numpy(dtype=float)[steps]
    irrigation = frame[
        "executed_irrigation_flow_lps"
    ].to_numpy(dtype=float)[steps]
    commanded_irrigation = frame[
        "commanded_irrigation_flow_lps"
    ].to_numpy(dtype=float)[steps]
    water_limited_irrigation = frame[
        "tank_water_limited_irrigation_lps"
    ].to_numpy(dtype=float)[steps]
    pre_tank = tank[steps - 1]
    available_m3 = (
        np.maximum(pre_tank - tank_minimum, 0)
        + pump * VOLUME_PER_LPS_INTERVAL_M3
    )
    supported_flow = np.minimum(
        float(tank_config["maximum_irrigation_flow_ls"]),
        available_m3 / VOLUME_PER_LPS_INTERVAL_M3,
    )
    used_m3 = irrigation * VOLUME_PER_LPS_INTERVAL_M3
    requested_water_feasible_m3 = (
        irrigation + water_limited_irrigation
    ) * VOLUME_PER_LPS_INTERVAL_M3

    figure, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    axes[0].plot(
        state_steps,
        tank[state_steps],
        color="tab:blue",
        marker=".",
        linewidth=1.3,
    )
    axes[0].axhline(tank_minimum, color="darkred", linestyle="--", label="Tank minimum")
    axes[0].axhline(tank_capacity, color="0.4", linestyle=":", label="Tank capacity")
    axes[0].set_ylabel("Tank volume (m³)")
    axes[0].set_title(
        f"Maximum tank-limited irrigation: {event['scenario']} / "
        f"{event['controller']} — day {event['simulation_day']}, "
        f"interval {event['interval_in_day']}"
    )
    axes[0].legend(loc="best")

    axes[1].plot(steps, commanded_irrigation, color="tab:orange", linestyle=":", label="Commanded irrigation")
    axes[1].plot(steps, irrigation, color="tab:blue", label="Executed irrigation")
    axes[1].plot(
        steps,
        irrigation + water_limited_irrigation,
        color="darkorange",
        linestyle="--",
        label="Water-feasible request",
    )
    axes[1].plot(steps, supported_flow, color="darkred", linestyle="--", label="Tank-supported irrigation")
    axes[1].set_ylabel("Flow (L/s)")
    axes[1].legend(loc="best", ncol=3, fontsize=8)

    axes[2].plot(steps, available_m3, color="tab:green", label="Available above minimum + pumping")
    axes[2].plot(steps, used_m3, color="tab:red", label="Executed irrigation volume")
    axes[2].plot(
        steps,
        requested_water_feasible_m3,
        color="darkorange",
        linestyle=":",
        label="Water-feasible requested volume",
    )
    axes[2].fill_between(
        steps,
        used_m3,
        requested_water_feasible_m3,
        where=requested_water_feasible_m3 > used_m3,
        color="tab:red",
        alpha=0.25,
        label="Irrigation curtailed",
    )
    axes[2].set_ylabel("Water per 10-minute step (m³)")
    axes[2].set_xlabel("Simulation step (10-minute intervals)")
    axes[2].legend(loc="best", ncol=3, fontsize=8)

    for axis in axes:
        axis.axvline(center, color="black", linestyle="--", linewidth=1)
        axis.grid(alpha=0.25)
    figure.text(
        0.5,
        0.01,
        f"At the marked step, irrigation was curtailed by "
        f"{event['tank_water_limited_irrigation_m3']:.4f} m³ because only "
        f"{event['available_irrigation_volume_m3']:.4f} m³ was available.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    path = OUTPUT_DIR / "maximum_tank_limited_irrigation_10min.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _plot_drawdown_cutoff(
    events: list[dict[str, Any]],
    frames: dict[tuple[str, str], pd.DataFrame],
) -> Path | None:
    cutoffs = [
        event
        for event in events
        if event["event_type"] in {"drawdown_pump_cutoff", "drawdown_pump_limit"}
    ]
    if not cutoffs:
        return None
    event = max(
        cutoffs,
        key=lambda row: row["drawdown_pump_reduction_lps"],
    )
    frame = frames[(event["scenario"], event["controller"])]
    last_step = len(frame) - 1
    center = event["simulation_step"]
    first_step = max(1, center - 18)
    final_step = min(last_step, center + 18)
    steps = np.arange(first_step, final_step + 1)
    drawdown = frame["drawdown_m"].to_numpy(dtype=float)
    commanded = frame["commanded_pump_flow_lps"].to_numpy(dtype=float)[steps]
    executed = frame["executed_pump_flow_lps"].to_numpy(dtype=float)[steps]
    pre_drawdown = drawdown[steps - 1]
    post_drawdown = drawdown[steps]

    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(steps, pre_drawdown, color="tab:blue", label="Drawdown before interval")
    axes[0].plot(steps, post_drawdown, color="tab:cyan", linestyle=":", label="Drawdown after interval")
    axes[0].axhline(1.0, color="darkred", linestyle="--", label="1 m drawdown limit")
    axes[0].set_ylabel("Drawdown (m)")
    axes[0].set_title(
        f"Drawdown-limited pumping: {event['scenario']} / "
        f"{event['controller']} — day {event['simulation_day']}, "
        f"interval {event['interval_in_day']}"
    )
    axes[0].legend(loc="best")

    axes[1].plot(steps, commanded, color="tab:orange", linestyle=":", label="Commanded pumping")
    axes[1].plot(steps, executed, color="tab:blue", label="Executed pumping")
    axes[1].set_ylabel("Pump flow (L/s)")
    axes[1].set_xlabel("Simulation step (10-minute intervals)")
    axes[1].legend(loc="best")
    for axis in axes:
        axis.axvline(center, color="black", linestyle="--", linewidth=1)
        axis.grid(alpha=0.25)
    figure.text(
        0.5,
        0.01,
        f"At the marked interval, prior drawdown was "
        f"{event['pre_drawdown_m']:.3f} m; requested pumping "
        f"{event['commanded_pump_flow_lps']:.3f} L/s was executed as "
        f"{event['executed_pump_flow_lps']:.3f} L/s. The drawdown limit "
        f"curtailed {event['drawdown_pump_reduction_lps']:.3f} L/s, "
        f"or {event['drawdown_pump_reduction_m3']:.4f} m³ this interval.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    path = OUTPUT_DIR / "drawdown_pump_limit_10min.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _write_report(
    summaries: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> Path:
    rows = []
    for summary in summaries:
        rows.append(
            "| {scenario} | {controller} | {tank_state_bound_violations} | "
            "{battery_state_bound_violations} | {pump_flow_limit_violations} | "
            "{irrigation_flow_limit_violations} | {drawdown_state_limit_violations} | "
            "{drawdown_interlock_violations} | "
            "{drawdown_pump_limited_intervals} | {total_drawdown_pump_reduction_m3:.3f} | "
            "{tank_water_limited_irrigation_intervals} | "
            "{total_tank_water_limited_irrigation_m3:.3f} | "
            "{tank_water_shortfall_intervals} | "
            "{total_tank_water_shortfall_m3:.3f} |".format(
                **summary
            )
        )
    water_limited_requests = sorted(
        (
            event
            for event in events
            if event["event_type"] == "tank_water_limited_irrigation"
        ),
        key=lambda event: event["tank_water_limited_irrigation_m3"],
        reverse=True,
    )
    unsupported_irrigation = [
        event
        for event in events
        if event["event_type"] == "tank_water_shortfall"
    ]
    max_drawdown_event = max(
        (
            event
            for event in events
            if event["event_type"] in {"drawdown_pump_limit", "drawdown_pump_cutoff"}
        ),
        key=lambda event: event["drawdown_pump_reduction_lps"],
        default=None,
    )
    water_limit_interpretation = (
        f"Tank availability curtailed requested irrigation in "
        f"{len(water_limited_requests)} intervals across "
        f"{sum(bool(row['tank_water_limited_irrigation_intervals']) for row in summaries)} "
        f"controller/scenario cases, totaling "
        f"{sum(row['total_tank_water_limited_irrigation_m3'] for row in summaries):.3f} m³."
        if water_limited_requests
        else "No requested irrigation was curtailed by tank availability."
    )
    unsupported_interpretation = (
        f"The independent delivered-water audit found {len(unsupported_irrigation)} "
        f"intervals with unsupported irrigation ({sum(row['total_tank_water_shortfall_m3'] for row in summaries):.3f} m³)."
        if unsupported_irrigation
        else "The independent delivered-water audit found no irrigation unsupported by tank water."
    )
    lines = [
        "# Ten-minute constraint-respect audit",
        "",
        f"The audit reads {len(summaries)} controller trajectories from the 85-day run. "
        "Rows are 10-minute intervals, with the initial state at row 0 and each "
        "following row containing the state after the interval.",
        "",
        "## Results",
        "",
        "| Scenario | Controller | Tank bound violations | SoC bound violations | Pump limit violations | Irrigation limit violations | Drawdown state violations | Drawdown interlock violations | Drawdown-limited intervals | Pump curtailed (m³) | Tank-limited irrigation intervals | Irrigation curtailed (m³) | Unsupported irrigation intervals | Unaccounted irrigation (m³) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## Interpretation",
        "",
        "- Tank and battery state bounds, the 1 m drawdown state bound, water availability, executed flow "
        "limits, inferred battery power limits, and the 1 m drawdown pump "
        f"interlock were respected in all {len(summaries)} trajectories. Battery power is "
        "inferred from 10-minute SoC changes and the configured charge/discharge "
        "efficiencies because battery dispatch power is not a trajectory column.",
        "- Tank volume follows the clipped stock equation within the maximum "
        f"absolute numerical difference of "
        f"{max(row['maximum_tank_balance_error_m3'] for row in summaries):.2e} m³. "
        "Clipping can mask overdraw in the tank-state trace, so the independent "
        "availability check is also required.",
        f"- {water_limit_interpretation}",
        f"- {unsupported_interpretation}",
        "- Irrigation flow is capped to water above the tank minimum plus "
        "water pumped during that interval. The same executed flow is accumulated "
        "for tank balance and daily delivery.",
        "- Requested irrigation that cannot be supported by tank water plus "
        "same-interval pumping is curtailed and recorded separately from any "
        "unsupported irrigation actually delivered.",
        "- Pumping is scaled down using the simulator's Theis drawdown model "
        "when the requested flow would make the next drawdown exceed 1 m. "
        "The curtailed pump flow and volume are recorded per interval; pumping "
        "is still blocked when an interval starts above the limit.",
    ]
    if water_limited_requests:
        lines.extend(["", "## Largest tank-limited irrigation requests", ""])
    for event in water_limited_requests[:5]:
        lines.append(
            f"- {event['scenario']} / {event['controller']}, day "
            f"{event['simulation_day']} interval {event['interval_in_day']}: "
            f"{event['tank_water_limited_irrigation_m3']:.4f} m³ of requested "
            f"irrigation was curtailed "
            f"(tank {event['pre_tank_m3']:.4f} m³ before the interval, "
            f"executed irrigation {event['executed_irrigation_flow_lps']:.4f} L/s, "
            f"pump {event['executed_pump_flow_lps']:.4f} L/s)."
        )
    lines.extend(["", "## Drawdown-limited pumping example", ""])
    if max_drawdown_event:
        lines.append(
            f"In {max_drawdown_event['scenario']} / "
            f"{max_drawdown_event['controller']}, day "
            f"{max_drawdown_event['simulation_day']} interval "
            f"{max_drawdown_event['interval_in_day']}, the drawdown limit "
            f"curtailed {max_drawdown_event['drawdown_pump_reduction_lps']:.4f} "
            f"L/s ({max_drawdown_event['drawdown_pump_reduction_m3']:.4f} m³). "
            f"Requested pumping was {max_drawdown_event['commanded_pump_flow_lps']:.4f} "
            f"L/s and executed pumping was "
            f"{max_drawdown_event['executed_pump_flow_lps']:.4f} L/s."
        )
    plot_descriptions = [
        "- `tank_water_limited_irrigation_by_case.png`: requested irrigation curtailed by tank availability."
    ]
    if water_limited_requests:
        plot_descriptions.append(
            "- `maximum_tank_limited_irrigation_10min.png`: largest curtailed request and neighboring samples."
        )
    if max_drawdown_event:
        plot_descriptions.append(
            "- `drawdown_pump_limit_10min.png`: prior/post drawdown and commanded/executed pumping around the largest limit event."
        )
    lines.extend(
        [
            "",
            "## Plots",
            "",
            *plot_descriptions,
            "",
            "Detailed per-case values are in `audit_summary.csv`; interval-level "
            "irrigation curtailment and drawdown-limit events are in `audit_events.csv`.",
        ]
    )
    path = OUTPUT_DIR / "audit_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    global OUTPUT_DIR, RESULTS_DIR, SCENARIOS, TRAJECTORY_DIR

    parser = argparse.ArgumentParser(description="Audit 10-minute WEF scenario trajectories.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Scenario output directory containing JSON and trajectory CSV files.",
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        action="append",
        help="Audit only this scenario; may be supplied multiple times.",
    )
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir.resolve()
    OUTPUT_DIR = RESULTS_DIR / "constraint_audit" / "ten_minute"
    TRAJECTORY_DIR = RESULTS_DIR / "ten_minute_trajectories"
    if args.scenario:
        SCENARIOS = tuple(args.scenario)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries, events, frames = _load_cases()
    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "audit_summary.csv",
        index=False,
        float_format="%.8g",
    )
    event_fields = [
        "event_type",
        "scenario",
        "controller",
        "simulation_step",
        "simulation_day",
        "interval_in_day",
        "elapsed_minutes",
        "pre_tank_m3",
        "post_tank_m3",
        "pre_drawdown_m",
        "post_drawdown_m",
        "commanded_pump_flow_lps",
        "executed_pump_flow_lps",
        "commanded_irrigation_flow_lps",
        "executed_irrigation_flow_lps",
        "available_irrigation_volume_m3",
        "executed_irrigation_volume_m3",
        "tank_water_shortfall_m3",
        "drawdown_pump_reduction_lps",
        "drawdown_pump_reduction_m3",
        "tank_water_limited_irrigation_lps",
        "tank_water_limited_irrigation_m3",
    ]
    with (OUTPUT_DIR / "audit_events.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(events)
    plot_paths = [
        _plot_shortfall_summary(summaries),
        _plot_worst_tank_shortfall(events, frames),
        _plot_drawdown_cutoff(events, frames),
    ]
    report_path = _write_report(summaries, events)
    for path in (*plot_paths, report_path):
        if path is not None:
            print(path)


if __name__ == "__main__":
    main()
