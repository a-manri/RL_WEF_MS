import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "ewms_85d_capacity_scenarios"
OUTPUT_DIR = RESULTS_DIR / "constraint_audit"
SCENARIOS = ("baseline_85d", "constrained_resources", "stress_test")
CONTROLLER_SHORT_NAMES = {
    "WMS RL + EMS RL": "RL/RL",
    "WMS RL + EMS MPC": "RL/MPC",
    "WMS MPC + EMS RL": "MPC/RL",
    "WMS MPC + EMS MPC": "MPC/MPC",
}


def load_scenario(name: str) -> dict:
    path = RESULTS_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved scenario data: {path}")
    with path.open(encoding="utf-8") as file:
        result = json.load(file)
    if result.get("in_progress") or len(result.get("controllers", {})) != 4:
        raise ValueError(f"{path} does not contain four completed controller runs.")
    return result


def daily_mean_flow_lps(daily_volume_m3: list[float]) -> np.ndarray:
    return np.asarray(daily_volume_m3, dtype=float) / 86.4


def plot_scenario(name: str, scenario: dict) -> Path:
    config = scenario["configuration"]
    battery = config["battery"]
    tank = config["tank"]
    controllers = scenario["controllers"]
    days = np.arange(1, config["total_days"] + 1)
    colors = plt.get_cmap("tab10").colors
    color_by_controller = {
        controller: colors[index]
        for index, controller in enumerate(CONTROLLER_SHORT_NAMES)
    }

    figure = plt.figure(figsize=(16, 13))
    grid = figure.add_gridspec(3, 4)
    tank_axis = figure.add_subplot(grid[0, :2])
    soc_axis = figure.add_subplot(grid[0, 2:])
    drawdown_axis = figure.add_subplot(grid[1, :2])
    pump_axis = figure.add_subplot(grid[1, 2:])
    irrigation_axis = figure.add_subplot(grid[2, 1:3])
    axes = (tank_axis, soc_axis, drawdown_axis, pump_axis, irrigation_axis)

    tank_axis.axhspan(
        tank["minimum_m3"],
        tank["capacity_m3"],
        color="green",
        alpha=0.07,
        label="Allowed tank range",
    )
    tank_axis.axhline(
        tank["minimum_m3"],
        color="black",
        linestyle="--",
        linewidth=1,
        label="Minimum",
    )
    tank_axis.axhline(
        tank["capacity_m3"],
        color="black",
        linestyle=":",
        linewidth=1,
        label="Capacity",
    )
    soc_axis.axhspan(
        battery["minimum_soc_kwh"],
        battery["capacity_kwh"],
        color="green",
        alpha=0.07,
        label="Allowed SoC range",
    )
    soc_axis.axhline(
        battery["minimum_soc_kwh"],
        color="black",
        linestyle="--",
        linewidth=1,
        label="Minimum",
    )
    soc_axis.axhline(
        battery["capacity_kwh"],
        color="black",
        linestyle=":",
        linewidth=1,
        label="Capacity",
    )
    drawdown_axis.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label="1 m pump cutoff trigger",
    )
    pump_axis.axhline(
        tank["maximum_pump_flow_ls"],
        color="red",
        linestyle="--",
        linewidth=1.2,
        label="Maximum pump flow",
    )
    irrigation_axis.axhline(
        tank["maximum_irrigation_flow_ls"],
        color="red",
        linestyle="--",
        linewidth=1.2,
        label="Maximum irrigation flow",
    )

    for controller, case in controllers.items():
        series = case["daily_series"]
        color = color_by_controller[controller]
        short_name = CONTROLLER_SHORT_NAMES[controller]

        tank_axis.plot(
            days,
            series["daily_tank_volume_m3"],
            color=color,
            label=f"{short_name} (season min {case['metrics']['minimum_tank_volume_m3']:.2f} m³)",
        )
        soc_axis.plot(
            days,
            series["daily_battery_soc_kwh"],
            color=color,
            label=f"{short_name} (season min {case['metrics']['minimum_battery_soc_kwh']:.1f} kWh)",
        )
        drawdown_axis.plot(
            days,
            series["daily_drawdown_m"],
            color=color,
            label=short_name,
        )

        for axis, executed_key, commanded_key in (
            (
                pump_axis,
                "daily_aquifer_pumping_m3",
                "daily_pumping_command_m3",
            ),
            (
                irrigation_axis,
                "daily_irrigation_flow_m3",
                "daily_irrigation_command_m3",
            ),
        ):
            axis.plot(
                days,
                daily_mean_flow_lps(series[executed_key]),
                color=color,
                linestyle="-",
                label=f"{short_name} executed",
            )
            axis.plot(
                days,
                daily_mean_flow_lps(series[commanded_key]),
                color=color,
                linestyle=":",
                alpha=0.75,
                label=f"{short_name} commanded",
            )

    tank_handles = []
    soc_handles = []
    for controller, case in controllers.items():
        color = color_by_controller[controller]
        short_name = CONTROLLER_SHORT_NAMES[controller]
        tank_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                label=(
                    f"{short_name} (season min "
                    f"{case['metrics']['minimum_tank_volume_m3']:.2f} m³)"
                ),
            )
        )
        soc_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                label=(
                    f"{short_name} (season min "
                    f"{case['metrics']['minimum_battery_soc_kwh']:.1f} kWh)"
                ),
            )
        )

    tank_axis.set_ylabel("Tank volume (m³)")
    tank_axis.set_title("Tank volume (daily samples)")
    soc_axis.set_ylabel("Battery state of charge (kWh)")
    soc_axis.set_title("Battery SoC (daily samples)")
    drawdown_axis.set_ylabel("Aquifer drawdown (m)")
    drawdown_axis.set_title("Drawdown (daily samples)")
    pump_axis.set_ylabel("Daily mean flow (L/s)")
    pump_axis.set_title("Aquifer pumping (daily average)")
    irrigation_axis.set_ylabel("Daily mean flow (L/s)")
    irrigation_axis.set_title("Irrigation (daily average)")

    tank_axis.legend(handles=tank_handles, fontsize=8, loc="best")
    soc_axis.legend(handles=soc_handles, fontsize=8, loc="best")
    drawdown_axis.legend(fontsize=8, loc="best")
    for axis in (pump_axis, irrigation_axis):
        axis.legend(fontsize=7, ncol=2, loc="upper right")

    for axis in axes:
        axis.set_xlabel("Crop-season day")
        axis.grid(alpha=0.25)

    figure.suptitle(
        f"Operational constraint traces: {name.replace('_', ' ')}",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.015,
        "Tank, SoC, and drawdown are daily end-of-day samples; no season maximum is shown. "
        "Flow curves are daily-average commanded/executed rates, not 10-minute peaks. "
        "The 1 m drawdown line is a pump cutoff trigger, not a hard drawdown cap.",
        ha="center",
        va="bottom",
        fontsize=9,
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0.055, 1, 0.95))

    output_path = OUTPUT_DIR / f"{name}_constraint_audit.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def flow_data(
    scenario: dict,
    flow_type: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    if flow_type == "pumping":
        commanded_key = "daily_pumping_command_m3"
        executed_key = "daily_aquifer_pumping_m3"
    else:
        commanded_key = "daily_irrigation_command_m3"
        executed_key = "daily_irrigation_flow_m3"

    controllers = list(scenario["controllers"])
    commanded = np.stack(
        [
            daily_mean_flow_lps(
                scenario["controllers"][controller]["daily_series"][commanded_key]
            )
            for controller in controllers
        ]
    )
    executed = np.stack(
        [
            daily_mean_flow_lps(
                scenario["controllers"][controller]["daily_series"][executed_key]
            )
            for controller in controllers
        ]
    )
    return controllers, commanded, executed


def select_flow_event(
    controllers: list[str],
    commanded: np.ndarray,
    executed: np.ndarray,
    selection: str,
) -> dict:
    differences = np.abs(commanded - executed)
    if selection == "largest gap":
        controller_index, day_index = np.unravel_index(
            np.argmax(differences),
            differences.shape,
        )
    else:
        nonzero = np.minimum(commanded, executed) > 1e-6
        eligible_differences = np.where(nonzero, differences, np.inf)
        if np.all(np.isinf(eligible_differences)):
            eligible_differences = differences
        controller_index, day_index = np.unravel_index(
            np.argmin(eligible_differences),
            eligible_differences.shape,
        )
    return {
        "controller": controllers[controller_index],
        "controller_index": int(controller_index),
        "day_index": int(day_index),
        "day": int(day_index + 1),
        "gap_lps": float(differences[controller_index, day_index]),
        "commanded_lps": float(commanded[controller_index, day_index]),
        "executed_lps": float(executed[controller_index, day_index]),
    }


def add_zoom_flow_panel(
    axis,
    scenario: dict,
    flow_type: str,
    event: dict,
    color_by_controller: dict[str, tuple],
    context_type: str | None = None,
) -> None:
    config = scenario["configuration"]
    tank = config["tank"]
    total_days = config["total_days"]
    first_day = max(1, event["day"] - 2)
    last_day = min(total_days, event["day"] + 2)
    day_slice = slice(first_day - 1, last_day)
    days = np.arange(first_day, last_day + 1)
    controllers, commanded, executed = flow_data(scenario, flow_type)

    controller_index = controllers.index(event["controller"])
    controller = event["controller"]
    color = color_by_controller[controller]
    axis.plot(
        days,
        executed[controller_index, day_slice],
        color=color,
        linestyle="-",
        label="Executed flow",
    )
    axis.plot(
        days,
        commanded[controller_index, day_slice],
        color=color,
        linestyle=":",
        alpha=0.85,
        label="Commanded flow",
    )

    is_pumping = flow_type == "pumping"
    flow_limit = (
        tank["maximum_pump_flow_ls"]
        if is_pumping
        else tank["maximum_irrigation_flow_ls"]
    )
    axis.axhline(flow_limit, color="red", linestyle="--", linewidth=1)
    axis.axvline(event["day"], color="0.35", linestyle="--", linewidth=1)
    axis.set_xlim(first_day, last_day)
    axis.set_ylabel("Daily mean flow (L/s)")
    axis.set_xlabel("Crop-season day")
    title = (
        f"{flow_type.title()} - {CONTROLLER_SHORT_NAMES[event['controller']]}: "
        f"day {event['day']} ({event['selection']}"
    )
    if event["selection"] in ("largest gap", "closest non-zero match"):
        title += f", gap {event['gap_lps']:.3f} L/s"
    axis.set_title(f"{title})")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, loc="best")

    if context_type is None:
        return

    context_axis = axis.twinx()
    context_series = scenario["controllers"][event["controller"]]["daily_series"]
    if context_type == "drawdown":
        values = context_series["daily_drawdown_m"][day_slice]
        context_axis.plot(
            days,
            values,
            color="black",
            marker="o",
            linestyle="-.",
            linewidth=1.2,
            label=f"{CONTROLLER_SHORT_NAMES[event['controller']]} daily drawdown",
        )
        context_axis.axhline(
            1.0,
            color="darkred",
            linestyle="--",
            linewidth=1,
            label="1 m pump cutoff trigger",
        )
        context_axis.set_ylabel("Daily end-of-day drawdown (m)")
    else:
        values = context_series["daily_tank_volume_m3"][day_slice]
        context_axis.plot(
            days,
            values,
            color="black",
            marker="o",
            linestyle="-.",
            linewidth=1.2,
            label=f"{CONTROLLER_SHORT_NAMES[event['controller']]} daily tank volume",
        )
        context_axis.axhline(
            tank["minimum_m3"],
            color="darkred",
            linestyle="--",
            linewidth=1,
            label="Minimum tank volume",
        )
        context_axis.set_ylabel("Daily end-of-day tank volume (m³)")

    axis.set_title(
        f"{axis.get_title()}\n"
            f"State context: {context_type} on day {event['day']}"
    )


def plot_flow_zoom(name: str, scenario: dict) -> Path:
    config = scenario["configuration"]
    tank = config["tank"]
    controllers = list(scenario["controllers"])
    colors = plt.get_cmap("tab10").colors
    color_by_controller = {
        controller: colors[index]
        for index, controller in enumerate(controllers)
    }

    events = []
    for flow_type in ("pumping", "irrigation"):
        flow_controllers, commanded, executed = flow_data(scenario, flow_type)
        for selection in ("largest gap", "closest non-zero match"):
            event = select_flow_event(
                flow_controllers,
                commanded,
                executed,
                selection,
            )
            event["selection"] = selection
            event["flow_type"] = flow_type
            events.append(event)

    daily_tank = np.stack(
        [
            scenario["controllers"][controller]["daily_series"][
                "daily_tank_volume_m3"
            ]
            for controller in controllers
        ]
    )
    tank_controller_index, tank_day_index = np.unravel_index(
        np.argmin(daily_tank),
        daily_tank.shape,
    )
    tank_event = {
        "controller": controllers[tank_controller_index],
        "controller_index": int(tank_controller_index),
        "day": int(tank_day_index + 1),
        "selection": "lowest daily tank sample",
        "gap_lps": 0.0,
    }

    daily_drawdown = np.stack(
        [
            scenario["controllers"][controller]["daily_series"][
                "daily_drawdown_m"
            ]
            for controller in controllers
        ]
    )
    drawdown_controller_index, drawdown_day_index = np.unravel_index(
        np.argmax(daily_drawdown),
        daily_drawdown.shape,
    )
    drawdown_event = {
        "controller": controllers[drawdown_controller_index],
        "controller_index": int(drawdown_controller_index),
        "day": int(drawdown_day_index + 1),
        "selection": "highest daily drawdown sample",
        "gap_lps": 0.0,
    }

    events.extend((drawdown_event, tank_event))
    events[4]["flow_type"] = "pumping"
    events[4]["selection"] = "highest daily drawdown sample"
    events[5]["flow_type"] = "irrigation"
    events[5]["selection"] = "lowest daily tank sample"

    figure, axes = plt.subplots(3, 2, figsize=(18, 16))
    for axis, event in zip(axes.flat, events, strict=True):
        context_type = None
        if event["selection"] == "highest daily drawdown sample":
            context_type = "drawdown"
        elif event["selection"] == "lowest daily tank sample":
            context_type = "tank"
        add_zoom_flow_panel(
            axis,
            scenario,
            event["flow_type"],
            event,
            color_by_controller,
            context_type,
        )

    legend_handles = [
        Line2D([0], [0], color="black", linestyle="-", label="Executed flow"),
        Line2D([0], [0], color="black", linestyle=":", label="Commanded flow"),
        Line2D([0], [0], color="red", linestyle="--", label="Flow limit"),
    ]
    legend_handles.extend(
        (
            Line2D(
                [0],
                [0],
                color="black",
                marker="o",
                linestyle="-.",
                label="Daily state context",
            ),
            Line2D(
                [0],
                [0],
                color="darkred",
                linestyle="--",
                label="State threshold",
            ),
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.965),
    )
    figure.suptitle(
        f"Commanded vs executed flow: selected windows for {name.replace('_', ' ')}",
        fontsize=15,
        y=0.995,
    )
    figure.text(
        0.5,
        0.015,
        "Each panel zooms to a 5-day window around a selected daily sample. "
        "Flows are daily averages; tank and drawdown context are end-of-day samples. "
        "These aggregates cannot identify exact 10-minute cutoff or empty-tank events.",
        ha="center",
        va="bottom",
        fontsize=9,
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.92))
    output_path = OUTPUT_DIR / f"{name}_flow_zoom.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in SCENARIOS:
        scenario = load_scenario(name)
        paths.append(plot_scenario(name, scenario))
        paths.append(plot_flow_zoom(name, scenario))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
