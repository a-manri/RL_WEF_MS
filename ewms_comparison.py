#%%
from environments.SimuEnv import SimuEnv
from environments.WMS_policies import RLIrrigationPolicy, RuleBasedIrrigationPolicy, ScheduledIrrigationPolicy, MPCIrrigationPolicy
from environments.EMS_policies import RBPumpingPolicy, RLPumpingPolicy, MPCPumpingPolicy, MPCPumpingPolicy2
from stable_baselines3 import SAC, TD3, PPO
from environments.Cultivates import Cultivates
import pandas as pd
import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import random
from environments.utils.predict_utils import Forecaster, Predictor, load_model
import copy
import os
import pickle
import csv
import json
import hashlib
from environments.Data.EMS.EMS_constants import (
    SoE_max,
    SoE_min,
    T,
    S,
    Vt_max,
    r_wells,
)

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

#%% Top level controllers  

wms_rl_model = SAC.load("logs/wms/weights_5/sac/best_model")
irrigation_rl_policy = RLIrrigationPolicy(n_crops=1, rl_policy=wms_rl_model, isNormalized=True, year=2018)
irrigation_mpc_policy = MPCIrrigationPolicy(1, Cultivates(), year=2018)

# Bottom level controllers
ems_rl_model = TD3.load("logs/ems/weights_6/td3/best_model")
pv_model = Forecaster(load_model("predictive_models/pv_model.pt"))
pd_model = Forecaster(load_model("predictive_models/pd_model.pt"))

ems_mpc_v1 = MPCPumpingPolicy(pv_model=pv_model, pd_model=pd_model)
ems_mpc_v2 = MPCPumpingPolicy2(pv_model=pv_model, pd_model=pd_model)
ems_rl = RLPumpingPolicy(1, ems_rl_model, isNormalized=True)

#%% Setting up the simulation environments
random_seed = 42
TOTAL_DAYS = 85
INIT_DOY = 295
YEAR = 2018

simu_mpc_rl = SimuEnv(irrigation_policy=copy.deepcopy(irrigation_mpc_policy),
                      ems_policy=copy.deepcopy(ems_rl), seed=random_seed)

simu_mpc_mpc = SimuEnv(irrigation_policy=copy.deepcopy(irrigation_mpc_policy),
                       ems_policy=ems_mpc_v1, seed=random_seed)

simu_rl_rl = SimuEnv(irrigation_policy=copy.deepcopy(irrigation_rl_policy),
                      ems_policy=copy.deepcopy(ems_rl), seed=random_seed)

simu_rl_mpc = SimuEnv(irrigation_policy=copy.deepcopy(irrigation_rl_policy),
                        ems_policy=copy.deepcopy(ems_mpc_v1), seed=random_seed)

#setting up the mpc

pv_data = np.concatenate((simu_mpc_mpc.prev_pv_daily_profile, simu_mpc_mpc.pv_daily_profile))
pd_data = simu_mpc_mpc.pd_daily_profile

ems_mpc_v1.init_buffer(pv_data, pd_data)
ems_mpc_v2.init_buffer(pv_data, pd_data)

simu_rl_mpc.ems_policy = copy.deepcopy(ems_mpc_v1) 
simu_mpc_mpc.ems_policy = copy.deepcopy(ems_mpc_v1)

simu_cases = [simu_rl_mpc, simu_rl_rl, simu_mpc_rl, simu_mpc_mpc]
simu_names = ["rl_mpc", "rl_rl", "mpc_rl", "mpc_mpc"]

# simu_cases = [simu_rl_mpc, simu_rl_rl, simu_mpc_rl]
# simu_names = ["rl_mpc", "rl_rl", "mpc_rl"]

# simu_cases = [simu_mpc_mpc]
# simu_names = ["mpc_mpc"]

# simu_cases = [simu_rl_mpc]
# simu_names = ["rl_mpc"]


#%% lets prepare the weather data
doy = simu_mpc_rl.cultivate_env.crops[0].plantation_day
weather_data = pd.read_csv("environments/Data/WMS/extracted_data.csv")
index = int(weather_data.loc[(weather_data["year"] == YEAR) & (weather_data["doy"] == doy)].index.values[0])
path = "./simu_results/wef_ms/"
#%% running the cases
run = True
if run:
    os.makedirs(path, exist_ok=True)
    shared_energy_profile = None
    shared_daily_et0 = None
    shared_initial_state = None
    shared_initial_soil_moisture = None
    for simu, name in zip(simu_cases, simu_names):
        print(f"Running {name} case study...")
        start_time = time.time()
        simu.run(init_doy=INIT_DOY, total_days=TOTAL_DAYS, seed=random_seed)

        end_time = time.time()
        print(f"Finished {name} case study in {end_time - start_time:.2f} seconds.")
        
        mg_data, crop_data, soil_data = simu.get_simu_data()
        if len(crop_data["ET0"]) != TOTAL_DAYS or not np.all(np.isfinite(crop_data["ET0"])):
            raise ValueError(f"{name} did not record finite ET0 for all {TOTAL_DAYS} days.")
        if np.any(crop_data["ET0"] <= 0):
            raise ValueError(f"{name} contains non-positive daily ET0 values.")
        initial_state = mg_data["mg_obs"][0].copy()
        initial_soil_moisture = crop_data["initial_soil_moisture"]
        if shared_energy_profile is None:
            shared_energy_profile = mg_data["mg_dis"].copy()
            shared_daily_et0 = crop_data["ET0"].copy()
            shared_initial_state = initial_state
            shared_initial_soil_moisture = initial_soil_moisture.copy()
        elif not np.allclose(mg_data["mg_dis"], shared_energy_profile):
            raise RuntimeError(f"{name} did not use the same PV/load profile as the other cases.")
        elif not np.allclose(crop_data["ET0"], shared_daily_et0):
            raise RuntimeError(f"{name} did not use the same daily ET0 profile as the other cases.")
        elif not np.allclose(initial_state, shared_initial_state):
            raise RuntimeError(f"{name} did not start from the same microgrid state as the other cases.")
        elif not np.allclose(initial_soil_moisture, shared_initial_soil_moisture):
            raise RuntimeError(f"{name} did not start from the same soil moisture as the other cases.")

        simu_path = path + name

        if not os.path.exists(simu_path):
            os.makedirs(simu_path)

        with open(simu_path + "/mg_data.pkl", "wb") as f:
            pickle.dump(mg_data, f)

        with open(simu_path + "/crop_data.pkl", "wb") as f:
            pickle.dump(crop_data, f)

        with open(simu_path + "/soil_data.pkl", "wb") as f:
            pickle.dump(soil_data, f)

    profile_hash = hashlib.sha256(shared_energy_profile.tobytes()).hexdigest()
    run_metadata = {
        "seed": random_seed,
        "year": YEAR,
        "initial_day_of_year": INIT_DOY,
        "simulation_days": TOTAL_DAYS,
        "daily_et0_range_mm_day": [
            float(np.min(shared_daily_et0)),
            float(np.max(shared_daily_et0)),
        ],
        "controller_cases": simu_names,
        "same_pv_and_load_profiles_for_all_cases": True,
        "pv_load_profile_sha256": profile_hash,
        "same_daily_et0_profile_for_all_cases": True,
        "same_initial_states_for_all_cases": True,
        "initial_microgrid_state": shared_initial_state.tolist(),
        "initial_soil_moisture_by_layer": shared_initial_soil_moisture.tolist(),
        "initial_tank_volume_m3": float(shared_initial_state[0]),
        "tank_capacity_m3": Vt_max,
        "initial_battery_soe_kwh": float(shared_initial_state[4]),
        "battery_bounds_kwh": [SoE_min, SoE_max],
        "aquifer_parameters": {
            "transmissivity_m2_s": T,
            "storativity": S,
            "well_radius_m": r_wells,
            "finite_storage_capacity_modeled": False,
        },
        "energy_purchase_note": (
            "Grid imports assume an unlimited grid and are calculated from the bus-side "
            "residual after PV and actual battery dispatch. Negative battery-manager "
            "energy residual remains a separate deficit proxy."
        ),
        "yield_metric_note": (
            "The 85-day relative-yield proxy is a geometric mean of daily Ky/Ks "
            "response factors, clipped to [0, 1]. It is not measured harvest yield; "
            "the configured potato stages total 115 days."
        ),
    }
    with open(os.path.join(path, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

#%% compute the metrics

energy_deficit = []
energy_surplus = []
grid_imports = []
net_energy = []
net_energy_residual = []
ref_tracking_error = []
relative_yields = []
water_usages = []
water_ref = []
case_data = {}

plot_days = 2
tt = np.linspace(0,plot_days*24, plot_days*144)

fig, axs = plt.subplots(3, 1, figsize = (7,7))
fig2, axs2 = plt.subplots(2, 1, figsize = (7,5))
linestyles = ["-", "-", "-"]#["dashed", "solid", "-."]
colors = ["tab:blue", "tab:orange", "tab:green"]

for idx, name in enumerate(simu_names):
    simu_path = path + name
    crop_data = pickle.load(open(simu_path + "/crop_data.pkl", "rb"))
    soil_data = pickle.load(open(simu_path + "/soil_data.pkl", "rb"))
    mg_data = pickle.load(open(simu_path + "/mg_data.pkl", "rb"))
    case_data[name] = (mg_data, crop_data, soil_data)

    mg_obs = mg_data["mg_obs"]
    energy_residual = mg_obs[1:, 5]
    energy_deficit.append(float(-np.minimum(energy_residual, 0).sum()))
    energy_surplus.append(float(np.maximum(energy_residual, 0).sum()))
    grid_imports.append(float(np.sum(mg_data["mg_grid_import_kwh"])))
    
    mg_obs_144 = mg_data["end_of_day_samples"]
    v_reqs = crop_data["v_reqs"]
    #compute the relative yield
    crop_obs = crop_data["cultivate_obs"]
    k_s = crop_obs[1:, 7]
    k_y = crop_obs[1:, 10]
    energy_balance = np.sum(
        (mg_data["mg_dis"][:, 0] - mg_data["mg_dis"][:, 1] - mg_obs[1:, 3]) * 600 / 3600
    )
    net_energy.append(float(energy_balance))
    net_energy_residual.append(float(np.sum(energy_residual)))

    daily_yield_factors = np.clip(1 - k_y * (1 - k_s), 0.0, 1.0)
    relative_yield = (
        0.0
        if np.any(daily_yield_factors == 0)
        else np.exp(np.mean(np.log(daily_yield_factors)))
    )
    relative_yields.append(relative_yield)
    water_usage = np.sum(mg_obs_144[:,1])
    mask = v_reqs != 0
    errors = np.zeros_like(v_reqs)
    errors[mask] = np.abs((v_reqs[mask] - mg_obs_144[:, 1][mask]) / v_reqs[mask]) * 100  # MAPE for nonzero v_reqs

    ref_tracking_error.append(np.mean(errors[mask]) if np.any(mask) else 0.0)
    water_usages.append(water_usage)
    if idx > 2:
        label = f"{name[3:].upper()}"
        if label == "MPC":
            label = "MPC-1"
        #label2 = r"$\pi_{we}^{" + f"{name[3:].upper()}" + "}$"
        
        axs[2].plot(tt, mg_data["mg_actions"][144:144*(plot_days+1), 0],label = label, ls = linestyles[np.mod(idx, 3)])
        
        n_vreqs = np.array([v_reqs[1]]*144 + [v_reqs[2]]*144) 
        axs2[1].plot(tt, n_vreqs - mg_data["mg_obs"][144+1:144*(plot_days+1)+1, 1], label = label)
    else:
        label = f"{name[4:].upper()}"
        if label == "MPC":
            label = "MPC-2"
        #label2 = r"$\pi_{we}^{" + f"{name[4:].upper()}" + "}$"
        axs[1].plot(tt, mg_data["mg_actions"][144:144*(plot_days+1), 0],label = label, ls = linestyles[np.mod(idx, 3)])


        n_vreqs = np.array([v_reqs[1]]*144 + [v_reqs[2]]*144) 
        axs2[0].plot(tt, n_vreqs - mg_data["mg_obs"][144+1:144*(plot_days+1)+1, 1], label = label)

    # plot water requirements
    water_ref.append(np.sum(v_reqs))

axs[0].plot(tt, mg_data["mg_dis"][144:144*(plot_days+1), 0], color = "tab:purple")
axs[0].set_ylabel(r"Solar radiation $(kW/m^2$)")
axs[0].grid(which = "both")
#axs[0].plot(mg_data["mg_obs"][144:144*(plot_days+1), 5])
axs[2].set_title("RL-based WF-MS")
axs[2].set_ylabel(r"Water extraction $(l/s)$")
axs[2].set_xlabel("Time (hours)")
axs[2].set_ylim(0,1)
axs[2].grid(which = "both")

axs[1].set_title("MPC-based WF-MS")
axs[1].set_ylabel(r"Water extraction $(l/s)$")
axs[1].set_ylim(0,1)
axs[1].grid(which = "both")

axs2[0].set_title("MPC-based WF-MS")
axs2[0].legend()
axs2[1].set_title("RL-based WF-MS")
axs2[1].legend()
axs2[0].grid(which = "both")
axs2[1].grid(which = "both")

axs2[0].set_ylabel(r"Irrigation Error $(l/s)$")
axs2[1].set_ylabel(r"Irrigation Error $(l/s)$")

axs2[1].set_xlabel(r"Time (hours)")


for ax in axs[1:]: ax.legend()
fig.tight_layout()
fig2.tight_layout()

fig.savefig(os.path.join(path, "pumpings.pdf"), dpi=300)
fig2.savefig(os.path.join(path, "errors.pdf"), dpi=300)

#%%
# Print metrics of each simulation case
for i, name in enumerate(simu_names):
    print(f"Simulation Case: {name.upper()}")
    print(f"  - Relative Yield: {relative_yields[i]*100:.2f} %")
    print(f"  - Water Usage: {water_usages[i]:.2f} m3")
    print(f"  - Grid Imports: {grid_imports[i]:.2f} kWh")
    print(f"  - Energy Deficit Proxy: {energy_deficit[i]:.2f} kWh")
    print(f"  - Energy Surplus Proxy: {energy_surplus[i]:.2f} kWh")
    print(f"  - Net Electrical Energy: {net_energy[i]:.2f} kWh")
    print(f"  - Reference Tracking Error: {ref_tracking_error[i]:.2f} %")
    print(f"  - Water Requirement: {water_ref[i]:.2f} m3")
    print("")

metrics_rows = []
for idx, name in enumerate(simu_names):
    mg_data, crop_data, _ = case_data[name]
    metrics_rows.append({
        "simulation_case": name.upper(),
        "days": int(len(crop_data["v_reqs"])),
        "relative_yield_percent": float(relative_yields[idx] * 100),
        "water_usage_m3": float(water_usages[idx]),
        "water_requirement_m3": float(water_ref[idx]),
        "reference_tracking_error_percent": float(ref_tracking_error[idx]),
        "grid_import_kwh": float(grid_imports[idx]),
        "energy_deficit_proxy_kwh": float(energy_deficit[idx]),
        "energy_surplus_proxy_kwh": float(energy_surplus[idx]),
        "net_electrical_energy_kwh": float(net_energy[idx]),
        "net_energy_residual_kwh": float(net_energy_residual[idx]),
    })

with open(os.path.join(path, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0]))
    writer.writeheader()
    writer.writerows(metrics_rows)
with open(os.path.join(path, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(metrics_rows, f, indent=2)
with open(os.path.join(path, "summary.txt"), "w", encoding="utf-8") as f:
    for i, name in enumerate(simu_names):
        f.write(f"Simulation Case: {name.upper()}\n")
        f.write(f"  - Relative Yield: {relative_yields[i]*100:.2f} %\n")
        f.write(f"  - Water Usage: {water_usages[i]:.2f} m3\n")
        f.write(f"  - Grid Imports: {grid_imports[i]:.2f} kWh\n")
        f.write(f"  - Energy Deficit Proxy: {energy_deficit[i]:.2f} kWh\n")
        f.write(f"  - Energy Surplus Proxy: {energy_surplus[i]:.2f} kWh\n")
        f.write(f"  - Net Electrical Energy: {net_energy[i]:.2f} kWh\n")
        f.write(f"  - Reference Tracking Error: {ref_tracking_error[i]:.2f} %\n")
        f.write(f"  - Water Requirement: {water_ref[i]:.2f} m3\n\n")

#%%
# Plot the first 2 days of operation in mg_data
# Load rl-mpc data
simu_path = path + "mpc_mpc"
crop_data = pickle.load(open(simu_path + "/crop_data.pkl", "rb"))
soil_data = pickle.load(open(simu_path + "/soil_data.pkl", "rb"))
mg_data = pickle.load(open(simu_path + "/mg_data.pkl", "rb"))
day_plot_init = 1
day_plot_end = 85
plt.figure(figsize=(10, 6))
plt.plot( mg_data["mg_actions"][144*day_plot_init:144*day_plot_end, 0], label="Pumping Action")
plt.plot(mg_data["mg_obs"][144*day_plot_init+1:144*day_plot_end+1, 1], label="Irrigation Volume")
plt.plot(np.repeat(crop_data["v_reqs"][day_plot_init:day_plot_end], 144), label="Irrigation Requirement", linestyle='--')
plt.xlabel("Time (hours)")
plt.legend()
plt.title(f"Microgrid Data")
plt.grid()
plt.tight_layout()
plt.savefig(path + f"mg_data_days.png", dpi=300)

#%% Plotting the results in bar plots
simu_names2 = [name.replace("_", "+").upper() for name in simu_names]

#%%
# plot the relative yields


colors = plt.cm.tab10.colors  # Use a colormap to assign different colors

# Plot the relative yields
plt.figure(figsize=(8, 4))
plt.bar(simu_names2, np.array(relative_yields)*100, color=colors[:len(simu_names)])
#plt.xlabel('Simulation Cases')
plt.ylabel(r'Relative Yield [\%]')
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(axis='y', alpha=0.75)
plt.savefig(path + "relative_yields.png", dpi=300)

plt.figure(figsize=(8, 4))
plt.bar(simu_names2, water_usages, color=colors[:len(simu_names)])
plt.xlabel('Simulation Cases')
plt.ylabel('Water Usage [m3]')
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(axis='y', alpha=0.75)
plt.savefig(path + "water_usages.png", dpi=300)

# Plot battery-manager deficit proxy separately from bus-side grid imports.
plt.figure(figsize=(8, 4))
plt.grid(axis='y', alpha=0.75)
plt.bar(simu_names2, energy_deficit, color=colors[:len(simu_names)])
plt.ylabel('Energy Deficit Proxy [kWh]', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(path + "energy_deficit_proxy.png", dpi=300)

plt.figure(figsize=(8, 4))
plt.grid(axis='y', alpha=0.75)
plt.bar(simu_names2, grid_imports, color=colors[:len(simu_names)])
plt.ylabel('Grid Imports [kWh]', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(path + "grid_imports.png", dpi=300)
plt.savefig(path + "energy_purchased.png", dpi=300)

plt.figure(figsize=(8, 4))
plt.grid(axis='y', alpha=0.75)
plt.bar(simu_names2, net_energy, color=colors[:len(simu_names)])
plt.ylabel('Net Electrical Energy [kWh]', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(path + "net_energy.png", dpi=300)

# Plot the reference tracking error
plt.figure(figsize=(8, 4))
plt.bar(simu_names2, ref_tracking_error, color=colors[:len(simu_names)])
plt.xlabel('Simulation Cases')
plt.ylabel(r'Reference Tracking Error [\%]')
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(axis='y', alpha=0.75)
plt.savefig(path + "ref_tracking_error.png", dpi=300)

days = np.arange(1, TOTAL_DAYS + 1)
fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
for ax, name in zip(axes.flat, simu_names):
    _, _, soil_data = case_data[name]
    for layer_idx in range(5):
        ax.plot(
            days,
            soil_data[f"layer_{layer_idx}_0"],
            label=("surface evaporation layer" if layer_idx == 4 else f"soil layer {layer_idx}"),
        )
    ax.set_title(name.upper())
    ax.set_ylabel("Volumetric soil moisture, theta")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
for ax in axes[-1, :]:
    ax.set_xlabel("Day")
fig.suptitle("Soil moisture by layer")
fig.tight_layout()
fig.savefig(os.path.join(path, "soil_moisture.png"), dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
for ax, name in zip(axes.flat, simu_names):
    mg_data, _, _ = case_data[name]
    actions = mg_data["mg_actions"]
    time_days = np.arange(len(actions)) / 144
    ax.plot(time_days, actions[:, 0], label="Aquifer to tank pump (L/s)", linewidth=0.8)
    ax.plot(time_days, actions[:, 1], label="Tank to irrigation (L/s)", linewidth=0.8)
    ax.set_title(name.upper())
    ax.set_ylabel("Flow rate (L/s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
for ax in axes[-1, :]:
    ax.set_xlabel("Simulation day")
fig.suptitle("Water flow trajectories")
fig.tight_layout()
fig.savefig(os.path.join(path, "water_flow_rates.png"), dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
for ax, name in zip(axes.flat, simu_names):
    mg_data, crop_data, _ = case_data[name]
    action_days = mg_data["mg_actions"].reshape(TOTAL_DAYS, 144, 2)
    pumped_m3 = action_days[:, :, 0].sum(axis=1) * 600 / 1000
    irrigated_m3 = action_days[:, :, 1].sum(axis=1) * 600 / 1000
    ax.plot(days, pumped_m3, label="Pumped from aquifer (m3/day)")
    ax.plot(days, irrigated_m3, label="Irrigated (m3/day)")
    ax.plot(days, crop_data["v_reqs"], "--", label="Requested (m3/day)")
    ax.set_title(name.upper())
    ax.set_ylabel("Daily volume (m3)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
for ax in axes[-1, :]:
    ax.set_xlabel("Day")
fig.suptitle("Daily pumping, irrigation and requested water")
fig.tight_layout()
fig.savefig(os.path.join(path, "daily_water_volumes.png"), dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
for ax, name in zip(axes.flat, simu_names):
    mg_data, _, _ = case_data[name]
    obs = mg_data["mg_obs"][1:]
    time_days = np.arange(len(obs)) / 144
    ax.plot(time_days, obs[:, 0], color="tab:blue", label="Tank volume (m3)")
    ax.axhline(Vt_max, color="tab:blue", linestyle="--", label=f"Tank capacity ({Vt_max:g} m3)")
    ax2 = ax.twinx()
    ax2.plot(time_days, obs[:, 2], color="tab:red", alpha=0.8, label="Aquifer drawdown (m)")
    ax2.axhline(1.0, color="tab:red", linestyle=":", label="Drawdown limit (+/-1 m)")
    ax2.axhline(-1.0, color="tab:red", linestyle=":")
    ax.set_title(name.upper())
    ax.set_ylabel("Tank volume (m3)", color="tab:blue")
    ax2.set_ylabel("Aquifer drawdown (m)", color="tab:red")
    ax.grid(alpha=0.3)
    handles, labels_ = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels_ + labels2, fontsize=7, loc="best")
for ax in axes[-1, :]:
    ax.set_xlabel("Simulation day")
fig.suptitle("Tank capacity and modeled aquifer drawdown (finite aquifer capacity not modeled)")
fig.tight_layout()
fig.savefig(os.path.join(path, "tank_and_aquifer_drawdown.png"), dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
for ax, name in zip(axes.flat, simu_names):
    mg_data, _, _ = case_data[name]
    obs = mg_data["mg_obs"][1:]
    disturbances = mg_data["mg_dis"]
    time_days = np.arange(len(disturbances)) / 144
    ax.plot(time_days, disturbances[:, 0], label="PV power (kW)", linewidth=0.8)
    ax.plot(time_days, disturbances[:, 1], label="Load power (kW)", linewidth=0.8)
    ax.plot(time_days, obs[:, 3], label="Pump power (kW)", linewidth=0.8)
    ax.set_title(name.upper())
    ax.set_ylabel("Power (kW)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
for ax in axes[-1, :]:
    ax.set_xlabel("Simulation day")
fig.suptitle("PV, load and pumping power")
fig.tight_layout()
fig.savefig(os.path.join(path, "electrical_power_flows.png"), dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
for ax, name in zip(axes.flat, simu_names):
    mg_data, _, _ = case_data[name]
    obs = mg_data["mg_obs"][1:]
    residual_by_day = obs[:, 5].reshape(TOTAL_DAYS, 144)
    deficit_by_day = -np.minimum(residual_by_day, 0).sum(axis=1)
    surplus_by_day = np.maximum(residual_by_day, 0).sum(axis=1)
    ax.plot(days, obs[::144, 4], color="tab:blue", label="Battery SoE (kWh)")
    ax.set_ylabel("Battery SoE (kWh)", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(days, deficit_by_day, color="tab:red", label="Energy deficit proxy (kWh/day)")
    ax2.plot(days, surplus_by_day, color="tab:green", label="Energy surplus proxy (kWh/day)")
    ax2.set_ylabel("Residual energy (kWh/day)")
    ax.set_title(name.upper())
    ax.grid(alpha=0.3)
    handles, labels_ = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels_ + labels2, fontsize=7, loc="best")
for ax in axes[-1, :]:
    ax.set_xlabel("Day")
fig.suptitle("Battery state and energy deficit/surplus (no grid-purchase model)")
fig.tight_layout()
fig.savefig(os.path.join(path, "battery_and_energy_residual.png"), dpi=180)
plt.close(fig)

with open(os.path.join(path, "model_notes.txt"), "w", encoding="utf-8") as f:
    f.write(
        "Water usage is irrigation delivered from tank to field; pumping from aquifer "
        "to tank is separately integrated from the pump-flow actions. The aquifer "
        "model computes drawdown from transmissivity, storativity and well radius; "
        "it does not contain a finite aquifer storage capacity. The microgrid does "
        "not model grid purchases. Negative energy residual is reported as an "
        "energy-deficit proxy, and positive residual as surplus/curtailment. The "
        "relative-yield value is a daily Ky/Ks model proxy over 85 days, not measured "
        "harvest yield; the configured potato stages total 115 days.\n"
    )

# %%
plt.show()
# %%
