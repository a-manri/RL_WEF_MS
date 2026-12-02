# WEF system scenario results

Each scenario uses the fixed, regenerated 85-day potato experiment settings for seed, year,
start day, PV/load profile, and ET₀. The baseline case is checked against the saved regenerated
metrics before it is accepted. Resource scenarios retain seed 42 to isolate configuration changes.
ET-stage yield is a model estimate relative to an ideal reference, not measured harvested mass.
The simulator does not model grid imports: the energy-deficit proxy is not measured energy purchased.
Aquifer drawdown is modeled, but finite aquifer storage capacity is not.
Water-flow plots show executed controller flows; daily irrigation volume is the model's cumulative tank outflow.

## Scenario settings
- **baseline_85d** — Matched baseline: same 85-day horizon, seed, weather, crop, initial soil state, tank, battery and aquifer settings as the regenerated comparison. Battery: 100 kWh (initial SoC 100 kWh); tank: 5 m³ (initial 3 m³); initial soil moisture by layer: 0.3, 0.193672, 0.193672, 0.193672, 0.193672; aquifer transmissivity: 0.000406 m²/s; baseline validation: passed against simu_results/wef_ms/summary.csv; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.
- **constrained_resources** — Smaller battery/tank, lower initial SoC and drier soil; aquifer transmissivity halved. Battery: 75 kWh (initial SoC 45 kWh); tank: 3 m³ (initial 0.8 m³); initial soil moisture by layer: 0.16, 0.17, 0.18, 0.19, 0.2; aquifer transmissivity: 0.000203 m²/s; baseline validation: not applicable; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.
- **stress_test** — Low battery/SoC and tank storage, reduced flow limits, very dry soil and low aquifer transmissivity. Battery: 40 kWh (initial SoC 10 kWh); tank: 2.2 m³ (initial 0.35 m³); initial soil moisture by layer: 0.132, 0.14, 0.15, 0.16, 0.17; aquifer transmissivity: 0.000122 m²/s; baseline validation: not applicable; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.

| Scenario | Controller pairing | Legacy yield proxy (%) | ET-stage yield (%) | Water tracking error (%) | Energy deficit proxy (kWh) | Water delivered (m³) |
|---|---|---:|---:|---:|---:|---:|
| baseline_85d | WMS RL + EMS RL | 98.55 | 91.44 | 1.08 | 645.98 | 467.43 | 
| baseline_85d | WMS RL + EMS MPC | 98.81 | 92.04 | 4.73 | 380.20 | 469.90 | 
| baseline_85d | WMS MPC + EMS RL | 99.86 | 96.35 | 0.80 | 656.19 | 486.45 | 
| baseline_85d | WMS MPC + EMS MPC | 99.86 | 96.98 | 4.70 | 373.08 | 499.13 | 
| constrained_resources | WMS RL + EMS RL | 97.78 | 88.73 | 0.36 | 2370.12 | 480.17 | 
| constrained_resources | WMS RL + EMS MPC | 98.34 | 90.31 | 4.85 | 2001.62 | 480.76 | 
| constrained_resources | WMS MPC + EMS RL | 99.28 | 94.69 | 0.25 | 2366.92 | 503.73 | 
| constrained_resources | WMS MPC + EMS MPC | 99.34 | 95.43 | 4.72 | 1999.12 | 512.35 | 
| stress_test | WMS RL + EMS RL | 96.21 | 85.89 | 0.24 | 4779.18 | 484.89 | 
| stress_test | WMS RL + EMS MPC | 95.08 | 82.03 | 10.59 | 4390.96 | 475.40 | 
| stress_test | WMS MPC + EMS RL | 98.45 | 95.26 | 0.23 | 4768.81 | 504.61 | 
| stress_test | WMS MPC + EMS MPC | 98.25 | 93.24 | 12.58 | 4390.53 | 496.97 | 

## Baseline replay differences

PV/load and initial-state fingerprints match the saved run. The cached MPC replay is not bit-for-bit identical; the table lists metric deltas larger than 0.01 in their respective units. Per-metric acceptance limits and all deltas are recorded in `baseline_85d.json`.

| Controller pairing | Metric | Saved run | Cached replay | Difference | Allowed difference |
|---|---|---:|---:|---:|---:|
| WMS RL + EMS MPC | water_delivered_m3 | 469.9966 | 469.9008 | -0.0957 | ±4.7000 |
| WMS RL + EMS MPC | water_requirement_m3 | 448.5440 | 448.6273 | +0.0833 | ±4.4854 |
| WMS RL + EMS MPC | water_tracking_error_percent | 4.7705 | 4.7293 | -0.0412 | ±0.0500 |
| WMS RL + EMS MPC | energy_deficit_proxy_kwh | 379.8013 | 380.1965 | +0.3952 | ±3.7980 |
| WMS RL + EMS MPC | energy_surplus_proxy_kwh | 31796.1719 | 31796.6641 | +0.4922 | ±31.7962 |
| WMS RL + EMS MPC | net_electrical_energy_kwh | 37083.8672 | 37084.0000 | +0.1328 | ±37.0839 |
| WMS RL + EMS MPC | net_residual_energy_kwh | 31416.3711 | 31416.4688 | +0.0977 | ±31.4164 |
| WMS MPC + EMS MPC | legacy_relative_yield_percent | 99.6464 | 99.8600 | +0.2136 | ±0.4982 |
| WMS MPC + EMS MPC | water_delivered_m3 | 495.7176 | 499.1250 | +3.4074 | ±4.9572 |
| WMS MPC + EMS MPC | water_requirement_m3 | 473.6808 | 476.8372 | +3.1563 | ±4.7368 |
| WMS MPC + EMS MPC | water_tracking_error_percent | 4.6664 | 4.7025 | +0.0361 | ±0.0500 |
| WMS MPC + EMS MPC | energy_deficit_proxy_kwh | 370.1972 | 373.0832 | +2.8860 | ±3.7020 |
| WMS MPC + EMS MPC | energy_surplus_proxy_kwh | 31756.0645 | 31754.7930 | -1.2715 | ±31.7561 |
| WMS MPC + EMS MPC | net_electrical_energy_kwh | 37047.6328 | 37042.8281 | -4.8047 | ±37.0476 |
| WMS MPC + EMS MPC | net_residual_energy_kwh | 31385.8672 | 31381.7109 | -4.1562 | ±31.3859 |

## Computation time

| Scenario | Controller pairing | Simulation wall time (s) | Simulated days/s | EMS solver build (s) | EMS solver solve (s) | Solver calls | Cache hits/misses | Cache size |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_85d | WMS RL + EMS RL | 4.62 | 18.3837 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| baseline_85d | WMS RL + EMS MPC | 1836.81 | 0.0463 | 11.94 | 1649.63 | 12240 | 12096/144 | 144 |
| baseline_85d | WMS MPC + EMS RL | 116.99 | 0.7265 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| baseline_85d | WMS MPC + EMS MPC | 1985.00 | 0.0428 | 10.35 | 1660.31 | 12240 | 12096/144 | 144 |
| constrained_resources | WMS RL + EMS RL | 4.73 | 17.9834 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| constrained_resources | WMS RL + EMS MPC | 1786.10 | 0.0476 | 12.15 | 1590.76 | 12240 | 12096/144 | 144 |
| constrained_resources | WMS MPC + EMS RL | 139.68 | 0.6085 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| constrained_resources | WMS MPC + EMS MPC | 1850.83 | 0.0459 | 12.34 | 1529.20 | 12240 | 12096/144 | 144 |
| stress_test | WMS RL + EMS RL | 4.36 | 19.4750 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| stress_test | WMS RL + EMS MPC | 1499.07 | 0.0567 | 10.60 | 1333.58 | 12240 | 12096/144 | 144 |
| stress_test | WMS MPC + EMS RL | 115.80 | 0.7340 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| stress_test | WMS MPC + EMS MPC | 1591.64 | 0.0534 | 10.32 | 1316.47 | 12240 | 12096/144 | 144 |

Scenario-specific configurations and daily time series are in the matching JSON files.
Plots: `controller_comparison.png`, `computation_time.png`, and one `*_daily_traces.png` per scenario.
