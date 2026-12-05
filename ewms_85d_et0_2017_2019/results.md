# WEF system scenario results

Each run simulates an 85-day potato season. Selected ET0/precipitation windows: year 2017, DOY 295, year 2018, DOY 295, year 2019, DOY 295.
Each window uses daily climate records from the selected year and starting day-of-year; all resource
scenarios within that window share the same climate sequence. The reference baseline check applies only
to the original 2018, day-295 window. Resource scenarios retain seed 42.
ET-stage yield is a model estimate relative to an ideal reference, not measured harvested mass.
Grid imports assume an unlimited grid and are calculated from the bus-side residual after PV and actual battery dispatch. The battery-manager energy-deficit proxy is retained as a separate diagnostic.
Aquifer drawdown is modeled, but finite aquifer storage capacity is not.
Water-flow plots show executed controller flows; daily irrigation volume is the model's cumulative tank outflow.

## Scenario settings
- **baseline_85d** — Matched baseline: same 85-day horizon, seed, weather, crop, initial soil state, tank, battery and aquifer settings as the regenerated comparison. ET0/precipitation year 2017, start DOY 295; Battery: 100 kWh (initial SoC 100 kWh); tank: 5 m³ (initial 3 m³); initial soil moisture by layer: 0.3, 0.193672, 0.193672, 0.193672, 0.193672; aquifer transmissivity: 0.000406 m²/s; baseline validation: not performed; ET0 year/start day differs from the reference run; ideal ET by crop stage: 111.2, 170.0, 193.6, 6.6 mm.
- **constrained_resources** — Reduced battery and tank capacities with approved initial states and soil moisture; operating limits, aquifer, crop, and profiles remain at baseline. ET0/precipitation year 2017, start DOY 295; Battery: 70 kWh (initial SoC 70 kWh); tank: 3.5 m³ (initial 2.1 m³); initial soil moisture by layer: 0.249, 0.18, 0.18, 0.18, 0.18; aquifer transmissivity: 0.000406 m²/s; baseline validation: not applicable; ideal ET by crop stage: 111.2, 170.0, 193.6, 6.6 mm.
- **stress_test** — Further reduced battery and tank capacities with approved initial states and soil moisture; operating limits, aquifer, crop, and profiles remain at baseline. ET0/precipitation year 2017, start DOY 295; Battery: 40 kWh (initial SoC 40 kWh); tank: 2 m³ (initial 1.2 m³); initial soil moisture by layer: 0.198, 0.18, 0.18, 0.18, 0.18; aquifer transmissivity: 0.000406 m²/s; baseline validation: not applicable; ideal ET by crop stage: 111.2, 170.0, 193.6, 6.6 mm.
- **baseline_85d** — Matched baseline: same 85-day horizon, seed, weather, crop, initial soil state, tank, battery and aquifer settings as the regenerated comparison. ET0/precipitation year 2018, start DOY 295; Battery: 100 kWh (initial SoC 100 kWh); tank: 5 m³ (initial 3 m³); initial soil moisture by layer: 0.3, 0.193672, 0.193672, 0.193672, 0.193672; aquifer transmissivity: 0.000406 m²/s; baseline validation: completed with metric differences beyond tolerance: WMS RL + EMS MPC: water_delivered_m3, water_requirement_m3; WMS MPC + EMS RL: water_tracking_error_percent, energy_deficit_proxy_kwh; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.
- **constrained_resources** — Reduced battery and tank capacities with approved initial states and soil moisture; operating limits, aquifer, crop, and profiles remain at baseline. ET0/precipitation year 2018, start DOY 295; Battery: 70 kWh (initial SoC 70 kWh); tank: 3.5 m³ (initial 2.1 m³); initial soil moisture by layer: 0.249, 0.18, 0.18, 0.18, 0.18; aquifer transmissivity: 0.000406 m²/s; baseline validation: not applicable; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.
- **stress_test** — Further reduced battery and tank capacities with approved initial states and soil moisture; operating limits, aquifer, crop, and profiles remain at baseline. ET0/precipitation year 2018, start DOY 295; Battery: 40 kWh (initial SoC 40 kWh); tank: 2 m³ (initial 1.2 m³); initial soil moisture by layer: 0.198, 0.18, 0.18, 0.18, 0.18; aquifer transmissivity: 0.000406 m²/s; baseline validation: not applicable; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.
- **baseline_85d** — Matched baseline: same 85-day horizon, seed, weather, crop, initial soil state, tank, battery and aquifer settings as the regenerated comparison. ET0/precipitation year 2019, start DOY 295; Battery: 100 kWh (initial SoC 100 kWh); tank: 5 m³ (initial 3 m³); initial soil moisture by layer: 0.3, 0.193672, 0.193672, 0.193672, 0.193672; aquifer transmissivity: 0.000406 m²/s; baseline validation: not performed; ET0 year/start day differs from the reference run; ideal ET by crop stage: 128.0, 186.2, 191.9, 6.7 mm.
- **constrained_resources** — Reduced battery and tank capacities with approved initial states and soil moisture; operating limits, aquifer, crop, and profiles remain at baseline. ET0/precipitation year 2019, start DOY 295; Battery: 70 kWh (initial SoC 70 kWh); tank: 3.5 m³ (initial 2.1 m³); initial soil moisture by layer: 0.249, 0.18, 0.18, 0.18, 0.18; aquifer transmissivity: 0.000406 m²/s; baseline validation: not applicable; ideal ET by crop stage: 128.0, 186.2, 191.9, 6.7 mm.
- **stress_test** — Further reduced battery and tank capacities with approved initial states and soil moisture; operating limits, aquifer, crop, and profiles remain at baseline. ET0/precipitation year 2019, start DOY 295; Battery: 40 kWh (initial SoC 40 kWh); tank: 2 m³ (initial 1.2 m³); initial soil moisture by layer: 0.198, 0.18, 0.18, 0.18, 0.18; aquifer transmissivity: 0.000406 m²/s; baseline validation: not applicable; ideal ET by crop stage: 128.0, 186.2, 191.9, 6.7 mm.

| ET0 year | Start DOY | Scenario | Controller pairing | Legacy yield proxy (%) | ET-stage yield (%) | Water tracking error (%) | Energy deficit proxy (kWh) | Grid imports (kWh) | Water delivered (m³) |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2017 | 295 | baseline_85d | WMS RL + EMS RL | 98.47 | 87.40 | 1.15 | 650.81 | 748.43 | 463.08 |
| 2017 | 295 | baseline_85d | WMS RL + EMS MPC | 98.88 | 88.95 | 4.67 | 382.53 | 439.91 | 465.72 |
| 2017 | 295 | baseline_85d | WMS MPC + EMS RL | 99.87 | 96.17 | 0.88 | 665.29 | 765.08 | 487.08 |
| 2017 | 295 | baseline_85d | WMS MPC + EMS MPC | 99.85 | 96.79 | 4.70 | 374.66 | 430.86 | 492.18 |
| 2017 | 295 | constrained_resources | WMS RL + EMS RL | 98.83 | 90.40 | 0.36 | 3301.81 | 3797.09 | 473.41 |
| 2017 | 295 | constrained_resources | WMS RL + EMS MPC | 98.94 | 88.25 | 4.98 | 2843.42 | 3269.94 | 475.37 |
| 2017 | 295 | constrained_resources | WMS MPC + EMS RL | 99.79 | 96.73 | 0.39 | 3317.22 | 3814.81 | 496.07 |
| 2017 | 295 | constrained_resources | WMS MPC + EMS MPC | 99.97 | 97.40 | 4.98 | 2841.06 | 3267.22 | 499.59 |
| 2017 | 295 | stress_test | WMS RL + EMS RL | 98.42 | 87.09 | 0.35 | 5905.17 | 6790.94 | 474.57 |
| 2017 | 295 | stress_test | WMS RL + EMS MPC | 98.64 | 87.39 | 4.99 | 5397.11 | 6206.68 | 479.68 |
| 2017 | 295 | stress_test | WMS MPC + EMS RL | 99.75 | 96.46 | 0.30 | 5911.48 | 6798.20 | 503.51 |
| 2017 | 295 | stress_test | WMS MPC + EMS MPC | 99.70 | 96.87 | 4.99 | 5390.87 | 6199.50 | 509.24 |
| 2018 | 295 | baseline_85d | WMS RL + EMS RL | 98.56 | 91.47 | 1.12 | 652.24 | 750.08 | 467.54 |
| 2018 | 295 | baseline_85d | WMS RL + EMS MPC | 99.03 | 90.14 | 4.74 | 379.34 | 436.25 | 463.82 |
| 2018 | 295 | baseline_85d | WMS MPC + EMS RL | 99.64 | 95.73 | 0.93 | 666.60 | 766.59 | 482.57 |
| 2018 | 295 | baseline_85d | WMS MPC + EMS MPC | 99.88 | 96.76 | 4.66 | 373.29 | 429.28 | 496.02 |
| 2018 | 295 | constrained_resources | WMS RL + EMS RL | 98.57 | 91.03 | 0.40 | 3300.09 | 3795.10 | 472.89 |
| 2018 | 295 | constrained_resources | WMS RL + EMS MPC | 99.14 | 92.89 | 4.98 | 2841.20 | 3267.38 | 473.96 |
| 2018 | 295 | constrained_resources | WMS MPC + EMS RL | 99.96 | 97.43 | 0.32 | 3311.64 | 3808.38 | 500.35 |
| 2018 | 295 | constrained_resources | WMS MPC + EMS MPC | 99.95 | 96.68 | 4.98 | 2840.73 | 3266.84 | 495.71 |
| 2018 | 295 | stress_test | WMS RL + EMS RL | 98.37 | 88.24 | 0.28 | 5898.18 | 6782.91 | 471.96 |
| 2018 | 295 | stress_test | WMS RL + EMS MPC | 98.85 | 92.12 | 4.99 | 5395.78 | 6205.15 | 478.65 |
| 2018 | 295 | stress_test | WMS MPC + EMS RL | 99.68 | 96.74 | 0.32 | 5913.07 | 6800.03 | 499.43 |
| 2018 | 295 | stress_test | WMS MPC + EMS MPC | 99.76 | 96.54 | 4.99 | 5390.74 | 6199.35 | 507.46 |
| 2019 | 295 | baseline_85d | WMS RL + EMS RL | 97.69 | 88.13 | 1.08 | 677.32 | 778.92 | 490.67 |
| 2019 | 295 | baseline_85d | WMS RL + EMS MPC | 98.28 | 90.56 | 4.67 | 383.55 | 441.09 | 498.38 |
| 2019 | 295 | baseline_85d | WMS MPC + EMS RL | 99.85 | 96.18 | 0.91 | 701.10 | 806.27 | 524.59 |
| 2019 | 295 | baseline_85d | WMS MPC + EMS MPC | 99.76 | 96.41 | 4.64 | 378.73 | 435.54 | 523.07 |
| 2019 | 295 | constrained_resources | WMS RL + EMS RL | 97.62 | 88.17 | 0.40 | 3323.72 | 3822.27 | 498.01 |
| 2019 | 295 | constrained_resources | WMS RL + EMS MPC | 98.21 | 90.48 | 4.98 | 2842.38 | 3268.74 | 503.81 |
| 2019 | 295 | constrained_resources | WMS MPC + EMS RL | 99.59 | 95.32 | 0.36 | 3329.84 | 3829.32 | 524.07 |
| 2019 | 295 | constrained_resources | WMS MPC + EMS MPC | 99.94 | 97.48 | 4.97 | 2839.88 | 3265.86 | 532.85 |
| 2019 | 295 | stress_test | WMS RL + EMS RL | 97.14 | 86.83 | 0.35 | 5925.51 | 6814.34 | 500.31 |
| 2019 | 295 | stress_test | WMS RL + EMS MPC | 97.96 | 90.06 | 4.99 | 5396.74 | 6206.25 | 508.87 |
| 2019 | 295 | stress_test | WMS MPC + EMS RL | 99.74 | 96.53 | 0.41 | 5938.14 | 6828.86 | 531.66 |
| 2019 | 295 | stress_test | WMS MPC + EMS MPC | 99.76 | 96.96 | 4.99 | 5394.72 | 6203.93 | 538.26 |

## Reference baseline replay differences

PV/load and initial-state fingerprints match the saved run. The cached MPC replay is not bit-for-bit identical; the table lists metric deltas larger than 0.01 in their respective units. Per-metric acceptance limits and all deltas are recorded in the canonical ET0-window folder's `baseline_85d.json`.

| Controller pairing | Metric | Saved run | Cached replay | Difference | Allowed difference |
|---|---|---:|---:|---:|---:|
| ET0 2018 DOY 295 / WMS RL + EMS RL | water_delivered_m3 | 467.4304 | 467.5418 | +0.1114 | ±4.6743 |
| ET0 2018 DOY 295 / WMS RL + EMS RL | water_requirement_m3 | 471.5334 | 471.4290 | -0.1045 | ±4.7153 |
| ET0 2018 DOY 295 / WMS RL + EMS RL | water_tracking_error_percent | 1.0837 | 1.1167 | +0.0329 | ±0.0500 |
| ET0 2018 DOY 295 / WMS RL + EMS RL | energy_deficit_proxy_kwh | 645.9822 | 652.2418 | +6.2596 | ±6.4598 |
| ET0 2018 DOY 295 / WMS RL + EMS RL | energy_surplus_proxy_kwh | 32062.8301 | 32064.8789 | +2.0488 | ±32.0628 |
| ET0 2018 DOY 295 / WMS RL + EMS RL | net_electrical_energy_kwh | 37091.4688 | 37086.6680 | -4.8008 | ±37.0915 |
| ET0 2018 DOY 295 / WMS RL + EMS RL | net_residual_energy_kwh | 31416.8477 | 31412.6367 | -4.2109 | ±31.4168 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | legacy_relative_yield_percent | 98.8143 | 99.0325 | +0.2181 | ±0.4941 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | water_delivered_m3 | 469.9966 | 463.8234 | -6.1732 | ±4.7000 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | water_requirement_m3 | 448.5440 | 442.7185 | -5.8255 | ±4.4854 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | water_tracking_error_percent | 4.7705 | 4.7449 | -0.0256 | ±0.0500 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | energy_deficit_proxy_kwh | 379.8013 | 379.3443 | -0.4571 | ±3.7980 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | energy_surplus_proxy_kwh | 31796.1719 | 31802.5430 | +6.3711 | ±31.7962 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | net_electrical_energy_kwh | 37083.8672 | 37091.8828 | +8.0156 | ±37.0839 |
| ET0 2018 DOY 295 / WMS RL + EMS MPC | net_residual_energy_kwh | 31416.3711 | 31423.1953 | +6.8242 | ±31.4164 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | legacy_relative_yield_percent | 99.8568 | 99.6388 | -0.2179 | ±0.4993 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | water_delivered_m3 | 486.4540 | 482.5696 | -3.8844 | ±4.8645 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | water_requirement_m3 | 488.7438 | 484.7286 | -4.0151 | ±4.8874 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | water_tracking_error_percent | 0.7982 | 0.9322 | +0.1340 | ±0.0500 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | energy_deficit_proxy_kwh | 656.1876 | 666.6023 | +10.4147 | ±6.5619 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | energy_surplus_proxy_kwh | 32054.4844 | 32060.6133 | +6.1289 | ±32.0545 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | net_electrical_energy_kwh | 37069.8438 | 37065.0781 | -4.7656 | ±37.0698 |
| ET0 2018 DOY 295 / WMS MPC + EMS RL | net_residual_energy_kwh | 31398.2969 | 31394.0098 | -4.2871 | ±31.3983 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | legacy_relative_yield_percent | 99.6464 | 99.8818 | +0.2354 | ±0.4982 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | water_delivered_m3 | 495.7176 | 496.0222 | +0.3045 | ±4.9572 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | water_requirement_m3 | 473.6808 | 473.7923 | +0.1114 | ±4.7368 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | water_tracking_error_percent | 4.6664 | 4.6564 | -0.0100 | ±0.0500 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | energy_deficit_proxy_kwh | 370.1972 | 373.2896 | +3.0923 | ±3.7020 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | energy_surplus_proxy_kwh | 31756.0645 | 31758.2227 | +2.1582 | ±31.7561 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | net_electrical_energy_kwh | 37047.6328 | 37046.5859 | -1.0469 | ±37.0476 |
| ET0 2018 DOY 295 / WMS MPC + EMS MPC | net_residual_energy_kwh | 31385.8672 | 31384.9336 | -0.9336 | ±31.3859 |

## Computation time

| ET0 year | Start DOY | Scenario | Controller pairing | Simulation wall time (s) | Simulated days/s | EMS solver build (s) | EMS solver solve (s) | Solver calls | Cache hits/misses | Cache size |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 295 | baseline_85d | WMS RL + EMS RL | 4.05 | 20.9692 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2017 | 295 | baseline_85d | WMS RL + EMS MPC | 1665.37 | 0.0510 | 10.18 | 1495.74 | 12240 | 12096/144 | 144 |
| 2017 | 295 | baseline_85d | WMS MPC + EMS RL | 116.86 | 0.7274 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2017 | 295 | baseline_85d | WMS MPC + EMS MPC | 1776.78 | 0.0478 | 10.63 | 1490.61 | 12240 | 12096/144 | 144 |
| 2017 | 295 | constrained_resources | WMS RL + EMS RL | 4.06 | 20.9165 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2017 | 295 | constrained_resources | WMS RL + EMS MPC | 1527.43 | 0.0556 | 10.69 | 1358.25 | 12240 | 12096/144 | 144 |
| 2017 | 295 | constrained_resources | WMS MPC + EMS RL | 127.88 | 0.6647 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2017 | 295 | constrained_resources | WMS MPC + EMS MPC | 1633.97 | 0.0520 | 11.07 | 1346.98 | 12240 | 12096/144 | 144 |
| 2017 | 295 | stress_test | WMS RL + EMS RL | 4.23 | 20.1177 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2017 | 295 | stress_test | WMS RL + EMS MPC | 1616.29 | 0.0526 | 15.53 | 1378.32 | 12240 | 12096/144 | 144 |
| 2017 | 295 | stress_test | WMS MPC + EMS RL | 182.39 | 0.4660 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2017 | 295 | stress_test | WMS MPC + EMS MPC | 2023.12 | 0.0420 | 16.41 | 1559.88 | 12240 | 12096/144 | 144 |
| 2018 | 295 | baseline_85d | WMS RL + EMS RL | 4.20 | 20.2483 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2018 | 295 | baseline_85d | WMS RL + EMS MPC | 1687.09 | 0.0504 | 10.65 | 1517.14 | 12240 | 12096/144 | 144 |
| 2018 | 295 | baseline_85d | WMS MPC + EMS RL | 120.52 | 0.7053 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2018 | 295 | baseline_85d | WMS MPC + EMS MPC | 1783.93 | 0.0476 | 10.73 | 1496.22 | 12240 | 12096/144 | 144 |
| 2018 | 295 | constrained_resources | WMS RL + EMS RL | 4.23 | 20.1097 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2018 | 295 | constrained_resources | WMS RL + EMS MPC | 1527.48 | 0.0556 | 10.73 | 1356.47 | 12240 | 12096/144 | 144 |
| 2018 | 295 | constrained_resources | WMS MPC + EMS RL | 121.01 | 0.7024 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2018 | 295 | constrained_resources | WMS MPC + EMS MPC | 2260.94 | 0.0376 | 16.25 | 1829.14 | 12240 | 12096/144 | 144 |
| 2018 | 295 | stress_test | WMS RL + EMS RL | 5.36 | 15.8470 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2018 | 295 | stress_test | WMS RL + EMS MPC | 1885.09 | 0.0451 | 15.79 | 1609.50 | 12240 | 12096/144 | 144 |
| 2018 | 295 | stress_test | WMS MPC + EMS RL | 204.60 | 0.4154 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2018 | 295 | stress_test | WMS MPC + EMS MPC | 1975.78 | 0.0430 | 18.38 | 1521.69 | 12240 | 12096/144 | 144 |
| 2019 | 295 | baseline_85d | WMS RL + EMS RL | 4.19 | 20.2992 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2019 | 295 | baseline_85d | WMS RL + EMS MPC | 1668.02 | 0.0510 | 10.67 | 1496.63 | 12240 | 12096/144 | 144 |
| 2019 | 295 | baseline_85d | WMS MPC + EMS RL | 119.97 | 0.7085 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2019 | 295 | baseline_85d | WMS MPC + EMS MPC | 1785.61 | 0.0476 | 10.71 | 1497.13 | 12240 | 12096/144 | 144 |
| 2019 | 295 | constrained_resources | WMS RL + EMS RL | 4.17 | 20.3778 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2019 | 295 | constrained_resources | WMS RL + EMS MPC | 1519.87 | 0.0559 | 10.94 | 1349.02 | 12240 | 12096/144 | 144 |
| 2019 | 295 | constrained_resources | WMS MPC + EMS RL | 121.46 | 0.6998 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2019 | 295 | constrained_resources | WMS MPC + EMS MPC | 2241.68 | 0.0379 | 14.98 | 1814.44 | 12240 | 12096/144 | 144 |
| 2019 | 295 | stress_test | WMS RL + EMS RL | 5.59 | 15.1942 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2019 | 295 | stress_test | WMS RL + EMS MPC | 1891.91 | 0.0449 | 16.63 | 1614.56 | 12240 | 12096/144 | 144 |
| 2019 | 295 | stress_test | WMS MPC + EMS RL | 203.89 | 0.4169 | 0.00 | 0.00 | 0 | 0/0 | 0 |
| 2019 | 295 | stress_test | WMS MPC + EMS MPC | 1979.89 | 0.0429 | 18.13 | 1527.49 | 12240 | 12096/144 | 144 |

Season-specific configurations and daily time series are in JSON files under each ET0-window folder.
Plots: `controller_comparison.png`, `computation_time.png`, and one `*_daily_traces.png` per scenario.
