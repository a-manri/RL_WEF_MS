# WEF system scenario results

Each scenario covers a 85-day potato season and compares all four controller pairings.
Yield is an ET-stage response estimate relative to an ideal reference with the same crop and
weather but soil restored to field capacity daily; it is not measured harvested mass.
Solar/load data are held fixed; scenario changes cover initial moisture and resource/aquifer settings.

## Scenario settings
- **matched_current_85day** — 85-day baseline-matched potato run using the current experiment's seed, initial states, and resource parameters. Battery: 100 kWh (initial SoC 100 kWh); tank: 5 m³ (initial 3 m³); initial soil moisture by layer: 0.3, 0.193672, 0.193672, 0.193672, 0.193672; aquifer transmissivity: 0.000406 m²/s; ideal ET by crop stage: 113.9, 170.3, 183.8, 5.1 mm.

| Scenario | Controller pairing | ET-based yield vs ideal (%) | Water tracking error (%) | Energy purchased (kWh) | Water delivered (m³) | Final SoC (kWh) |
|---|---|---:|---:|---:|---:|---:|
| matched_current_85day | WMS RL + EMS RL | 91.31 | 1.05 | 647.79 | 467.67 | 43.17 |
| matched_current_85day | WMS RL + EMS MPC | 92.32 | 4.71 | 380.46 | 470.79 | 43.20 |
| matched_current_85day | WMS MPC + EMS RL | 95.48 | 0.90 | 663.86 | 488.85 | 43.19 |
| matched_current_85day | WMS MPC + EMS MPC | 97.21 | 4.72 | 374.00 | 500.69 | 43.19 |

Scenario-specific configurations and daily time series are in the matching JSON files.
Plots: `controller_comparison.png` and one `*_daily_traces.png` per scenario.
