# Matched 85-day comparison

The parameterized (stashed) code was run for only the baseline-matched potato
scenario, using all four controller pairings. Both runs use seed 42, 2018/day
295, 85 simulation days, the same initial soil and microgrid states, and matching
PV/load and daily ET0 profile hashes. Initial tank volume is 3 m3 (5 m3
capacity); initial battery state is 100 kWh.

| Controller pairing | Baseline delivered water (m3) | Matched delivered water (m3) | Baseline requirement (m3) | Matched requirement (m3) | Baseline tracking error | Matched tracking error |
|---|---:|---:|---:|---:|---:|---:|
| WMS RL + EMS RL | 467.43 | 467.67 | 471.53 | 471.58 | 1.084% | 1.053% |
| WMS RL + EMS MPC | 470.00 | 470.79 | 448.54 | 449.55 | 4.770% | 4.715% |
| WMS MPC + EMS RL | 486.45 | 488.85 | 488.74 | 491.31 | 0.798% | 0.903% |
| WMS MPC + EMS MPC | 495.72 | 500.69 | 473.68 | 478.33 | 4.666% | 4.720% |

Water delivery differs by at most 1.0% and tracking error by at most 0.11
percentage points, so these core water-control outcomes are closely comparable.
The baseline energy column is explicitly an energy-deficit proxy, not measured
grid purchases; the matched run reports `energy_purchased_kwh`. Their values are
close, but should not be treated as strictly equivalent without aligning the
metric definitions.

Yield percentages are also not directly comparable: the baseline reports its
daily Ky/Ks relative-yield proxy, while the parameterized run reports an
ET-stage yield estimate relative to an ideal reference. Neither is measured
harvest mass.

## Reproducibility checks

- PV/load SHA-256: `2bdacbaf41f845abb122e34eaded4e9331dfd4863e0bf1ad5d906a7a7dc25155`
- Daily ET0 SHA-256: `45652f8097176b268e633a67750beef3cdf13946e0a60bda03bbae856cb8f332`
- All four pairings completed for 85 days.

See [baseline results](../current_fixed_85day/summary.csv), the
[matched-run summary](summary.csv), and the [full run details](matched_current_85day.json).

## Pre- vs post-ET0-correction comparison

The table below compares the values in the supplied pre-correction table with
the corrected 85-day baseline. Each metric is shown as
`pre-correction -> corrected (change)`. Percentage changes are in percentage
points (pp).

| WMS policy | EMS policy | Relative yield (%) | Water used (m3) | Energy deficit proxy (kWh) | Tracking error (%) | Inference time (ms) |
|---|---|---:|---:|---:|---:|---:|
| RL | MPC | 100.00 -> 98.81 (-1.19 pp) | 258.63* -> 470.00 (+211.37) | 357.99 -> 379.80 (+21.81) | 4.79 -> 4.77 (-0.02 pp) | 1383.7 -> not recorded |
| RL | RL | 100.00 -> 98.55 (-1.45 pp) | 269.60 -> 467.43 (+197.83) | 464.92 -> 645.98 (+181.06) | 1.78 -> 1.08 (-0.69 pp) | 0.0248 -> not recorded |
| MPC | MPC | 100.00 -> 99.65 (-0.35 pp) | 287.06 -> 495.72 (+208.66) | 345.88 -> 370.20 (+24.32) | 4.68 -> 4.67 (-0.02 pp) | 1383.7 -> not recorded |
| MPC | RL | 100.00 -> 99.86 (-0.14 pp) | 275.13 -> 486.45 (+211.32) | 479.35 -> 656.19 (+176.84) | 1.28 -> 0.80 (-0.48 pp) | 0.0248 -> not recorded |

The corrected values come from the [85-day baseline summary](../../simu_results/wef_ms/summary.csv);
the run configuration and metric definitions are in its
[metadata](../../simu_results/wef_ms/run_metadata.json).

- The supplied table calls its energy column "Energy purchased." The simulator
  does not model grid imports, so the positive values are an energy-deficit
  proxy, not measured purchases. The table uses the proxy label to avoid
  implying otherwise.
- *The supplied table shows 258.63 m3 for WMS RL + EMS MPC, while the archived
  pre-correction [reported metrics](../../old_results/reported_metrics.csv)
  give 285.6338 m3. This table preserves the image value and calculates the
  change from it; using the archived value would make the change +184.36 m3.
- Per-inference time was not logged in the corrected baseline summary, so no
  directly comparable corrected value is available. Simulation or solver
  runtime is not substituted for inference time.
- A 10-minute [constraint audit](../../ewms_85d_capacity_scenarios/constraint_audit/ten_minute/audit_report.md)
  found that reported irrigation exceeded available tank water by 2.399 m3 in
  the WMS RL + EMS RL baseline and 6.209 m3 in WMS MPC + EMS RL. Interpret
  corrected water-use values for those EMS RL cases as reported model outputs,
  not fully supply-feasible delivery.

## Three-scenario comparison

This is the original scenario-suite comparison, before the within-step
water-availability correction. The corrected stress-only rerun is reported
below; baseline and constrained scenarios have not been rerun with the fix.
The following table compares all four controller pairings in the baseline,
constrained-resource, and stress scenarios. It uses the scenario suite's
`legacy_relative_yield_percent` to keep the previous yield metric, and adds
`relative_yield_to_ideal_percent` as a separate comparison against the ideal
reference. Values are rounded to two decimals.

| Scenario | WMS policy | EMS policy | Relative-yield proxy (%) | Yield vs ideal (%) | Water delivered (m3) | Energy deficit proxy (kWh) | Water tracking error (%) | Inference time (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | RL | MPC | 98.81 | 92.04 | 469.90 | 380.20 | 4.73 | Not recorded |
| Baseline | RL | RL | 98.55 | 91.44 | 467.43 | 645.98 | 1.08 | Not recorded |
| Baseline | MPC | MPC | 99.86 | 96.98 | 499.13 | 373.08 | 4.70 | Not recorded |
| Baseline | MPC | RL | 99.86 | 96.35 | 486.45 | 656.19 | 0.80 | Not recorded |
| Constrained | RL | MPC | 99.14 | 92.89 | 473.95 | 2840.22 | 4.98 | Not recorded |
| Constrained | RL | RL | 98.61 | 91.82 | 474.03 | 3272.53 | 0.24 | Not recorded |
| Constrained | MPC | MPC | 99.86 | 96.51 | 491.26 | 2835.14 | 4.97 | Not recorded |
| Constrained | MPC | RL | 100.00 | 98.11 | 503.13 | 3276.44 | 0.21 | Not recorded |
| Stressed | RL | MPC | 98.85 | 92.12 | 478.65 | 5394.65 | 4.99 | Not recorded |
| Stressed | RL | RL | 98.36 | 88.19 | 471.84 | 5820.45 | 0.22 | Not recorded |
| Stressed | MPC | MPC | 99.65 | 96.53 | 500.05 | 5393.66 | 4.99 | Not recorded |
| Stressed | MPC | RL | 99.65 | 96.33 | 498.79 | 5836.17 | 0.20 | Not recorded |

Source: [scenario summary](../../ewms_85d_capacity_scenarios/summary.csv);
scenario settings and metric definitions are in
[results.md](../../ewms_85d_capacity_scenarios/results.md).

- The baseline rows use the scenario suite's cached replay, not the saved
  reference summary used in the preceding table. The replay passed its
  configured validation tolerances but is not bit-for-bit identical; see the
  baseline replay differences in `results.md`.
- The legacy relative-yield proxy and yield-vs-ideal estimate are distinct
  model metrics; neither is measured harvested yield. The simulator does not
  model grid imports, so energy deficit is not measured energy purchased.
- Inference latency was not recorded for this suite. EMS solver time and total
  simulation wall time are different measurements and are not substituted.
- Water delivered is the simulator's cumulative tank outflow. The
  [10-minute audit summary](../../ewms_85d_capacity_scenarios/constraint_audit/ten_minute/audit_summary.csv)
  found irrigation exceeding available tank water in EMS RL cases: 2.399 and
  6.209 m3 in baseline, 14.636 and 23.565 m3 in constrained, and 75.551 and
  80.511 m3 in stressed (WMS RL and WMS MPC, respectively). Treat these water
  totals as reported model outputs, not fully supply-feasible delivery; the
  stressed figures are superseded by the corrected rerun below.

## Water-execution correction: stressed scenario

The stressed scenario was rerun for 85 days with irrigation capped to available
tank water after executed pumping. Each cell shows `original -> corrected`.
Only the stressed scenario was rerun; baseline and constrained results above
remain from the original run.

| Controller pairing | Legacy yield proxy (%) | Yield vs ideal (%) | Water delivered (m3) | Energy deficit proxy (kWh) | Water tracking error (%) | Overdraw intervals | Unaccounted water (m3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| WMS RL + EMS RL | 98.36 -> 98.38 | 88.19 -> 88.23 | 471.84 -> 471.93 | 5820.45 -> 5896.05 | 0.22 -> 0.26 | 321 -> 0 | 75.551 -> 0.000 |
| WMS RL + EMS MPC | 98.85 -> 98.85 | 92.12 -> 92.12 | 478.65 -> 478.65 | 5394.65 -> 5394.65 | 4.99 -> 4.99 | 0 -> 0 | 0.000 -> 0.000 |
| WMS MPC + EMS RL | 99.65 -> 99.77 | 96.33 -> 96.58 | 498.79 -> 499.02 | 5836.17 -> 5909.29 | 0.20 -> 0.33 | 368 -> 0 | 80.511 -> 0.000 |
| WMS MPC + EMS MPC | 99.65 -> 99.65 | 96.53 -> 96.53 | 500.05 -> 500.05 | 5393.66 -> 5393.66 | 4.99 -> 4.99 | 0 -> 0 | 0.000 -> 0.000 |

The [corrected scenario summary](../../ewms_85d_capacity_scenarios_water_limited/summary.csv)
and [stressed constraint audit](../../ewms_85d_capacity_scenarios_water_limited/constraint_audit/ten_minute/audit_report.md)
contain the full results. The audit found zero overdraw intervals and zero
unaccounted irrigation across all four stressed controller pairings; tank and
battery bounds, flow limits, and the drawdown pump interlock also remained
respected.

The small increase in reported seasonal delivery for the EMS RL pairings is
feasible same-step pumping: irrigation can now use water pumped during that
interval, even when the tank starts at its minimum. Their energy-deficit proxy
and yield estimates also changed because the corrected water execution changes
the simulated state trajectory. The EMS MPC pairings had no overdraw before
the fix, so their metrics were unchanged in this deterministic replay.
