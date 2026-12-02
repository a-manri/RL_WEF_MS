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
