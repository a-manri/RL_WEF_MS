# Evolution of the WEF crop-season experiments

## Purpose and scope

This document records how the project moved from its original coupled
water-energy-food (WEF) controller experiment to the current configurable,
audited, multi-season experiment suite. It explains the motivation and main
technical choices behind each step, and points to the source files and saved
outputs that support the account.

The current suite is a controlled simulation study, not a field trial. It
compares four water-management-system (WMS) and energy-management-system (EMS)
controller pairings over an 85-day potato season. Resource capacities and
initial conditions are varied in three scenarios, and the same scenario matrix
is repeated for three daily ET₀/precipitation windows. The simulation uses
10-minute microgrid and water-system steps, while crop/soil states advance once
per day.

## Starting point: one coupled experiment

The project began with a WEF simulation that combines crop water demand,
irrigation, pumping, a storage tank, a microgrid, batteries, PV, domestic
electrical loads, and WMS/EMS controllers. The main components are:

- [`ewms_comparison.py`](ewms_comparison.py): an earlier controller-comparison
  entry point.
- [`environments/SimuEnv.py`](environments/SimuEnv.py): coordinates daily crop
  simulation with 10-minute water and energy steps.
- [`environments/Cultivates.py`](environments/Cultivates.py): crop, soil,
  evapotranspiration, and stress calculations.
- [`environments/EnergyWaterMG.py`](environments/EnergyWaterMG.py): tank,
  pumping, drawdown, battery, and microgrid state transitions.
- [`environments/WMS_policies.py`](environments/WMS_policies.py) and
  [`environments/EMS_policies.py`](environments/EMS_policies.py): RL and MPC
  controller implementations.

The comparison uses four pairings: WMS RL + EMS RL, WMS RL + EMS MPC, WMS MPC +
EMS RL, and WMS MPC + EMS MPC. The original code and archived outputs remain
useful historical references, but several metrics and physical-accounting
assumptions needed to be clarified before interpreting scenario comparisons.

## Development steps

### 1. Clarified the crop-season and yield metrics

**Why:** Early results showed yield percentages clustered close to 100%, which
made controller differences difficult to interpret. Investigation found that
the reported legacy relative-yield value was a daily proxy based on crop
response coefficients, rather than a direct estimate of harvested mass. It
also did not provide a transparent comparison with an ideal, unstressed crop.

**What changed:** The experiment reporting was expanded to distinguish:

- the pre-existing legacy relative-yield proxy; and
- an ET-stage yield estimate compared with an ideal crop reference.

For the second metric, actual crop evapotranspiration is summed by crop-growth
stage, compared with stage ET from a reference simulation, and translated
through the crop's stage-specific response factors. The reference uses the same
crop and weather, but restores soil moisture to field capacity before each
active crop day. This is a modeled counterfactual, not a measured yield or
harvest mass.

For each stage, the implementation first calculates
`ET_ratio = min(actual_stage_ET / ideal_stage_ET, 1)`, then
`stage_yield_factor = 1 - Ky_stage * (1 - ET_ratio)`. The ET-stage yield
estimate is the product of those stage factors, expressed as a percentage.
The water-tracking error is a different metric: for each day with nonzero
water requirement it calculates the absolute delivery/requirement difference
as a fraction of that day's requirement, then averages those daily errors.

**Important discovery and correction:** The investigation exposed an ET₀
handoff defect in the crop model: weather updates supplied ET₀, but the crop
could retain its initial zero ET₀ value. The crop model's climate-data handling
was corrected so valid ET₀ is accepted (or estimated from complete weather
inputs when needed), and the simulation records actual/potential ET and crop
age for the stage-based calculation. Results from before this correction
should not be treated as numerically interchangeable with results after it.

### 2. Established and preserved a reproducible 85-day baseline

**Why:** A meaningful resource-scenario comparison needs a fixed reference.
Previously generated runs also needed to remain available rather than being
silently overwritten by new experiments.

**What changed:** The experiment adopted the saved 85-day potato run as its
canonical baseline: seed 42, year 2018, start DOY 295, 1000 m² field, and
matched crop, soil, microgrid profiles, and initial resource states. Historical
outputs were kept in separate folders. Baseline profile and initial-state
fingerprints, as well as metric comparisons, were added to the newer runner.

The 85-day length is deliberate and remains fixed. It is not replaced by a
full 115-day crop-profile duration in the current comparison suite.

**Replay caveat:** A rerun of the canonical case is not guaranteed to be
bit-for-bit identical to the saved historical run. The report therefore
records metric-specific tolerances and observed deltas rather than treating
small replay differences as proof of exact equivalence.

### 3. Introduced dataclass-based experiment configuration

**Why:** Initial conditions and resource values were previously distributed
across simulator and controller setup code. That made it easy for a scenario
to change one capacity but accidentally leave a mismatched initial state or
operating limit elsewhere.

**What changed:** [`experiment_config.py`](experiment_config.py) defines
structured configurations for:

- experiment timing, year, seed, and field area;
- crop profile, planting day, and initial soil moisture;
- battery capacity, minimum state of charge, power limit, efficiencies, and
  initial state of charge;
- tank capacity, minimum level, initial volume/height, and flow limits;
- aquifer transmissivity, storage coefficient, and well radius; and
- PV/load profile data or profile paths.

The simulator and scenario runner consume these values. The current design
keeps a single crop assumption, but puts crop-specific values behind a
configuration object so additional crop profiles can be introduced later
without scattering new switches throughout the runner.

### 4. Built a repeatable resource-scenario runner

**Why:** The one-off experiment needed to become a controlled comparison of
resource availability under identical controller choices.

**What changed:** [`run_ewms_new_tests.py`](run_ewms_new_tests.py) builds three
scenarios from a common baseline configuration and runs all four WMS/EMS
pairings:

| Scenario | Battery capacity / initial SoC | Tank capacity / initial volume | Initial soil moisture by layer |
|---|---:|---:|---|
| `baseline_85d` | 100 / 100 kWh | 5 / 3 m³ | 0.300, 0.193672, 0.193672, 0.193672, 0.193672 |
| `constrained_resources` | 70 / 70 kWh | 3.5 / 2.1 m³ | 0.249, 0.18, 0.18, 0.18, 0.18 |
| `stress_test` | 40 / 40 kWh | 2 / 1.2 m³ | 0.198, 0.18, 0.18, 0.18, 0.18 |

Other operating limits and baseline aquifer/crop/profile assumptions are kept
constant so that the scenario changes principally represent reduced battery
and tank capacity and lower starting soil water. For example, the tank minimum
remains 1 m³, pump and irrigation flow limits remain 1 L/s, and battery
minimum SoC remains 20 kWh.

Each result includes metrics and daily traces. The runner also records
controller timing and MPC solver/cache statistics, and supports checkpoint
resume because MPC pairings are much more expensive than RL pairings. Results
are written to distinct output folders to keep old and new experiments
separate.

### 5. Added full-resolution trajectories and constraint-audit tooling

**Why:** Daily totals can hide short intervals where an action exceeds a tank,
flow, battery, or drawdown limit. The simulator already operates at 10-minute
resolution, so preserving that data makes the experiment inspectable and
auditable.

**What changed:** The run output now includes per-scenario/per-controller
10-minute trajectory CSVs with observed state, disturbances, commanded and
executed flows, battery and pump quantities, water balance, drawdown, energy
residuals, and grid imports. The soil/crop model still advances daily; soil
moisture written to 10-minute rows is therefore the daily value held across
that day's intervals, not a new soil calculation every ten minutes. Metadata
documents this resolution distinction.

The audit script and plots summarize violations and request-versus-execution
curtailment. This changed the workflow from looking only at seasonal totals to
checking the physical balance step by step. An early audit of the uncorrected
scenario results found irrigation exceeding available tank water in 1,089
10-minute intervals across six EMS-RL cases, representing 202.871 m³ of
unsupported irrigation. Those findings motivated the next simulator change.

### 6. Corrected tank-water availability and irrigation accounting

**Why:** The audit found intervals where EMS-RL requested irrigation that
exceeded water actually available in the tank. The tank state was clipped to
its minimum, but the full commanded irrigation was still counted as delivered
and supplied to the crop. That credited water that had not come from the tank
or the well.

**What changed:** Each 10-minute interval now computes the water available for
irrigation from tank volume above its minimum plus water pumped and executed
during that same interval. Executed irrigation is capped to that availability.
The capped value—not the original request—is used for tank dynamics,
cumulative delivered water, and crop water input. Requested-versus-executed
irrigation curtailment is recorded for diagnosis.

The effective availability calculation is:

```text
available water = max(tank start - tank minimum + executed pumping volume, 0)
executed irrigation = min(requested irrigation, available water)
```

Same-interval pumping can therefore support irrigation, but unavailable water
is never counted as delivered. The stressed-case rerun closed the tank balance
to numerical tolerance and removed unsupported irrigation delivery. The
correction also changes subsequent controller observations, so season totals
can change through closed-loop behavior; a corrected delivered-water total is
not expected to be a simple subtraction from the old reported total.

### 7. Added a hard simulator-side drawdown limit and curtailment records

**Why:** The earlier simulator interlock only stopped pumping when drawdown was
already beyond the limit at the beginning of a step. A large pump command
could still push drawdown past 1 m during that step.

**What changed:** Before executing pump flow, the simulator predicts the
resulting Theis drawdown for the interval. If the requested flow would exceed
the 1 m limit, pump flow is scaled down to keep the predicted drawdown at or
just below the threshold. If the system starts a step already over the
threshold, pumping is disabled. The curtailed pump flow is logged.

The MPC also constrains its *predicted* drawdown state to ±1 m, but it uses a
simplified linear recurrence rather than the simulator's Theis calculation.
The simulator-side limit is the final execution safeguard. This difference
between controller prediction and plant execution remains important when
interpreting why a controller command may be curtailed.

### 8. Replaced the energy-deficit-only interpretation with explicit grid imports

**Why:** The project assumes the grid supplies any electrical shortfall, but
the old reporting mainly exposed a battery-manager energy residual. That
residual was useful as a diagnostic, but was not an explicit system-bus
purchase calculation.

**What changed:** After actual battery dispatch is determined, the simulator
calculates the positive bus-side remainder:

```text
grid import power = max(domestic load + pump load + battery bus power - PV, 0)
grid import energy = grid import power × interval duration
```

Grid imports are recorded per 10-minute step, accumulated over each day and
season, and exported in trajectories and summaries. The battery-manager
deficit proxy is retained separately so it is not confused with the explicit
grid-import metric. The battery dispatch accounting was also corrected to
return the actual battery power after SoC limits, which is needed for the bus
balance.

The grid is unlimited in these experiments: no import cap, outage, or tariff
is modeled. Thus grid support does not curtail a pump command for lack of
electricity; imports quantify the grid energy required under that assumption.

### 9. Added multiple matched ET₀ and precipitation seasons

**Why:** Resource and controller results from one weather window do not show
how performance changes under different environmental demand and rainfall.
The user chose to compare both ET₀ and the precipitation from each selected
weather year, rather than varying ET₀ while keeping unrelated rainfall fixed.

**What changed:** The runner accepts multiple `YEAR:START_DOY` windows through
`--et0-seasons`, validates that a full 85-day climate sequence exists, and
uses the same selected climate sequence across all three resource scenarios.
Season results are saved in year/day-specific folders, with a consolidated
summary at the experiment output root. Climate fingerprints and run metadata
make the selection explicit. The daily climate source is
[`environments/Data/WMS/extracted_data.csv`](environments/Data/WMS/extracted_data.csv),
which provides ET₀ and precipitation by year and day of year.

The MPC forecast/history window was updated to wrap cyclically over day 365 to
day 1. This was needed for the 2019 window, because the climate dataset ends
with 2019 and has no 2020 continuation. The simulation's 85-day sequence wraps
within that selected year's 365-day climatology; it does not fetch weather
from 2020.

### 10. Completed the current three-season matrix

The final selected windows are 2017:295, 2018:295, and 2019:295. Each has three
resource scenarios and four controller pairings:

```text
3 climate windows × 3 resource scenarios × 4 controller pairings = 36 runs
```

All 36 pairings completed. The machine-readable summary contains 36 rows.
Results include both yield measures, water tracking and delivery, energy
deficit proxy, explicit grid imports, battery/tank outcomes, maximum drawdown,
and timing/solver statistics.

The full report, summary, plots, JSON checkpoints, 10-minute trajectories, and
metadata are under
[`ewms_85d_et0_2017_2019/`](ewms_85d_et0_2017_2019/). The principal files are:

- [`results.md`](ewms_85d_et0_2017_2019/results.md): scenario settings,
  result tables, replay diagnostics, and computation time.
- [`summary.csv`](ewms_85d_et0_2017_2019/summary.csv): one row per controller
  pairing and scenario/weather window.
- [`suite_metadata.json`](ewms_85d_et0_2017_2019/suite_metadata.json):
  selected seasons and completed run identifiers.
- [`trajectory_metadata.json`](ewms_85d_et0_2017_2019/trajectory_metadata.json):
  trajectory column and resolution notes.
- Per-season folders, for example
  [`et0_2018_doy295/`](ewms_85d_et0_2017_2019/et0_2018_doy295/), contain
  scenario JSON and `ten_minute_trajectories/`.

The definitive combined summary was regenerated after all season runs had
completed. The focused seasonal tests and the `tests/` suite were run; the
latest recorded test run passed 22 tests plus 4 subtests.

## How to reproduce or extend the current experiment

From the repository root, the current result matrix can be regenerated or
resumed with:

```powershell
uv run python -B run_ewms_new_tests.py `
  --et0-seasons 2017:295 2018:295 2019:295 `
  --resume `
  --output-dir ewms_85d_et0_2017_2019
```

To try a different window, provide other supported `YEAR:START_DOY` values.
The runner still uses the 85-day horizon and applies the same weather window
to all resource scenarios for that season. Use a new output directory when
you want to preserve an earlier result set.

The main implementation points are `build_scenarios`,
`run_ideal_reference`, `run_scenario`, and `write_summary` in
[`run_ewms_new_tests.py`](run_ewms_new_tests.py); climate-window selection and
MPC wrap logic in [`environments/WMS_policies.py`](environments/WMS_policies.py);
and physical interval execution in
[`environments/EnergyWaterMG.py`](environments/EnergyWaterMG.py).

## Interpretation limits and remaining caveats

1. **This is one seed and one crop.** The current comparison uses seed 42 and
   potato. It is not a statistical study over random seeds or crop varieties.
2. **Yield is simulated, not harvested.** The ET-stage metric is a model
   estimate relative to an idealized reference, and the legacy relative-yield
   proxy is a different quantity. Neither is measured crop yield.
3. **The ideal reference is deliberately unconstrained.** It restores soil
   moisture to field capacity before active crop days and does not model the
   tank, pumping, battery, or grid limits. It is a biological/weather reference,
   not a feasible WEF operating policy.
4. **2018 baseline replay has documented differences.** A replay of the
   canonical reference includes some metric differences outside the configured
   tolerance, including water delivery/requirement and some tracking/energy
   metrics. They are reported rather than hidden or used to abort the batch.
   The saved historical baseline and the replay should not be described as
   bit-for-bit equivalent.
5. **The grid is unlimited.** Imports are measured at the bus, but grid
   capacity, tariffs, outages, and emissions are not modeled.
6. **Aquifer inventory is not finite.** Drawdown is modeled and pump flow is
   limited by the drawdown rule, but there is no finite groundwater-volume
   depletion state.
7. **The MPC and simulator aquifer models differ.** MPC uses a simplified
   linear prediction; simulator execution uses a Theis-based drawdown model
   and may scale the proposed flow.
8. **Soil state is daily.** Soil moisture repeated in 10-minute trajectories
   is a held daily state, not sub-daily soil dynamics.
9. **The season wrap is a modeling convention.** For the 2019 run, the selected
   year's 365-day climate sequence wraps to day 1 because no 2020 climate data
   is available. It should be understood as a cyclic climate-window
   construction, not a literal continuous 2019–2020 observation record.

These caveats define the current model boundary and should accompany future
tables or plots when their metrics are interpreted or compared.
