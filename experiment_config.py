from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BatteryConfig:
    capacity_kwh: float = 100.0
    minimum_soc_kwh: float = 20.0
    maximum_power_kw: float = 100.0
    charging_efficiency: float = 0.85
    discharging_efficiency: float = 1.15
    initial_soc_kwh: float = 100.0


@dataclass(frozen=True)
class TankConfig:
    capacity_m3: float = 5.0
    minimum_m3: float = 1.0
    initial_m3: float = 3.0
    initial_height_m: float = 50.0
    maximum_pump_flow_ls: float = 1.0
    maximum_irrigation_flow_ls: float = 1.0


@dataclass(frozen=True)
class AquiferConfig:
    transmissivity_m2_s: float = 35.1062 / (24 * 60 * 60)
    storage_coefficient: float = 0.19
    well_radius_m: float = 0.1270


@dataclass(frozen=True)
class SoilInitialConfig:
    volumetric_water_content: float | tuple[float, ...] | np.ndarray | None = None


@dataclass(frozen=True)
class CropConfig:
    profile: dict[str, Any] = field(default_factory=dict)
    initial_soil_moisture: float | tuple[float, ...] | np.ndarray | None = None
    plantation_day: int | None = None


@dataclass(frozen=True)
class MicrogridProfileConfig:
    pv_profile_10min_kw: np.ndarray | None = None
    load_profile_10min_kw: np.ndarray | None = None
    pv_profile_path: str | None = None
    load_profile_path: str | None = None
    profile_mix_fraction: float = 0.2


@dataclass(frozen=True)
class ExperimentConfig:
    year: int = 2018
    seed: int = 42
    initial_day_of_year: int = 295
    total_days: int = 85
    field_area_m2: float = 1000.0
    crop: CropConfig = field(default_factory=CropConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    tank: TankConfig = field(default_factory=TankConfig)
    aquifer: AquiferConfig = field(default_factory=AquiferConfig)
    microgrid_profiles: MicrogridProfileConfig = field(default_factory=MicrogridProfileConfig)
