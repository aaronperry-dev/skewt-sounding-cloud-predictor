"""Tunable thresholds and small helpers for the cloud-type heuristics.

Everything here is a *heuristic default*, not a validated forecast scheme. They are
collected in one place so they can be tuned against observations (e.g. ASOS/ceilometer
sky cover or webcam checks) without touching the logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def smoothstep(x, a, b):
    """0 below a, 1 above b, smooth in between."""
    if b == a:
        return 1.0 if x >= b else 0.0
    t = float(np.clip((x - a) / (b - a), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def logistic(x):
    return float(1.0 / (1.0 + np.exp(-x)))


# Cloud genera/species the dashboard can predict. Keep in sync with docs/clouds.json.
GENERA = [
    "fog", "st", "sc", "ns", "as", "ac", "acc", "ci", "cs", "cc",
    "cu_hum", "cu_med", "cg", "cb", "contrail",
]

# Fraction of a *layer cloud* assumed to persist from the 12Z snapshot to the afternoon.
# (The sounding is a snapshot; fronts and advection are not captured.)
PERSISTENCE = {
    "fog": 0.10, "st": 0.60, "sc": 0.70, "ns": 0.85, "as": 0.85, "ac": 0.80,
    "acc": 0.80, "ci": 0.90, "cs": 0.90, "cc": 0.85, "contrail": 0.90,
}


@dataclass(frozen=True)
class Rules:
    grid_dz_m: float = 50.0            # vertical grid for layer detection
    top_m: float = 18000.0             # highest height AGL examined
    rh_cloud: float = 90.0             # "effective" RH (see layers.py) for a likely-cloudy level
    rh_edge: float = 85.0              # effective RH that defines layer base/top
    logistic_scale: float = 3.0        # RH points per logistic e-fold for layer probability
    merge_gap_m: float = 150.0         # merge moist runs separated by <= this
    min_thickness_m: float = 100.0     # discard thinner layers (unless nearly saturated)
    sundqvist_rhc: float = 75.0        # critical RH for the cloud-cover estimate
    smooth_levels: int = 3             # running-mean width (grid levels) applied to RH
    surface_based_m: float = 60.0      # layer base below this counts as surface-based
    high_temp_c: float = -35.0         # layer mid-temperature colder than this => ice/"cirro" family
    mid_base_m: float = 2000.0         # base height separating low and mid families
    high_base_m: float = 6000.0        # base height above which a layer is "high"
    ml_min_depth_hpa: float = 25.0     # minimum mixed-layer depth for moisture averaging
    thermal_min_m: float = 150.0       # thermals shallower than this do not make clouds
    # Inversion-capped humid layers: radiosonde humidity often reads 5-20 points low inside cloud, so a humid
    # local maximum just under an inversion is treated as a likely deck even though it stays below rh_edge.
    capped_rh_min: float = 72.0        # smoothed effective RH of the local maximum must reach this (set > 100 to disable)
    capped_drop: float = 15.0          # ...and RH must fall by this much within 600 m above it
    capped_inv_c: float = 1.0          # ...under an inversion at least this strong (C within 600 m above)
    capped_center: float = 83.0        # layer probability is 50% at this peak RH
    capped_scale: float = 4.0          # RH points per logistic e-fold
    capped_cover_floor: float = 65.0   # cover = (peak - floor) / 20, times probability
    capped_max_base_m: float = 5000.0  # only look below this height AGL
    n_scenarios: int = 31              # daytime-heating scenarios: +0 ... +30 F
    iss_temp_c: float = -38.0          # contrail-capable temperature
    persistence: dict = field(default_factory=lambda: dict(PERSISTENCE))


DEFAULT_RULES = Rules()
