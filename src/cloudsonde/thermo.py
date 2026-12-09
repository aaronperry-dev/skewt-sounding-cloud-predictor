"""Atmospheric thermodynamics used by the cloud analysis (numpy only).

Conventions: pressure in hPa, temperature in degC unless a name ends in ``_k``,
mixing ratio in kg/kg, heights in metres.
"""
from __future__ import annotations

import numpy as np

RD = 287.04          # J/kg/K, dry air
CP = 1005.7          # J/kg/K
G = 9.80665          # m/s^2
EPS = 0.62197        # Rd/Rv
KAPPA = RD / CP      # ~0.2854
LV0 = 2.501e6        # J/kg at 0 degC


def es_water(tc):
    """Saturation vapour pressure over liquid water (hPa). Alduchov & Eskridge (1996)."""
    tc = np.asarray(tc, dtype=float)
    return 6.1094 * np.exp(17.625 * tc / (tc + 243.04))


def es_ice(tc):
    """Saturation vapour pressure over ice (hPa). Alduchov & Eskridge (1996)."""
    tc = np.asarray(tc, dtype=float)
    return 6.1121 * np.exp(22.587 * tc / (tc + 273.86))


def rh_water(tc, tdc):
    """Relative humidity (%) with respect to liquid water."""
    return 100.0 * es_water(tdc) / es_water(tc)


def rh_ice(tc, tdc):
    """Relative humidity (%) with respect to ice. ``tdc`` is a dewpoint over liquid."""
    return 100.0 * es_water(tdc) / es_ice(tc)


def mixing_ratio(p_hpa, e_hpa):
    p_hpa = np.asarray(p_hpa, dtype=float)
    e_hpa = np.asarray(e_hpa, dtype=float)
    return EPS * e_hpa / (p_hpa - e_hpa)


def dewpoint_from_e(e_hpa):
    ln = np.log(np.asarray(e_hpa, dtype=float) / 6.1094)
    return 243.04 * ln / (17.625 - ln)


def virtual_temp(tc, w):
    """Virtual temperature (degC) from temperature (degC) and mixing ratio (kg/kg)."""
    tk = np.asarray(tc, dtype=float) + 273.15
    return tk * (1.0 + np.asarray(w) / EPS) / (1.0 + np.asarray(w)) - 273.15


def theta_k(tc, p_hpa):
    """Potential temperature (K)."""
    return (np.asarray(tc, dtype=float) + 273.15) * (1000.0 / np.asarray(p_hpa, dtype=float)) ** KAPPA


def lcl(tc, tdc, p_hpa):
    """Lifting condensation level: returns (pressure hPa, temperature degC). Bolton (1980)."""
    tdc = min(tdc, tc)
    t = tc + 273.15
    td = tdc + 273.15
    if t - td < 1e-6:
        return float(p_hpa), float(tc)
    tl = 1.0 / (1.0 / (td - 56.0) + np.log(t / td) / 800.0) + 56.0
    pl = p_hpa * (tl / t) ** (1.0 / KAPPA)
    return float(pl), float(tl - 273.15)


def _dtdp_moist(p, tc):
    """Pseudo-adiabatic dT/dp (K/hPa, positive) for a saturated parcel."""
    t = tc + 273.15
    es = es_water(tc)
    rs = EPS * es / (p - es)
    lv = LV0 - 2370.0 * tc
    num = RD * t + lv * rs
    den = CP + (lv * lv * rs * EPS) / (RD * t * t)
    return num / (den * p)


def moist_ascent(p_grid, t0_c):
    """Pseudo-adiabatic temperature (degC) on a descending pressure grid.

    ``p_grid[0]`` is the starting level where the parcel is saturated at ``t0_c``.
    """
    p_grid = np.asarray(p_grid, dtype=float)
    out = np.empty_like(p_grid)
    out[0] = t0_c
    for i in range(1, len(p_grid)):
        p0, p1 = p_grid[i - 1], p_grid[i]
        h = p1 - p0
        t = out[i - 1]
        k1 = _dtdp_moist(p0, t)
        k2 = _dtdp_moist(p0 + h / 2, t + h / 2 * k1)
        k3 = _dtdp_moist(p0 + h / 2, t + h / 2 * k2)
        k4 = _dtdp_moist(p1, t + h * k3)
        out[i] = t + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


def moist_lapse_rate_k_km(p_hpa, tc):
    """Moist-adiabatic lapse rate (K/km, positive) at the given pressure and temperature."""
    dtdp = _dtdp_moist(p_hpa, tc)                     # K/hPa
    t = tc + 273.15
    rho = p_hpa * 100.0 / (RD * t)
    dpdz = rho * G / 100.0                            # hPa/m (magnitude)
    return float(dtdp * dpdz * 1000.0)


def lift_parcel(p_grid, p0, t0_c, td0_c):
    """Lift a parcel from ``p0`` over a descending grid starting at ``p0``.

    Returns (T_parcel degC, w_parcel kg/kg, p_lcl, t_lcl).
    """
    p_grid = np.asarray(p_grid, dtype=float)
    td0_c = min(td0_c, t0_c)
    p_l, t_l = lcl(t0_c, td0_c, p0)
    w0 = float(mixing_ratio(p0, es_water(td0_c)))
    dry = p_grid >= p_l
    tp = np.empty_like(p_grid)
    tp[dry] = (t0_c + 273.15) * (p_grid[dry] / p0) ** KAPPA - 273.15
    wp = np.full_like(p_grid, w0)
    if (~dry).any():
        pm = np.concatenate([[p_l], p_grid[~dry]])
        tm = moist_ascent(pm, t_l)[1:]
        tp[~dry] = tm
        wp[~dry] = mixing_ratio(p_grid[~dry], es_water(tm))
    return tp, wp, p_l, t_l


def precipitable_water_mm(p, td):
    """Precipitable water (mm) from dewpoint profile, ignoring levels without humidity."""
    p = np.asarray(p, dtype=float)
    td = np.asarray(td, dtype=float)
    ok = np.isfinite(td) & np.isfinite(p)
    if ok.sum() < 3:
        return None
    pp, tt = p[ok], td[ok]
    w = mixing_ratio(pp, es_water(tt))
    # integrate (1/g) * w dp ; p descending so use abs
    dp = -np.diff(pp) * 100.0
    wm = 0.5 * (w[1:] + w[:-1])
    return float(np.sum(wm * dp) / G)
