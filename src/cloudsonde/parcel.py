"""Parcel theory + daytime-heating scenarios (convective cloud base/top, CAPE/CIN).

A 12Z sounding is a pre-dawn/early-morning profile, so a surface parcel lifted from it says
little about afternoon cumulus. We therefore also lift a *mixed-layer* parcel that has been
heated to a chosen afternoon maximum temperature: the thermal top is where the heated dry
adiabat meets the 12Z profile, and cumulus form if the parcel's LCL lies below that top.
"""
from __future__ import annotations

import numpy as np

from . import thermo as th
from .rules import Rules, smoothstep, logistic


class Env:
    """Environment profile helper with log-p interpolation."""

    def __init__(self, snd):
        self.p = snd.p
        self.z = snd.z
        self.t = snd.t
        self.td = snd.td
        self.z_sfc = float(snd.z[0])
        self.p_sfc = float(snd.p[0])
        self._x = -np.log(self.p)
        ok = np.isfinite(self.td)
        self._x_td = self._x[ok]
        self._td = self.td[ok]

    def on(self, grid):
        x = -np.log(grid)
        t = np.interp(x, self._x, self.t)
        z = np.interp(x, self._x, self.z)
        if len(self._td) >= 2:
            td = np.interp(x, self._x_td, self._td)
            td[x > self._x_td.max()] = np.nan
            td[x < self._x_td.min()] = np.nan
        else:
            td = np.full_like(grid, np.nan)
        return t, td, z

    def z_at_p(self, p):
        return float(np.interp(-np.log(p), self._x, self.z))


def parcel_analysis(env: Env, p0, t0, td0, p_top=100.0, dp=5.0):
    """Lift a parcel and return buoyancy diagnostics and the parcel trace."""
    grid = np.arange(p0, p_top - 1e-9, -dp)
    t_e, td_e, z_e = env.on(grid)
    w_e = np.where(np.isnan(td_e), 0.0, th.mixing_ratio(grid, th.es_water(np.nan_to_num(td_e, nan=-60.0))))
    tp, wp, p_l, t_l = th.lift_parcel(grid, p0, t0, td0)
    b = th.virtual_temp(tp, wp) - th.virtual_temp(t_e, w_e)      # K
    n = len(grid)
    idx = int(np.searchsorted(-grid, -p_l))                       # first level at/above LCL
    out = dict(grid=grid, tp=tp, b=b, p_lcl=p_l, t_lcl=t_l,
               lcl_z=env.z_at_p(p_l) if p_l >= grid[-1] else None,
               lfc_p=None, el_p=None, lfc_z=None, el_z=None, el_t=None,
               cape=0.0, cin=0.0, cu_capable=False)
    if idx >= n:                                                  # LCL above analysis top
        return out
    lfc_i = None
    for i in range(idx, n - 1):
        if b[i] > 0 and b[i + 1] > 0:
            lfc_i = i
            break
    dlnp = np.log(grid[:-1] / grid[1:])
    seg_pos = th.RD * 0.5 * (np.maximum(b[:-1], 0) + np.maximum(b[1:], 0)) * dlnp
    seg_neg = th.RD * 0.5 * (np.minimum(b[:-1], 0) + np.minimum(b[1:], 0)) * dlnp
    if lfc_i is None:
        out["cin"] = float(seg_neg[: int(np.searchsorted(-grid, -500.0))].sum())
        return out
    el_i = n - 1
    for j in range(lfc_i, n):
        if b[j] <= 0:
            el_i = j
            break
    out.update(
        lfc_p=float(grid[lfc_i]), el_p=float(grid[el_i]),
        lfc_z=env.z_at_p(grid[lfc_i]), el_z=env.z_at_p(grid[el_i]),
        el_t=float(t_e[el_i]),
        cape=float(seg_pos[lfc_i:el_i].sum()),
        cin=float(seg_neg[:lfc_i].sum()),
        cu_capable=bool(b[idx] > 0),
    )
    return out


def _thermal_top(env: Env, tmax_c, p0, grid):
    """Pressure where a dry parcel at tmax_c (from the surface) meets the environment."""
    t_e, _, _ = env.on(grid)
    th_env = th.theta_k(t_e, grid)
    th_par = float(th.theta_k(tmax_c, p0))
    above = np.where(th_env[1:] >= th_par)[0]
    i = int(above[0]) + 1 if len(above) else len(grid) - 1
    return i


def scenario(env: Env, tmax_c: float, rules: Rules):
    """Daytime scenario for a given afternoon maximum temperature."""
    p0 = env.p_sfc
    grid = np.arange(p0, 100.0 - 1e-9, -5.0)
    t_e, td_e, z_e = env.on(grid)
    i_th = _thermal_top(env, tmax_c, p0, grid)
    z_th = float(z_e[i_th] - env.z_sfc)
    k = max(i_th + 1, int(round(rules.ml_min_depth_hpa / 5.0)) + 1)
    td_ml_src = td_e[:k]
    if np.isfinite(td_ml_src).sum() == 0:
        w_ml = 0.0
    else:
        w_all = th.mixing_ratio(grid[:k], th.es_water(np.where(np.isfinite(td_ml_src), td_ml_src, -60.0)))
        w_ml = float(np.mean(w_all))
    e_ml = w_ml * p0 / (th.EPS + w_ml)
    td0 = float(min(th.dewpoint_from_e(max(e_ml, 1e-3)), tmax_c))
    pa = parcel_analysis(env, p0, tmax_c, td0)
    lcl_agl = (pa["lcl_z"] - env.z_sfc) if pa["lcl_z"] is not None else None
    res = dict(
        tmax_c=float(tmax_c), thermal_top_agl=z_th, ml_w_gkg=w_ml * 1000.0, ml_td_c=td0,
        lcl_agl=lcl_agl,
        lfc_agl=(pa["lfc_z"] - env.z_sfc) if pa["lfc_z"] is not None else None,
        el_agl=(pa["el_z"] - env.z_sfc) if pa["el_z"] is not None else None,
        el_t=pa["el_t"], cape=pa["cape"], cin=pa["cin"], cu_capable=pa["cu_capable"],
        p_lcl=pa["p_lcl"],
        _trace=(pa["grid"], pa["tp"]),
        cloud=None,
    )
    # --- convective cloud diagnosis -------------------------------------------------
    if lcl_agl is not None:
        delta = z_th - lcl_agl                                   # >0: thermals reach the LCL
        trigger = smoothstep(z_th, rules.thermal_min_m, rules.thermal_min_m + 250.0)
        if pa["lfc_p"] is not None:
            base, top = lcl_agl, res["el_agl"]
            if pa["cu_capable"]:
                pc = logistic(delta / 200.0) * trigger
                frac = float(np.clip(1.2 * max(delta, 0.0) / max(z_th, 1.0) + 0.1, 0.0, 1.0)) * trigger
            else:
                # capped: needs an external trigger to break the cap; use CIN as a proxy
                pc = float(np.clip(1.0 + pa["cin"] / 100.0, 0.0, 1.0)) * 0.5 * trigger
                frac = 0.25 * trigger
            if top - base >= 3000.0 and pa["cu_capable"]:
                frac = max(frac, 0.25 * trigger)               # deep towers are rarely sparse
            res["cloud"] = dict(base_agl=base, top_agl=top, top_t=pa["el_t"], depth=max(top - base, 0.0),
                                prob=float(pc), fraction=float(frac), cover=float(frac * pc),
                                delta=float(delta), capped=not pa["cu_capable"])
        elif delta > 0:
            # thermals poke through the LCL but a thin cap leaves no free-convection level:
            # shallow, inversion-limited cumulus / stratocumulus
            top = lcl_agl + max(delta, 100.0)
            top_t = float(np.interp(top + env.z_sfc, env.z, env.t))
            pc = logistic(delta / 200.0) * trigger
            frac = float(np.clip(1.2 * delta / max(z_th, 1.0) + 0.1, 0.0, 1.0)) * trigger
            res["cloud"] = dict(base_agl=lcl_agl, top_agl=top, top_t=top_t, depth=top - lcl_agl,
                                prob=float(pc), fraction=float(frac), cover=float(frac * pc),
                                delta=float(delta), capped=False)
    if pa["lfc_p"] is None:
        res["cin"] = None                                         # undefined without an LFC
    return res
