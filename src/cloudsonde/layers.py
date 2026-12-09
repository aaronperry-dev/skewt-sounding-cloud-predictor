"""Detect moist (cloudy) layers in a sounding and classify them by cloud genus.

Method (RH-threshold radiosonde cloud detection, plus stability diagnostics):

1. Interpolate T, Td, wind to a regular grid in height above ground.
2. Compute an *effective* RH: RH over water for T >= -10 C, and RH over ice (rescaled so the
   two agree at -10 C) for colder levels. That way one threshold works for liquid clouds and
   for ice clouds, which saturate with respect to ice, not water.
3. Run-length find layers where effective RH >= ``rh_edge``; merge small gaps.
4. For each layer compute thickness, temperature, in-layer lapse rate vs the moist-adiabatic
   rate, capping inversion above, and mixed-ness of the air below.
5. Turn those into soft weights over genera (rules in ``classify_layer``).

All thresholds live in :class:`cloudsonde.rules.Rules` and are heuristic defaults.
"""
from __future__ import annotations

import numpy as np

from . import thermo as th
from .rules import Rules, smoothstep, logistic

_R10 = float(th.es_water(-10.0) / th.es_ice(-10.0))   # ~1.10


def effective_rh(t, td):
    rhw = th.rh_water(t, td)
    rhi = th.rh_ice(t, td)
    return np.where(t >= -10.0, rhw, rhi / _R10), rhw, rhi


def regular_grid(snd, rules: Rules):
    """Interpolate the sounding to a regular grid of height above ground level."""
    z_agl = snd.z - snd.z[0]
    top = min(rules.top_m, float(z_agl[-1]))
    zg = np.arange(0.0, top + 1e-6, rules.grid_dz_m)
    t = np.interp(zg, z_agl, snd.t)
    lnp = np.interp(zg, z_agl, np.log(snd.p))
    p = np.exp(lnp)
    ok = np.isfinite(snd.td)
    if ok.sum() >= 3:
        td = np.interp(zg, z_agl[ok], snd.td[ok])
        td[(zg > z_agl[ok].max()) | (zg < z_agl[ok].min())] = np.nan
    else:
        td = np.full_like(zg, np.nan)
    okw = np.isfinite(snd.wspd) & np.isfinite(snd.wdir)
    if okw.sum() >= 3:
        u = -snd.wspd[okw] * np.sin(np.radians(snd.wdir[okw]))
        v = -snd.wspd[okw] * np.cos(np.radians(snd.wdir[okw]))
        ug = np.interp(zg, z_agl[okw], u)
        vg = np.interp(zg, z_agl[okw], v)
    else:
        ug = vg = np.full_like(zg, np.nan)
    return dict(z=zg, t=t, td=td, p=p, u=ug, v=vg)


def _smooth(x, n):
    if n <= 1:
        return x
    k = np.ones(n) / n
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
    return out


def _runs(mask):
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    return runs


def detect_layers(g, rules: Rules):
    """Find moist layers on the regular grid ``g``; returns a list of layer dicts."""
    rh_eff, rhw, rhi = effective_rh(g["t"], g["td"])
    rh_s = _smooth(rh_eff, rules.smooth_levels)
    mask = np.isfinite(rh_s) & (rh_s >= rules.rh_edge)
    runs = _runs(mask)
    gap = int(round(rules.merge_gap_m / rules.grid_dz_m))
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    dz = rules.grid_dz_m
    layers = []

    def make(i0, i1, peak, capped):
        seg = rh_s[i0:i1 + 1]
        thick = (i1 - i0) * dz + dz            # inclusive of both end bins
        if thick < rules.min_thickness_m and peak < 97.0:
            return
        base = float(g["z"][i0])
        top = float(g["z"][i1])
        layers.append(dict(
            i0=i0, i1=i1, base_agl=base, top_agl=top + dz / 2 if top > base else base + dz,
            thick=float(thick), t_base=float(g["t"][i0]), t_top=float(g["t"][i1]), t_mid=float(np.nanmean(g["t"][i0:i1 + 1])),
            p_base=float(g["p"][i0]), p_top=float(g["p"][i1]),
            rh_peak=peak, rh_mean=float(np.nanmean(seg)),
            rhw_peak=float(np.nanmax(rhw[i0:i1 + 1])), rhi_peak=float(np.nanmax(rhi[i0:i1 + 1])),
            surface_based=bool(base <= rules.surface_based_m), capped_humid=capped,
        ))

    for i0, i1 in merged:
        seg = rh_s[i0:i1 + 1]
        peak = float(np.nanmax(seg))
        core = np.where(seg >= rules.rh_cloud)[0]
        if len(core):                       # geometry from the saturated core, not the humid fringe
            i0, i1 = i0 + int(core[0]), i0 + int(core[-1])
        make(i0, i1, peak, False)

    # humid maxima under an inversion that never reach rh_edge (see Rules.capped_*)
    look = int(round(600.0 / dz))
    taken = [(a, b) for a, b in merged]
    cands = []
    for k in range(1, len(rh_s) - 1):
        v = rh_s[k]
        if g["z"][k] > rules.capped_max_base_m:
            break
        if not np.isfinite(v) or v < rules.capped_rh_min or v >= rules.rh_edge:
            continue
        if not (v >= rh_s[k - 1] and v >= rh_s[k + 1]):
            continue
        above = rh_s[k + 1:k + 1 + look]
        above = above[np.isfinite(above)]
        if not len(above) or above.min() > v - rules.capped_drop:
            continue
        if np.nanmax(g["t"][k:k + 1 + look]) - g["t"][k] < rules.capped_inv_c:
            continue
        a = k
        while a > 0 and np.isfinite(rh_s[a - 1]) and rh_s[a - 1] >= v - 8.0:
            a -= 1
        b = k
        while b < len(rh_s) - 1 and np.isfinite(rh_s[b + 1]) and rh_s[b + 1] >= v - 8.0:
            b += 1
        cands.append((float(v), a, b))
    for v, a, b in sorted(cands, reverse=True):
        if any(not (b < x0 - gap or a > x1 + gap) for x0, x1 in taken):
            continue
        taken.append((a, b))
        make(a, b, v, True)
    layers.sort(key=lambda L: L["base_agl"])
    # stability diagnostics
    for L in layers:
        i0, i1 = L["i0"], L["i1"]
        dz_km = max((L["top_agl"] - L["base_agl"]) / 1000.0, 0.05)
        L["gamma"] = float((g["t"][i0] - g["t"][i1]) / dz_km)           # K/km, + = cooling with height
        pm = float(np.mean(g["p"][i0:i1 + 1]))
        L["gamma_m"] = th.moist_lapse_rate_k_km(pm, L["t_mid"])
        L["gamma_ratio"] = L["gamma"] / L["gamma_m"] if L["gamma_m"] > 0 else 0.0
        # capping inversion above the layer
        j = min(i1 + int(round(600.0 / dz)), len(g["t"]) - 1)
        if j > i1:
            L["inv_c"] = float(max(np.nanmax(g["t"][i1:j + 1]) - g["t"][i1], 0.0))
        else:
            L["inv_c"] = 0.0
        # sub-cloud mixing
        if L["base_agl"] >= 200.0:
            L["gamma_sub"] = float((g["t"][0] - g["t"][i0]) / (L["base_agl"] / 1000.0))
        else:
            L["gamma_sub"] = None
        mid = (i0 + i1) // 2
        u, v = g["u"][mid], g["v"][mid]
        if np.isfinite(u) and np.isfinite(v):
            L["wind_kt"] = float(np.hypot(u, v))
            L["wind_dir"] = float((np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0)
        else:
            L["wind_kt"] = L["wind_dir"] = None
    return layers, rh_s


def family_of(L, rules: Rules) -> str:
    if L["surface_based"]:
        return "low"
    if L["t_mid"] <= rules.high_temp_c or L["base_agl"] >= rules.high_base_m:
        return "high"
    if L["base_agl"] >= rules.mid_base_m:
        return "mid"
    return "low"


def classify_layer(L, rules: Rules):
    """Soft genus weights (sum to 1) and human-readable reasons for one layer."""
    fam = family_of(L, rules)
    thick, base = L["thick"], L["base_agl"]
    capped_s = smoothstep(L["inv_c"], 0.5, 2.0)
    mixed_s = smoothstep(L["gamma_sub"], 7.0, 9.0) if L["gamma_sub"] is not None else 0.0
    unstable_s = smoothstep(L["gamma_ratio"], 0.85, 1.05)
    rh_txt = f"peak RH {L['rhw_peak']:.0f}% (water)" + (f" / {L['rhi_peak']:.0f}% (ice)" if L["t_mid"] < -5 else "")
    reasons = [f"Moist layer {_km(base)}-{_km(L['top_agl'])} AGL, {thick:,.0f} m thick, mean T {L['t_mid']:.0f} C, {rh_txt}"]
    if L.get("capped_humid"):
        reasons.append(f"Humid layer under a +{L['inv_c']:.1f} C inversion: radiosonde humidity often reads low inside cloud, "
                       f"so this is treated as a probable deck although RH stays below {rules.rh_edge:.0f}%")
    w: dict[str, float] = {}
    if L["surface_based"]:
        w_fog = 1.0 - smoothstep(thick, 150.0, 450.0)
        w_deep = smoothstep(thick, 1800.0, 3000.0)
        w = {"fog": w_fog, "st": (1 - w_fog) * (1 - w_deep), "ns": (1 - w_fog) * w_deep}
        reasons.append("Saturation reaches the ground: " +
                       ("shallow, so fog/mist" if w_fog > 0.5 else "deep enough to be low stratus or a stratus-capped fog"))
    elif fam == "low" or (fam == "mid" and base < 3000.0 and thick >= 2500.0):
        w_ns = smoothstep(thick, 1800.0, 3000.0)
        conv = 0.4 * capped_s + 0.3 * mixed_s + 0.3 * unstable_s
        sc_share = smoothstep(conv, 0.3, 0.7)
        w = {"ns": w_ns, "sc": (1 - w_ns) * sc_share, "st": (1 - w_ns) * (1 - sc_share)}
        if w_ns > 0.5:
            reasons.append(f"Deep saturated layer ({thick/1000:.1f} km): nimbostratus / steady precipitation-type cloud")
        else:
            bits = []
            if L["inv_c"] >= 0.5:
                bits.append(f"capped by a +{L['inv_c']:.1f} C inversion")
            if L["gamma_sub"] is not None and L["gamma_sub"] >= 7.0:
                bits.append(f"well-mixed air below the base ({L['gamma_sub']:.1f} K/km)")
            if L["gamma_ratio"] >= 0.85:
                bits.append("near moist-adiabatic lapse rate inside the layer")
            reasons.append(("Convective-looking (" + "; ".join(bits) + ") → stratocumulus favoured") if sc_share > 0.5
                           else "Stable, stratified moisture with little mixing → stratus favoured")
    elif fam == "mid":
        u = unstable_s
        thick_big = smoothstep(thick, 1500.0, 2500.0)
        w_acc = u * (1 - thick_big) * smoothstep(base, 2200.0, 3500.0)
        w_as = (1 - w_acc) * smoothstep(thick, 500.0, 1500.0)
        w = {"acc": w_acc, "as": w_as, "ac": 1 - w_acc - w_as}
        if w_acc > 0.4:
            reasons.append(f"Mid-level layer is conditionally unstable (lapse {L['gamma']:.1f} vs moist-adiabatic "
                           f"{L['gamma_m']:.1f} K/km): altocumulus castellanus / floccus; can precede afternoon convection")
        elif w_as > 0.5:
            reasons.append("Thick, stable mid-level moisture sheet → altostratus (dim, watery sun)")
        else:
            reasons.append("Thin mid-level moist layer → altocumulus")
    else:  # high
        u = unstable_s
        w_cc = u * (1 - smoothstep(thick, 800.0, 2000.0))
        w_cs = (1 - w_cc) * smoothstep(thick, 700.0, 1800.0)
        w = {"cc": w_cc, "cs": w_cs, "ci": 1 - w_cc - w_cs}
        if L["rhi_peak"] >= 100.0:
            reasons.append(f"Ice-saturated (RHi up to {L['rhi_peak']:.0f}%) at {L['t_mid']:.0f} C: ice cloud")
        if w_cs > 0.5:
            reasons.append("Deep ice-saturated layer → cirrostratus (milky sky, possible halo)")
        elif w_cc > 0.4:
            reasons.append("Unstable high layer → cirrocumulus")
        else:
            reasons.append("Thin ice-saturated layer → cirrus")
    s = sum(w.values())
    w = {k: float(v / s) for k, v in w.items() if v > 1e-3} if s > 0 else {}
    return fam, w, reasons


def layer_probability(L, rules: Rules) -> float:
    if L.get("capped_humid"):
        return logistic((L["rh_peak"] - rules.capped_center) / rules.capped_scale)
    return logistic((L["rh_peak"] - rules.rh_cloud) / rules.logistic_scale)


def layer_cover(L, rules: Rules) -> float:
    """Expected sky-cover fraction from the peak RH (Sundqvist-style) times layer probability."""
    if L.get("capped_humid"):
        return float(np.clip((L["rh_peak"] - rules.capped_cover_floor) / 20.0, 0.0, 1.0) * layer_probability(L, rules))
    rhc = rules.sundqvist_rhc
    c = 1.0 - np.sqrt(max(0.0, (100.0 - L["rh_peak"]) / (100.0 - rhc)))
    return float(np.clip(c, 0.0, 1.0) * layer_probability(L, rules))


def contrail_potential(g, rules: Rules):
    """Ice-supersaturated, contrail-cold air aloft (persistent contrails)."""
    t, td = g["t"], g["td"]
    ok = np.isfinite(td) & (t <= rules.iss_temp_c) & (g["p"] >= 150.0) & (g["p"] <= 450.0)
    if not ok.any():
        return 0.0, None
    rhi = th.rh_ice(t[ok], td[ok])
    z = g["z"][ok]
    k = int(np.argmax(rhi))
    peak = float(rhi[k])
    prob = float(np.clip((peak - 90.0) / 20.0, 0.0, 1.0))
    return prob, dict(z_agl=float(z[k]), rhi=peak, t=float(t[ok][k]))


def _km(m):
    return f"{m/1000:.1f} km"
