"""Species, varieties and supplementary features for each detected layer.

The layer classifier (``layers.py``) decides the cloud *genus*. WMO International Cloud Atlas naming goes
further: a genus can have a *species* (shape/structure: floccus, lenticularis, fibratus ...), any number of
*varieties* (arrangement/transparency: undulatus, radiatus, opacus ...) and *supplementary features or
accessory clouds* (virga, pannus, incus ...). This module scores the ones a sounding can say something about.

What a sounding can and cannot tell you
---------------------------------------
* Wave and billow forms (undulatus, fluctus, lenticularis, uncinus) depend on **wind shear against
  stability**: the bulk Richardson number Ri = N^2 / S^2 over a few hundred metres. Ri below ~1 means the
  shear is strong enough to organise ripples at the layer's edges; below ~0.25 it can roll up into billows.
  N^2 uses the moist-adiabatic lapse rate inside saturated air and the dry one outside it.
* Convective forms (floccus, castellanus, pileus, incus, capillatus) depend on lapse rate, glaciation
  temperature and cape.
* Streaky forms (radiatus, "cloud streets") depend on a deep, steady wind through a capped, mixed boundary layer.
* Opacity varieties (opacus / translucidus) come from layer thickness and expected cover. Gaps (perlucidus, lacunosus)
  cannot be seen in a profile and are not predicted.
* Virga and pannus come from the air below the cloud base and from deeper cloud above.

A radiosonde is one thin line up through the atmosphere, 300-600 m between reported levels in many places,
so every score here is a **heuristic likelihood given that the cloud exists**, capped well below 1. They are
not validated against observations (the satellite check cannot see these forms). Thresholds live in
:class:`cloudsonde.rules.Rules`.
"""
from __future__ import annotations

import numpy as np

from . import thermo as th
from .layers import effective_rh
from .rules import Rules, smoothstep

G = 9.80665
KT = 0.514444            # knots -> m/s
TAGS_REV = 1             # bump when the output shape or rules change enough that archived records should be re-analysed

# id -> (name, kind, WMO abbreviation, genus ids it can attach to). Keep in sync with docs/clouds.json "varieties".
TAGS = {
    # species
    "stratiformis": ("stratiformis", "species", "str", ("sc", "ac", "cc")),
    "nebulosus": ("nebulosus", "species", "neb", ("st", "cs")),
    "floccus": ("floccus", "species", "flo", ("ac", "cc")),
    "lenticularis": ("lenticularis", "species", "len", ("sc", "ac", "cc")),
    "fibratus": ("fibratus", "species", "fib", ("ci", "cs")),
    "uncinus": ("uncinus", "species", "unc", ("ci",)),
    "spissatus": ("spissatus", "species", "spi", ("ci",)),
    "calvus": ("calvus", "species", "cal", ("cb",)),
    "capillatus": ("capillatus", "species", "cap", ("cb",)),
    # varieties
    "undulatus": ("undulatus", "variety", "und", ("st", "sc", "ac", "as", "cc")),
    "radiatus": ("radiatus", "variety", "rad", ("sc", "cu_hum", "cu_med")),
    "opacus": ("opacus", "variety", "opa", ("st", "sc", "ac", "as")),   # the ordinary case: stored as a default tag
    "translucidus": ("translucidus", "variety", "tra", ("st", "sc", "ac", "as")),
    # supplementary features and accessory clouds
    "virga": ("virga", "feature", "vir", ("as", "ac", "acc")),
    "pannus": ("pannus", "feature", "pan", ("st", "sc")),
    "incus": ("incus", "feature", "inc", ("cb",)),
    "pileus": ("pileus", "feature", "pil", ("cg", "cb")),
    "fluctus": ("fluctus", "feature", "flu", ("st", "sc", "ac", "ci")),
}
KIND_ORDER = {"species": 0, "variety": 1, "feature": 2}
DEFAULT_SPECIES = {"st": "nebulosus", "sc": "stratiformis", "ac": "stratiformis", "cc": "stratiformis",
                   "cs": "nebulosus", "ci": "fibratus"}
# layer thickness (m) below which a layer is translucent / above which it is opaque, by genus
OPACITY_IDS = ("opacus", "translucidus")     # shown on cards and in detail, not in headline labels
OPACITY_M = {"st": (150.0, 300.0), "sc": (150.0, 350.0), "ac": (150.0, 400.0), "as": (500.0, 1200.0)}


# ------------------------------------------------------------------ profile diagnostics
def stability_profile(g, rules: Rules):
    """Shear S (1/s), moist-aware N^2 (1/s^2) and Richardson number Ri on the regular height grid.

    Uses a centred difference of +-``rules.shear_half_m`` (a few hundred metres, matching how sparse
    radiosonde levels are). Ri < 0 means locally convectively unstable air.
    """
    z, t, p = g["z"], g["t"], g["p"]
    u, v = g["u"] * KT, g["v"] * KT
    rh_eff, _, _ = effective_rh(t, g["td"])
    n = len(z)
    dz = float(z[1] - z[0]) if n > 1 else 50.0
    k = max(1, int(round(rules.shear_half_m / dz)))
    S = np.full(n, np.nan)
    N2 = np.full(n, np.nan)
    for i in range(k, n - k):
        a, b = i - k, i + k
        h = float(z[b] - z[a])
        if not np.all(np.isfinite([u[a], u[b], v[a], v[b], t[a], t[b]])):
            continue
        S[i] = float(np.hypot(u[b] - u[a], v[b] - v[a]) / h)
        gam = float((t[a] - t[b]) / h)                              # K/m, positive = cooling with height
        tm = 0.5 * float(t[a] + t[b]) + 273.15
        gc = 0.0098
        if np.isfinite(rh_eff[i]) and rh_eff[i] >= rules.rh_edge:   # in cloud: moist-adiabatic reference
            try:
                gc = th.moist_lapse_rate_k_km(float(p[i]), float(t[i])) / 1000.0
            except Exception:
                gc = 0.0098
        N2[i] = G / tm * (gc - gam)
    Ri = N2 / np.maximum(S * S, 1e-8)
    return dict(z=z, S=S, N2=N2, Ri=Ri, rh=rh_eff)


def shear_zone(stab, z0, z1, n2_min=3e-5):
    """Strongest shear-vs-stability spot between z0 and z1 (m AGL) in genuinely *stable* air, or None.

    Moist-neutral cloud interiors (N^2 ~ 0) are skipped: there Ri is ~0 for any shear, but the air is simply
    turbulent, not organised into ripples or billows.
    """
    z = stab["z"]
    m = (z >= z0) & (z <= z1) & np.isfinite(stab["Ri"]) & np.isfinite(stab["S"])
    if not m.any():
        return None
    st = np.where(m & (stab["N2"] >= n2_min))[0]
    out = dict(S_max=float(np.nanmax(stab["S"][m])), unstable_frac=float(np.mean(stab["N2"][m] <= 0.0)), ri=None, S=None, z=None)
    if len(st):
        j = int(st[np.argmin(stab["Ri"][st])])
        out.update(ri=float(stab["Ri"][j]), S=float(stab["S"][j]), z=float(z[j]))
    return out


def wind_stats(g, z0, z1):
    """Mean wind speed (kt) and the direction change (deg) between the bottom and top thirds of a height range."""
    z, u, v = g["z"], g["u"], g["v"]
    m = (z >= z0) & (z <= z1) & np.isfinite(u) & np.isfinite(v)
    if m.sum() < 3:
        return None
    uu, vv = u[m], v[m]
    n = max(1, int(m.sum()) // 3)
    a = np.degrees(np.arctan2(-np.mean(uu[:n]), -np.mean(vv[:n])))
    b = np.degrees(np.arctan2(-np.mean(uu[-n:]), -np.mean(vv[-n:])))
    return dict(spd=float(np.mean(np.hypot(uu, vv))), dir_change=float(abs((a - b + 180.0) % 360.0 - 180.0)))


def _mean_rh(stab, z0, z1):
    z, rh = stab["z"], stab["rh"]
    m = (z >= z0) & (z < z1) & np.isfinite(rh)
    return float(np.mean(rh[m])) if m.any() else None


def _inv_above(g, z_top, depth=600.0):
    """Warming (C) found within ``depth`` metres above height ``z_top``: strength of a capping inversion."""
    z, t = g["z"], g["t"]
    i = int(np.clip(np.searchsorted(z, z_top), 0, len(z) - 1))
    j = int(np.clip(np.searchsorted(z, z_top + depth), 0, len(z) - 1))
    if j <= i:
        return 0.0
    return float(max(np.nanmax(t[i:j + 1]) - t[i], 0.0))


def _km(m):
    return f"{m / 1000:.1f} km"


def _tag(tid, genus, score, why, default=False):
    return dict(id=tid, kind=TAGS[tid][1], genus=genus, score=round(float(np.clip(score, 0.0, 1.0)), 2),
                default=bool(default), why=why)


# ------------------------------------------------------------------ one layer
def diagnose_layer(g, stab, L, w, cover, others, rules: Rules):
    """Tags for one detected layer.

    ``w``: genus weights of the layer; ``cover``: expected cover *given the layer exists* (0-1);
    ``others``: list of (layer, genus weights, probability) for every layer (used for pannus).
    Returns a list of tag dicts, each carrying the genus it attaches to and a score 0-1.
    """
    out = []
    base, top, thick = L["base_agl"], L["top_agl"], L["thick"]
    ratio = L["gamma_ratio"]
    unstable_s = smoothstep(ratio, 0.85, 1.05)
    zone_in = shear_zone(stab, base - 250.0, top + 250.0, rules.n2_min)          # across/around the layer
    zone_if = shear_zone(stab, top - 50.0, top + 450.0, rules.n2_min)            # the cloud-top interface (low layers)
    wind = L.get("wind_kt")
    rh_below = _mean_rh(stab, max(0.0, base - 600.0), base) if base >= 300.0 else None

    for gid, wt in w.items():
        if wt < 0.25:
            continue
        # ---------------------------------------------------------- species (one per genus)
        spec = {}
        if gid in ("ac", "cc"):
            dry = 1.0 - smoothstep(rh_below, 65.0, 85.0) if rh_below is not None else 0.4
            flo = 0.7 * smoothstep(ratio, 0.60, 0.85) * (1.0 - smoothstep(thick, 800.0, 1500.0)) * dry
            if flo > 0.0:
                spec["floccus"] = (flo, f"Weakly unstable layer (lapse {L['gamma']:.1f} vs moist-adiabatic {L['gamma_m']:.1f} K/km), thin, "
                                        + (f"over drier air (mean RH {rh_below:.0f}% below the base)" if rh_below is not None else "base near the ground")
                                        + ": ragged tufts with fall streaks")
        if gid in ("sc", "ac", "cc") and wind is not None:
            len_ = 0.5 * smoothstep(wind, rules.len_wind_lo_kt, rules.len_wind_hi_kt) * (1.0 - smoothstep(ratio, 0.60, 0.85)) \
                * (1.0 - smoothstep(thick, 600.0, 1500.0))
            if len_ > 0.0:
                spec["lenticularis"] = (len_, f"Thin, stable layer in {wind:.0f} kt flow: mountain-wave lens clouds are possible downwind of "
                                              f"high terrain (needs terrain or another strong wave trigger; not detectable from the sounding alone)")
        if gid == "ci":
            S_max = zone_in["S_max"] if zone_in else 0.0
            thin = 1.0 - smoothstep(thick, 600.0, 1500.0)
            unc = 0.7 * smoothstep(S_max, rules.unc_shear_lo, rules.unc_shear_hi) * thin
            if unc > 0.0:
                spec["uncinus"] = (unc, f"Wind shear up to {S_max * 1000:.0f} m/s per km through the ice layer: sheared fall streaks curl into hooks (mares' tails)")
            spi = 0.7 * smoothstep(thick, 1200.0, 2500.0)
            if spi > 0.0:
                spec["spissatus"] = (spi, f"Thick ice layer ({thick / 1000:.1f} km): dense, opaque-looking cirrus, as from thunderstorm anvils or deep ice cloud")
        if gid == "cs" and wind is not None:
            fib = 0.55 * smoothstep(wind, rules.fib_wind_lo_kt, rules.fib_wind_hi_kt)
            if fib > 0.0:
                spec["fibratus"] = (fib, f"Strong flow ({wind:.0f} kt) aloft draws the veil out into fibres")
        dflt = DEFAULT_SPECIES.get(gid)
        if dflt or spec:
            best = max(spec.items(), key=lambda kv: kv[1][0]) if spec else None
            if best and (best[1][0] >= rules.tag_possible or not dflt):          # a specific form that reaches "possible" replaces the default
                out.append(_tag(best[0], gid, best[1][0], best[1][1]))
            elif dflt:
                out.append(_tag(dflt, gid, float(np.clip(1.0 - (best[1][0] if best else 0.0), 0.25, 0.9)),
                                "Default form for this genus when nothing more specific is indicated", default=True))

        # ---------------------------------------------------------- varieties
        low_g = gid in ("st", "sc")
        zone = zone_if if low_g else zone_in
        if gid in TAGS["undulatus"][3] and zone and zone["ri"] is not None and not (low_g and L["surface_based"]):
            rs = 1.0 - smoothstep(zone["ri"], rules.und_ri_lo, rules.und_ri_hi)
            ss = smoothstep(zone["S"], rules.und_shear_lo, rules.und_shear_hi)
            und = rules.und_cap * rules.und_prior.get("as_" if gid == "as" else gid, 0.5) * rs * ss * (1.0 - 0.7 * unstable_s)
            if und > 0.0:
                out.append(_tag("undulatus", gid, und,
                                f"Shear {zone['S'] * 1000:.0f} m/s per km over stable air near {_km(zone['z'])} AGL: Richardson number {zone['ri']:.2f} "
                                f"(waves/ripples are favoured below ~1) with {wind:.0f} kt flow" if wind is not None else
                                f"Shear {zone['S'] * 1000:.0f} m/s per km over stable air near {_km(zone['z'])} AGL: Richardson number {zone['ri']:.2f}"))
        if gid == "sc" and not L["surface_based"]:
            ws = wind_stats(g, 0.0, min(top, 3000.0))
            if ws:
                c = max(smoothstep(L["gamma_sub"], 7.0, 9.0) if L["gamma_sub"] is not None else 0.0, smoothstep(L["inv_c"], 0.5, 2.0))
                rad = 0.65 * smoothstep(ws["spd"], rules.rad_spd_lo_kt, rules.rad_spd_hi_kt) * (1.0 - smoothstep(ws["dir_change"], rules.rad_dir_lo, rules.rad_dir_hi)) * c
                if rad > 0.0:
                    out.append(_tag("radiatus", gid, rad,
                                    f"Steady {ws['spd']:.0f} kt wind (direction changes only {ws['dir_change']:.0f} deg) through a capped, mixed boundary layer: "
                                    f"parallel rolls / cloud streets along the wind"))
        if gid in OPACITY_M:
            tr_m, op_m = OPACITY_M[gid]
            opaque_f = smoothstep(thick, tr_m, op_m)
            ops = {"opacus": opaque_f * smoothstep(cover, 0.60, 0.90),
                   "translucidus": (1.0 - opaque_f) * smoothstep(cover, 0.40, 0.80)}
            oid, osc = max(ops.items(), key=lambda kv: kv[1])
            osc *= 0.7
            if osc > 0.0:
                why = {"opacus": f"Thick ({thick:,.0f} m) and expected to cover most of the sky: masks the sun",
                       "translucidus": f"Thin ({thick:,.0f} m) with high cover: sun or moon shows through"}[oid]
                out.append(_tag(oid, gid, osc, why, default=(oid == "opacus")))      # opacus is the ordinary case: kept for detail only

        # ---------------------------------------------------------- features / accessory clouds
        if gid in TAGS["virga"][3] and rh_below is not None and base >= 1000.0:
            support = smoothstep(thick, 250.0, 1000.0) * (0.4 + 0.6 * smoothstep(-L["t_mid"], 0.0, 10.0))
            vir = 0.7 * support * (1.0 - smoothstep(rh_below, 60.0, 85.0))
            if vir > 0.0:
                out.append(_tag("virga", gid, vir, f"Precipitation-capable layer ({thick:,.0f} m thick, {L['t_mid']:.0f} C) over drier air "
                                                   f"(mean RH {rh_below:.0f}% in the 600 m below the base): streaks that may evaporate before the ground"))
        if gid in TAGS["pannus"][3] and top < 2000.0 and not L["surface_based"]:
            best_p, why = 0.0, ""
            for L2, w2, pl2 in others:
                if L2 is L or L2["base_agl"] < top - 200.0 or L2["base_agl"] - top > 2500.0:
                    continue
                deep = max(w2.get("ns", 0.0), w2.get("as", 0.0) if L2["thick"] >= 1200.0 else 0.0)
                if deep >= 0.4:
                    pp = 0.7 * (1.0 - smoothstep(thick, 300.0, 700.0)) * pl2 * deep
                    if pp > best_p:
                        best_p, why = pp, (f"Thin low cloud ({thick:,.0f} m) beneath a deep layer at {_km(L2['base_agl'])}-{_km(L2['top_agl'])} AGL: "
                                           f"ragged scud forms in the moistened air under precipitating cloud")
            if best_p > 0.0:
                out.append(_tag("pannus", gid, best_p, why))
        if gid in TAGS["fluctus"][3] and zone and zone["ri"] is not None and not (low_g and L["surface_based"]):
            fl = rules.flu_cap * (1.0 - smoothstep(zone["ri"], rules.flu_ri_lo, rules.flu_ri_hi)) * smoothstep(zone["S"], 0.005, 0.010)
            if fl > 0.0:
                out.append(_tag("fluctus", gid, fl, f"Richardson number {zone['ri']:.2f} (< 0.25 allows Kelvin-Helmholtz billows) with shear {zone['S'] * 1000:.0f} m/s per km "
                                                    f"near {_km(zone['z'])} AGL"))
    return [t for t in out if t["score"] >= rules.tag_min or t["default"]]


# ------------------------------------------------------------------ convective cloud (daytime scenarios)
def convective_tags(g, stab, cloud, conv, sc, rules: Rules):
    """Tags for the heated-parcel cloud of one scenario. ``conv``: genus probabilities from ``_conv_genera``."""
    if not cloud or not conv:
        return []
    out = []
    top_t = cloud["top_t"] if cloud.get("top_t") is not None else 0.0
    cape = cloud.get("cape") or 0.0
    z_top = cloud["top_agl"]
    for gid, p in conv.items():
        if p < 0.1:
            continue
        if gid == "cb":
            cap = smoothstep(-top_t, 25.0, 38.0)
            out.append(_tag("capillatus" if cap >= 0.5 else "calvus", gid, max(cap, 1.0 - cap) * 0.9,
                            f"Cloud top near {top_t:.0f} C: " + ("glaciated, so the top turns fibrous" if cap >= 0.5 else "still mostly liquid, so the top stays lumpy")))
            inc = 0.7 * smoothstep(-top_t, 28.0, 40.0) * smoothstep(cape, 150.0, 600.0)
            if inc > 0.0:
                out.append(_tag("incus", gid, inc, f"Top reaches {top_t:.0f} C with CAPE {cape:.0f} J/kg: glaciated tower spreading into an anvil at the stable layer aloft"))
        if gid in ("cg", "cb"):
            zz = g["z"]
            m = (zz >= z_top) & (zz <= z_top + 700.0) & np.isfinite(stab["rh"])
            rh_above = float(np.nanmax(stab["rh"][m])) if m.any() else None
            if rh_above is not None:
                pil = 0.5 * smoothstep(rh_above, 85.0, 96.0)
                if pil > 0.0:
                    out.append(_tag("pileus", gid, pil, f"Near-saturated air (RH {rh_above:.0f}%) within 700 m above the tower top: a rising tower can push a cap cloud over it"))
        if gid in ("cu_hum", "cu_med", "sc"):
            ws = wind_stats(g, 0.0, max(float(sc.get("thermal_top_agl") or 0.0), 300.0))
            if ws:
                c = max(smoothstep(_inv_above(g, float(sc.get("thermal_top_agl") or 0.0)), 0.5, 2.0), 0.5)
                rad = 0.65 * smoothstep(ws["spd"], rules.rad_spd_lo_kt, rules.rad_spd_hi_kt) * (1.0 - smoothstep(ws["dir_change"], rules.rad_dir_lo, rules.rad_dir_hi)) * c
                if rad > 0.0:
                    out.append(_tag("radiatus", gid, rad, f"Steady {ws['spd']:.0f} kt wind (direction changes only {ws['dir_change']:.0f} deg) through the mixed layer: cumulus in streets along the wind"))
    return [t for t in out if t["score"] >= rules.tag_min]


# ------------------------------------------------------------------ labels
def phrase(base_name, tags, genus, rules: Rules):
    """'altostratus undulatus with virga (possibly fluctus)': genus + likely forms + possible forms."""
    mine = [t for t in tags if t["genus"] == genus and not t["default"] and t["id"] not in OPACITY_IDS]
    likely = [t for t in mine if t["score"] >= rules.tag_likely]
    poss = [t for t in mine if rules.tag_possible <= t["score"] < rules.tag_likely]
    core = sorted([t for t in likely if t["kind"] != "feature"], key=lambda t: KIND_ORDER[t["kind"]])
    feats = [t for t in likely if t["kind"] == "feature"]
    s = base_name + "".join(" " + TAGS[t["id"]][0] for t in core)
    if feats:
        s += " with " + " and ".join(TAGS[t["id"]][0] for t in feats)
    if poss:
        s += " (possibly " + ", ".join(TAGS[t["id"]][0] for t in sorted(poss, key=lambda t: -t["score"])) + ")"
    return s
