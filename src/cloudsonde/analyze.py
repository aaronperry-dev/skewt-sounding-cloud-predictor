"""Top-level analysis: sounding -> JSON-ready dict for the dashboard."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from . import thermo as th
from .layers import (classify_layer, contrail_potential, detect_layers, layer_cover,
                     layer_probability, regular_grid, effective_rh)
from .parcel import Env, parcel_analysis, scenario
from .parse import Sounding
from .rules import DEFAULT_RULES, GENERA, Rules, smoothstep
from . import varieties as vr
from . import verify

SCHEMA_VERSION = 1

NAMES = {
    "fog": "fog", "st": "stratus", "sc": "stratocumulus", "ns": "nimbostratus",
    "as": "altostratus", "ac": "altocumulus", "acc": "altocumulus castellanus",
    "ci": "cirrus", "cs": "cirrostratus", "cc": "cirrocumulus",
    "cu_hum": "fair-weather cumulus", "cu_med": "cumulus mediocris",
    "cg": "towering cumulus", "cb": "cumulonimbus", "contrail": "persistent contrails",
}


# ------------------------------------------------------------------ helpers
def jsonable(o):
    """Recursively convert numpy types / NaN to JSON-safe python values."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _r(x, nd=1):
    if x is None:
        return None
    x = float(x)
    return None if (math.isnan(x) or math.isinf(x)) else round(x, nd)


def sky_label(cover: float) -> str:
    if cover < 0.10:
        return "Clear"
    if cover < 0.35:
        return "Mostly clear (few/scattered)"
    if cover < 0.60:
        return "Partly cloudy (scattered)"
    if cover < 0.85:
        return "Mostly cloudy (broken)"
    return "Overcast"


def _union(ps):
    out = 1.0
    for p in ps:
        out *= (1.0 - float(np.clip(p, 0.0, 1.0)))
    return 1.0 - out


def _fmt_alt(m):
    return f"{m/1000:.1f} km"


def _alt_range(b, t):
    return f"{b/1000:.1f}-{t/1000:.1f} km" if t - b >= 100 else f"{b/1000:.1f} km"


def estimate_tmax_c(snd: Sounding) -> float:
    """Crude fallback afternoon max: 850 hPa air mixed dry-adiabatically to the surface."""
    t850 = float(np.interp(-math.log(850.0), -np.log(snd.p), snd.t))
    mix = (t850 + 273.15) * (snd.p[0] / 850.0) ** th.KAPPA - 273.15
    return float(min(max(mix, snd.t[0] + 1.0), snd.t[0] + 10.0))


# ------------------------------------------------------------------ pieces
def _indices(snd: Sounding, env: Env, g, sfc_pa):
    p, t, td, z = snd.p, snd.t, snd.td, snd.z
    z_agl = z - z[0]
    idx = {}
    idx["sfc_p"] = _r(p[0])
    idx["sfc_t"] = _r(t[0])
    idx["sfc_td"] = _r(td[0]) if np.isfinite(td[0]) else None
    if np.isfinite(td[0]):
        idx["sfc_rh"] = _r(th.rh_water(t[0], td[0]), 0)
        idx["sfc_spread"] = _r(t[0] - td[0])
    # freezing level
    if t[0] <= 0:
        idx["freezing_level_agl"] = 0.0
    else:
        below = np.where(t <= 0)[0]
        if len(below):
            j = int(below[0])
            idx["freezing_level_agl"] = _r(float(np.interp(0.0, [t[j], t[j - 1]], [z_agl[j], z_agl[j - 1]])), 0)
        else:
            idx["freezing_level_agl"] = None
    idx["pwat_mm"] = _r(th.precipitable_water_mm(p, td), 1)
    # 700-500 hPa lapse rate
    try:
        t7, z7 = np.interp(-math.log(700.0), -np.log(p), t), np.interp(-math.log(700.0), -np.log(p), z)
        t5, z5 = np.interp(-math.log(500.0), -np.log(p), t), np.interp(-math.log(500.0), -np.log(p), z)
        idx["lapse_700_500"] = _r((t7 - t5) / ((z5 - z7) / 1000.0), 1)
    except Exception:  # sounding too short
        idx["lapse_700_500"] = None
    ok = np.isfinite(td)
    idx["rh_top_hpa"] = _r(p[ok].min(), 0) if ok.any() else None
    idx["sfc_parcel"] = dict(
        lcl_agl=_r((sfc_pa["lcl_z"] - z[0]) if sfc_pa["lcl_z"] is not None else None, 0),
        lfc_agl=_r((sfc_pa["lfc_z"] - z[0]) if sfc_pa["lfc_z"] is not None else None, 0),
        el_agl=_r((sfc_pa["el_z"] - z[0]) if sfc_pa["el_z"] is not None else None, 0),
        cape=_r(sfc_pa["cape"], 0), cin=_r(sfc_pa["cin"], 0) if sfc_pa["lfc_p"] is not None else None,
    )
    return idx


def _conv_genera(cloud, rules: Rules):
    """Convective-cloud genus probabilities and altitudes from a scenario cloud diagnosis."""
    if not cloud or cloud["prob"] <= 0.01:
        return {}
    pc, depth, frac = cloud["prob"], cloud["depth"], cloud["fraction"]
    top_t = cloud["top_t"] if cloud["top_t"] is not None else 0.0
    cape = cloud.get("cape", 0.0)
    w_hum = 1.0 - smoothstep(depth, 400.0, 900.0)
    big = smoothstep(depth, 2000.0, 3000.0)
    w_med = smoothstep(depth, 400.0, 900.0) * (1.0 - big)
    w_cb = big * smoothstep(-top_t, 15.0, 25.0) * smoothstep(cape, 50.0, 150.0)
    w_cg = big - w_cb
    sc_share = smoothstep(frac, 0.55, 0.80) * (1.0 - smoothstep(depth, 1000.0, 1800.0))
    out = {
        "sc": pc * sc_share,
        "cu_hum": pc * (1 - sc_share) * w_hum,
        "cu_med": pc * (1 - sc_share) * w_med,
        "cg": pc * (1 - sc_share) * w_cg,
        "cb": pc * (1 - sc_share) * w_cb,
    }
    return {k: v for k, v in out.items() if v > 0.01}


def _headline(items, cover, prefix):
    """items: list of (genus, prob, base, top, label); label is the genus plus any likely species/varieties."""
    shown = [i for i in items if i[1] >= 0.35 and i[0] != "contrail"]
    shown.sort(key=lambda i: i[2])
    if not shown:
        return f"{prefix}{sky_label(cover).lower()}; no significant cloud layers expected."
    parts = [("possible " if p < 0.6 else "") + f"{lab or NAMES[g]} {_alt_range(b, t)} AGL" for g, p, b, t, lab in shown[:4]]
    return f"{prefix}{sky_label(cover).lower()} - " + "; ".join(parts) + "."


# ------------------------------------------------------------------ main
def analyze(snd: Sounding, station_meta: dict | None = None, tmax_c: float | None = None,
            tmax_source: str | None = None, rules: Rules = DEFAULT_RULES, synthetic: bool = False,
            obs: dict | None = None) -> dict:
    station_meta = station_meta or {}
    env = Env(snd)
    g = regular_grid(snd, rules)
    layers_raw, rh_s = detect_layers(g, rules)

    # ---- observed (12Z) layers
    layer_out = []
    by_genus_layers: dict[str, list] = {gid: [] for gid in GENERA}
    layer_reasons: dict[str, list] = {gid: [] for gid in GENERA}     # one-line conclusions (cards)
    layer_detail: dict[str, list] = {gid: [] for gid in GENERA}      # full reasoning (detail dialog)
    layer_alts: dict[str, tuple] = {}
    cls = []                                   # (raw layer, genus weights, probability, conditional cover) for the tag pass
    for L in layers_raw:
        fam, w, reasons = classify_layer(L, rules)
        pl = layer_probability(L, rules)
        cov = layer_cover(L, rules)
        cls.append((L, w, pl, min(1.0, cov / pl) if pl > 0.05 else 0.0))
        pers = sum(w.get(k, 0.0) * rules.persistence.get(k, 0.8) for k in w)
        for gid, wt in w.items():
            by_genus_layers[gid].append((pl * wt, L))
            if wt >= 0.25:
                layer_reasons[gid].append(f"{_alt_range(L['base_agl'], L['top_agl'])}: {reasons[-1]}")
                layer_detail[gid].extend(reasons)
            best = layer_alts.get(gid)
            if best is None or pl * wt > best[0]:
                layer_alts[gid] = (pl * wt, L["base_agl"], L["top_agl"], len(layer_out))
        layer_out.append(dict(
            base_agl=_r(L["base_agl"], 0), top_agl=_r(L["top_agl"], 0), thick=_r(L["thick"], 0),
            p_base=_r(L["p_base"], 0), p_top=_r(L["p_top"], 0),
            t_base=_r(L["t_base"]), t_top=_r(L["t_top"]), t_mid=_r(L["t_mid"]),
            rh_peak=_r(L["rh_peak"], 0), rhw_peak=_r(L["rhw_peak"], 0), rhi_peak=_r(L["rhi_peak"], 0),
            gamma=_r(L["gamma"]), gamma_m=_r(L["gamma_m"]), inv_c=_r(L["inv_c"]),
            gamma_sub=_r(L["gamma_sub"]) if L["gamma_sub"] is not None else None,
            wind_kt=_r(L["wind_kt"], 0), wind_dir=_r(L["wind_dir"], 0),
            family=fam, prob=_r(pl, 2), cover=_r(cov, 2), persistence=_r(pers, 2),
            genera={k: _r(v, 2) for k, v in w.items()}, reasons=reasons,
            surface_based=L["surface_based"], capped_humid=bool(L.get("capped_humid")),
        ))

    # ---- species, varieties and supplementary features (see varieties.py)
    stab = vr.stability_profile(g, rules)
    others = [(L, w, pl) for L, w, pl, _ in cls]
    layer_label: dict[str, str] = {}
    for i, (L, w, pl, cov_c) in enumerate(cls):
        tags = vr.diagnose_layer(g, stab, L, w, cov_c, others, rules)
        layer_out[i]["tags"] = tags
        top_gid = max(w, key=w.get) if w else None
        layer_out[i]["label"] = vr.phrase(NAMES[top_gid], tags, top_gid, rules) if top_gid else None
        rng = _alt_range(L["base_agl"], L["top_agl"])
        for gid, wt in w.items():
            if wt < 0.25:
                continue
            for t in tags:
                if t["genus"] == gid and not t["default"] and t["score"] >= rules.tag_possible:
                    layer_detail[gid].append(f"{rng}: {vr.TAGS[t['id']][0]} ({t['score'] * 100:.0f}% if the cloud is present) - {t['why']}")
            best = layer_alts.get(gid)
            if best is not None and best[3] == i:
                layer_label[gid] = vr.phrase(NAMES[gid], tags, gid, rules)

    layer_genus_p = {gid: _union([p for p, _ in lst]) for gid, lst in by_genus_layers.items()}
    c_prob, c_info = contrail_potential(g, rules)
    layer_genus_p["contrail"] = c_prob
    if c_info:
        layer_alts["contrail"] = (c_prob, c_info["z_agl"], c_info["z_agl"] + 300.0)
        if c_prob > 0.2:
            msg = f"Ice-supersaturated air (RHi {c_info['rhi']:.0f}%) at {c_info['t']:.0f} C near {_fmt_alt(c_info['z_agl'])} AGL"
            layer_reasons["contrail"].append(msg)
            layer_detail["contrail"].append(msg)

    # ---- indices & surface parcel
    sfc_pa = parcel_analysis(env, env.p_sfc, float(snd.t[0]),
                             float(snd.td[0]) if np.isfinite(snd.td[0]) else float(snd.t[0]) - 5.0)
    idx = _indices(snd, env, g, sfc_pa)

    # ---- daytime-heating scenarios
    t_sfc = float(snd.t[0])
    n = rules.n_scenarios
    if tmax_c is None:
        tmax_c = estimate_tmax_c(snd)
        tmax_source = tmax_source or "estimate"
    k_def = int(np.clip(round((tmax_c - t_sfc) * 9.0 / 5.0), 0, n - 1))
    scen_out = []
    parcel_p = None
    onset_k = None
    for k in range(n):
        tm = t_sfc + k * 5.0 / 9.0
        sc = scenario(env, tm, rules)
        gp, tp = sc.pop("_trace")
        if parcel_p is None:
            sel = list(range(0, len(gp), 5))
            if sel[-1] != len(gp) - 1:
                sel.append(len(gp) - 1)
            parcel_p = gp[sel]
            sel_idx = sel
        cloud = sc["cloud"]
        if cloud is not None:
            cloud["cape"] = sc["cape"]
        conv = _conv_genera(cloud, rules)
        # A convective cloud that sits inside an already-observed low layer is the same cloud:
        # scale it down so the deck is not counted twice.
        ov = 0.0
        if cloud and k > 0:
            for L in layer_out:
                if L["family"] == "low" and not L["surface_based"]:
                    inter = min(cloud["top_agl"], L["top_agl"]) - max(cloud["base_agl"], L["base_agl"])
                    frac_ov = max(inter, 0.0) / max(cloud["top_agl"] - cloud["base_agl"], 100.0)
                    ov = max(ov, min(frac_ov, 1.0) * (L["prob"] or 0.0) * (L["persistence"] or 0.0))
            conv = {gid: v * (1.0 - ov) for gid, v in conv.items()}
        ctags = vr.convective_tags(g, stab, cloud, conv, sc, rules) if (cloud and k > 0) else []
        if onset_k is None and cloud and cloud["prob"] >= 0.5 and not cloud["capped"]:
            onset_k = k
        # merge with layer clouds (afternoon persistence; morning uses k == 0 without persistence)
        persist = (k > 0)
        genera = {}
        notes = []
        for gid in GENERA:
            pl = layer_genus_p.get(gid, 0.0) * (rules.persistence.get(gid, 0.8) if persist else 1.0)
            pc = conv.get(gid, 0.0)
            p = _union([pl, pc])
            if p < 0.02:
                continue
            ent = dict(p=_r(p, 2), src=("both" if pl > 0.05 and pc > 0.05 else "conv" if pc > pl else "layer"))
            if pc >= pl and cloud:
                ent["base"], ent["top"] = _r(cloud["base_agl"], 0), _r(cloud["top_agl"], 0)
                lab = vr.phrase(NAMES[gid], ctags, gid, rules)
            elif gid in layer_alts:
                ent["base"], ent["top"] = _r(layer_alts[gid][1], 0), _r(layer_alts[gid][2], 0)
                lab = layer_label.get(gid)
            else:
                lab = None
            if lab and lab != NAMES[gid]:
                ent["label"] = lab
            genera[gid] = ent
        # sky cover
        cov_items = []
        for L in layer_out:
            pf = L["persistence"] if persist else 1.0
            cov_items.append((L["cover"] or 0.0) * pf)
        if cloud:
            cov_items.append(cloud["cover"] * (1.0 - ov))
        cover = _union(cov_items)
        if cloud and ov > 0.3:
            notes.append(f"Heated to {tm*9/5+32:.0f} F: thermals reach {_fmt_alt(sc['thermal_top_agl'])} AGL, "
                         f"inside the existing low cloud layer - expect the deck to stay or break into cumulus rather than a new layer")
        elif cloud:
            notes.append(f"Heated to {tm*9/5+32:.0f} F ({tm:.1f} C): thermals reach {_fmt_alt(sc['thermal_top_agl'])} AGL; "
                         f"mixed-layer LCL {_fmt_alt(cloud['base_agl'])} AGL")
            if cloud["capped"]:
                notes.append(f"Cloud base is above the thermal top but a parcel could still reach its LFC if a trigger lifts it past "
                             f"a cap (CIN {sc['cin']:.0f} J/kg)")
            else:
                notes.append(f"Thermals reach the LCL → convective cloud {_alt_range(cloud['base_agl'], cloud['top_agl'])} AGL "
                             f"(depth {_fmt_alt(cloud['depth'])}, top {cloud['top_t']:.0f} C, CAPE {sc['cape']:.0f} J/kg)")
        else:
            notes.append(f"Heated to {tm*9/5+32:.0f} F ({tm:.1f} C): thermals reach {_fmt_alt(sc['thermal_top_agl'])} AGL "
                         f"but the parcel never reaches its LCL / free convection -> no convective cloud (blue-sky thermals)")
        items = [(gid, e["p"], e.get("base", 0.0) or 0.0, e.get("top", 0.0) or 0.0, e.get("label")) for gid, e in genera.items()]
        prefix = "12Z snapshot: " if k == 0 else f"Afternoon (high ~{tm*9/5+32:.0f} F): "
        scen_out.append(dict(
            k=k, tmax_c=_r(tm, 2), tmax_f=_r(tm * 9 / 5 + 32, 0),
            thermal_top_agl=_r(sc["thermal_top_agl"], 0), ml_w_gkg=_r(sc["ml_w_gkg"], 1),
            lcl_agl=_r(sc["lcl_agl"], 0), lfc_agl=_r(sc["lfc_agl"], 0), el_agl=_r(sc["el_agl"], 0),
            el_t=_r(sc["el_t"]), cape=_r(sc["cape"], 0), cin=_r(sc["cin"], 0),
            cloud=None if not cloud else dict(
                base_agl=_r(cloud["base_agl"], 0), top_agl=_r(cloud["top_agl"], 0), top_t=_r(cloud["top_t"]),
                depth=_r(cloud["depth"], 0), prob=_r(cloud["prob"], 2), cover=_r(cloud["cover"], 2),
                capped=cloud["capped"], tags=ctags),
            sky_cover=_r(cover, 2), sky_label=sky_label(cover), genera=genera, notes=notes,
            headline=_headline(items, cover, prefix),
            parcel_t=[_r(x) for x in tp[sel_idx]],
        ))

    # ---- assemble
    z_agl = snd.z - snd.z[0]
    keep = snd.p >= 100.0
    eff, rhw, rhi = effective_rh(snd.t[keep], snd.td[keep])
    valid = snd.valid
    if obs is not None:
        verify.annotate(obs, snd.p, snd.z, snd.t, snd.td, layer_out)
    meta = dict(
        schema=SCHEMA_VERSION,
        station=snd.station, name=station_meta.get("name"), lat=station_meta.get("lat"), lon=station_meta.get("lon"),
        valid=valid.isoformat().replace("+00:00", "Z") if valid else None,
        valid_label=valid.strftime("%Y-%m-%d %HZ") if valid else None,
        source=snd.source, source_url=station_meta.get("source_url"), synthetic=bool(synthetic),
        generated=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        station_elev_m=_r(snd.z[0], 0), n_levels=int(len(snd.p)), notes=snd.notes,
        tmax_c=_r(tmax_c, 1), tmax_f=_r(tmax_c * 9 / 5 + 32, 0), tmax_source=tmax_source, default_scenario=k_def,
        cu_onset_k=onset_k, tags_rev=vr.TAGS_REV,
        cu_onset_f=None if onset_k is None else _r(t_sfc * 9 / 5 + 32 + onset_k, 0),
    )
    return jsonable(dict(
        meta=meta,
        sounding=dict(
            p=_r_arr(snd.p[keep], 1), z_agl=_r_arr(z_agl[keep], 0), t=_r_arr(snd.t[keep], 1),
            td=_r_arr(snd.td[keep], 1), rh_w=_r_arr(rhw, 0), rh_i=_r_arr(rhi, 0), rh_eff=_r_arr(eff, 0),
            wdir=_r_arr(snd.wdir[keep], 0), wspd=_r_arr(snd.wspd[keep], 0),
        ),
        indices=idx,
        layers=layer_out,
        layer_genera={gid: dict(p=_r(layer_genus_p.get(gid, 0.0), 2),
                                reasons=layer_reasons.get(gid, [])[:3],
                                detail=layer_detail.get(gid, [])[:8]) for gid in GENERA},
        parcel_p=_r_arr(parcel_p, 0),
        scenarios=scen_out,
        obs=obs,
    ))


def _r_arr(a, nd=1):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in np.asarray(a, dtype=float)]
