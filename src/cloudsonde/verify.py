"""Compare METAR/ASOS observations with what the sounding says.

Each observed cloud base (feet above the *station*) is converted to metres MSL, then to a
height above the sounding site and a pressure level using the sounding, and tested against the
moist layers detected in the profile.  Nothing here changes the cloud prediction: it is a
check that the dashboard shows beside it.
"""
from __future__ import annotations

import math

import numpy as np

from .layers import effective_rh
from .metar import CEILOMETER_LIMIT_M, COVER_FRAC, FT

TOPGENUS_NAMES = {"fog": "fog", "st": "stratus", "sc": "stratocumulus", "ns": "nimbostratus", "as": "altostratus",
                  "ac": "altocumulus", "acc": "altocumulus castellanus", "ci": "cirrus", "cs": "cirrostratus",
                  "cc": "cirrocumulus", "cu_hum": "cumulus", "cu_med": "cumulus", "cg": "towering cumulus", "cb": "cumulonimbus"}


def _r(x, nd=1):
    if x is None:
        return None
    x = float(x)
    return None if (math.isnan(x) or math.isinf(x)) else round(x, nd)


def level_at_msl(p, z, t, td, z_msl: float) -> dict | None:
    """Sounding values at a height (m MSL); None if outside the profile."""
    p, z, t, td = (np.asarray(a, dtype=float) for a in (p, z, t, td))
    if not (z[0] - 1.0 <= z_msl <= z[-1]):
        return None
    lnp = float(np.interp(z_msl, z, np.log(p)))
    tt = float(np.interp(z_msl, z, t))
    ok = np.isfinite(td)
    tdd = float(np.interp(z_msl, z[ok], td[ok])) if ok.sum() >= 2 and z[ok][0] <= z_msl <= z[ok][-1] else None
    eff = None
    if tdd is not None:
        e, _, _ = effective_rh(np.array([tt]), np.array([tdd]))
        eff = float(e[0])
    return dict(p=math.exp(lnp), t=tt, td=tdd, rh_eff=eff)


def _tolerance(z_agl: float) -> float:
    return 150.0 + 0.12 * max(z_agl, 0.0)


def _match_layer(z_agl: float, layers: list[dict]):
    best = None
    for i, L in enumerate(layers):
        b, t = float(L["base_agl"]), float(L["top_agl"])
        d = 0.0 if b <= z_agl <= t else min(abs(z_agl - b), abs(z_agl - t))
        if d <= _tolerance(z_agl) and (best is None or d < best[1]):
            best = (i, d)
    return best


def _top_genus(L: dict) -> str | None:
    g = L.get("genera") or {}
    return max(g, key=g.get) if g else None


NEAR_RH = 70.0       # effective RH (%) within the height tolerance that counts as "humid, but below the layer threshold"


def annotate(block: dict, p, z_msl, t, td, layers: list[dict]) -> dict:
    """Add pressure levels, layer matches and a summary to a ``metar.collect`` result."""
    z0 = float(z_msl[0])
    z_arr = np.asarray(z_msl, dtype=float)
    eff_all, _, _ = effective_rh(np.asarray(t, dtype=float), np.asarray(td, dtype=float))
    pred_low = [L for L in layers if float(L["base_agl"]) < CEILOMETER_LIMIT_M and (L.get("prob") or 0) >= 0.5]
    n_match = n_partial = n_miss = n_near = n_clear_ok = n_clear_miss = 0
    covers = []
    for s in block["stations"]:
        elev = float(s.get("elev_m") or 0.0)
        own = level_at_msl(p, z_msl, t, td, max(elev, z0))      # a station below the launch site: use the lowest sounding level
        if own:
            s["snd_at_station"] = dict(z_msl=_r(max(elev, z0), 0), p=_r(own["p"], 0), t=_r(own["t"]), td=_r(own["td"]), rh_eff=_r(own["rh_eff"], 0))
            if s.get("temp_c") is not None:
                s["dt_vs_sounding"] = _r(s["temp_c"] - own["t"])
        hits = near = 0
        for lay in s["sky"]:
            base_msl = elev + lay["base_ft"] * FT
            z_agl = base_msl - z0
            lay.update(base_m=_r(lay["base_ft"] * FT, 0), base_msl=_r(base_msl, 0), z_agl=_r(z_agl, 0))
            lv = level_at_msl(p, z_msl, t, td, max(base_msl, z0))
            if lv:
                lay.update(p=_r(lv["p"], 0), t_env=_r(lv["t"]), rh_eff=_r(lv["rh_eff"], 0))
            win = np.abs(z_arr - max(base_msl, z0)) <= _tolerance(z_agl)
            vals = eff_all[win]
            vals = vals[np.isfinite(vals)]
            lay["rh_near"] = _r(vals.max(), 0) if vals.size else None
            m = _match_layer(z_agl, layers)
            if m:
                L = layers[m[0]]
                g = _top_genus(L)
                lay.update(layer=m[0], layer_d_m=_r(m[1], 0), layer_genus=g, matched=True)
                hits += 1
            else:
                lay.update(layer=None, matched=False)
                near += bool(vals.size and vals.max() >= NEAR_RH)
        cover = max([COVER_FRAC.get(x["cover"], 0.0) for x in s["sky"]] or [0.0])
        s["cover"] = _r(cover, 2)
        covers.append(cover)
        if s["sky"]:
            if hits == len(s["sky"]):
                s["verdict"] = "match"
            elif hits:
                s["verdict"] = "partial"
            elif near == len(s["sky"]):
                s["verdict"] = "near"             # cloud reported where the sounding is humid but under the layer threshold
            else:
                s["verdict"] = "miss"
            n_match += s["verdict"] == "match"
            n_partial += s["verdict"] == "partial"
            n_near += s["verdict"] == "near"
            n_miss += s["verdict"] == "miss"
        else:
            # a clear report only contradicts the sounding if a predicted low layer is overhead and within ceilometer range
            # (a hill station above the layer top, or a layer base above 12,000 ft over the station, is not a contradiction)
            rel = [L for L in pred_low if z0 + float(L["top_agl"]) > elev + 50.0 and z0 + float(L["base_agl"]) - elev < CEILOMETER_LIMIT_M]
            miss = bool(rel)
            s["verdict"] = "clear_miss" if miss else "clear_ok"
            n_clear_miss += miss
            n_clear_ok += not miss
        types = []
        for x in s["sky"]:
            if x.get("type"):
                types.append(dict(code=x["type"], genus="cb" if x["type"] == "CB" else "cg", base_ft=x["base_ft"], source="sky group"))
        for rt in s.get("remark_types", []):
            types.append(dict(code=rt["code"], genus=rt["genus"], oktas=rt["oktas"], source="remarks"))
        s["types"] = types
        s["in_cloud"] = bool((s.get("vis_sm") is not None and s["vis_sm"] < 1.0 and (s.get("ceiling_ft") or 99999) <= 200))

    n = len(block["stations"])
    pred_cover = 1.0
    for L in layers:
        if float(L["base_agl"]) < CEILOMETER_LIMIT_M:
            pred_cover *= 1.0 - float(L.get("cover") or 0.0)
    pred_cover = 1.0 - pred_cover
    types_seen = sorted({(x["code"], x["genus"]) for s in block["stations"] for x in s["types"]})
    summary = dict(
        n=n, n_match=int(n_match), n_partial=int(n_partial), n_near=int(n_near), n_miss=int(n_miss),
        n_clear_ok=int(n_clear_ok), n_clear_miss=int(n_clear_miss),
        obs_cover=_r(float(np.mean(covers)), 2) if covers else None,
        pred_cover_low=_r(pred_cover, 2),
        ceilometer_limit_m=CEILOMETER_LIMIT_M,
        types_seen=[dict(code=c, genus=g) for c, g in types_seen],
    )
    summary["text"] = summary_text(summary, pred_low)
    block["summary"] = summary
    return block


def summary_text(sm: dict, pred_low: list[dict]) -> str:
    n = sm["n"]
    if not n:
        return "No METAR/ASOS reports were found near the sounding at this time."
    agree = sm["n_match"] + sm["n_clear_ok"]
    parts = [f"{agree} of {n} nearby stations agree with the sounding"]
    if sm["n_partial"]:
        parts.append(f"{sm['n_partial']} partly")
    if sm.get("n_near"):
        parts.append(f"{sm['n_near']} report cloud where the sounding is humid but below the layer threshold "
                     f"(radiosonde humidity often reads low in cloud, so this is a near miss)")
    if sm["n_miss"]:
        parts.append(f"{sm['n_miss']} report cloud where the sounding is dry")
    if sm["n_clear_miss"]:
        parts.append(f"{sm['n_clear_miss']} report no cloud below 12,000 ft although the sounding shows a low layer")
    s = "; ".join(parts) + "."
    if sm["obs_cover"] is not None:
        s += f" Mean reported cover {sm['obs_cover']*100:.0f}% vs {sm['pred_cover_low']*100:.0f}% from the sounding (below 12,000 ft)."
    return s
