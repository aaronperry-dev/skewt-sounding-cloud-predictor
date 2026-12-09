"""Generate SYNTHETIC soundings in the SPC text layout for tests and the demo page.

These are invented profiles (hydrostatically consistent), NOT observations.
Run:  python tests/make_synthetic.py
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

RD, G = 287.04, 9.80665


def es_w(t):
    return 6.1094 * math.exp(17.625 * t / (t + 243.04))


def td_from_rh(t, rh):
    e = es_w(t) * rh / 100.0
    ln = math.log(e / 6.1094)
    return 243.04 * ln / (17.625 - ln)


def build(station, stamp, z_sfc, p_sfc, t_prof, rh_prof, wind_prof, td_missing_below_hpa=250.0, label=""):
    zs = np.concatenate([np.arange(0, 3000, 100), np.arange(3000, 8000, 200), np.arange(8000, 17001, 250)])
    t_of = lambda z: float(np.interp(z, *zip(*t_prof)))
    rh_of = lambda z: float(np.interp(z, *zip(*rh_prof)))
    p = [p_sfc]
    for a, b in zip(zs[:-1], zs[1:]):
        tm = 0.5 * (t_of(a) + t_of(b)) + 273.15
        p.append(p[-1] * math.exp(-G * (b - a) / (RD * tm)))
    rows = []
    for z, pp in zip(zs, p):
        t = t_of(z)
        td = td_from_rh(t, rh_of(z)) if pp >= td_missing_below_hpa else -9999.0
        wd = float(np.interp(z, [w[0] for w in wind_prof], [w[1] for w in wind_prof]))
        ws = float(np.interp(z, [w[0] for w in wind_prof], [w[2] for w in wind_prof]))
        rows.append((pp, z + z_sfc, t, td, wd, ws))
    out = ["%TITLE%", f" {station}   {stamp}", "", "   LEVEL       HGHT       TEMP       DWPT       WDIR       WSPD",
           "-------------------------------------------------------------------", "%RAW%"]
    for pp, z, t, td, wd, ws in rows:
        out.append(f" {pp:8.2f},{z:10.2f},{t:10.2f},{td:10.2f},{wd:10.2f},{ws:10.2f}")
    out.append("%END%")
    if label:
        out.insert(0, f"# {label}")
    return "\n".join(out) + "\n"


def winter_sc():
    """Cold, capped stratocumulus deck + thin altocumulus + cirrus. Invented."""
    t = [(0, -3.5), (1300, -15.3), (1600, -12.3), (4200, -29.0), (4600, -30.5), (9500, -56.0), (12000, -58.0), (17000, -60.0)]
    rh = [(0, 80), (400, 88), (700, 93), (900, 98.5), (1300, 98.5), (1380, 60), (1600, 40), (3000, 35), (4000, 55),
          (4300, 93), (4700, 93), (4900, 45), (6500, 30), (8800, 30), (9200, 62), (10200, 62), (10600, 25), (17000, 15)]
    wind = [(0, 300, 10), (1500, 295, 22), (5000, 285, 45), (9500, 275, 90), (17000, 270, 40)]
    return build("GYX", "261209/1200", 125.0, 1008.0, t, rh, wind,
                 label="SYNTHETIC TEST DATA - not an observation")


def summer_conv():
    """Warm humid morning with conditional instability aloft. Invented."""
    t = [(0, 21.0), (200, 20.5), (1000, 17.0), (3000, 5.0), (5500, -10.0), (7500, -26.0), (9500, -45.0),
         (12000, -60.0), (14500, -68.0), (17000, -66.0)]
    rh = [(0, 88), (1000, 80), (3000, 60), (5500, 55), (7500, 50), (9500, 55), (12000, 30), (17000, 10)]
    wind = [(0, 200, 8), (3000, 230, 20), (9500, 260, 60), (17000, 260, 30)]
    return build("ALB", "260709/1200", 95.0, 1012.0, t, rh, wind,
                 label="SYNTHETIC TEST DATA - not an observation")


if __name__ == "__main__":
    here = pathlib.Path(__file__).parent / "fixtures"
    here.mkdir(exist_ok=True)
    (here / "GYX_synthetic_winter.txt").write_text(winter_sc())
    (here / "ALB_synthetic_summer.txt").write_text(summer_conv())
    print("wrote fixtures")
