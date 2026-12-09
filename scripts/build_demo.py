"""Build the shipped DEMO record from the synthetic fixture (clearly flagged synthetic).

The first real scheduled run removes it automatically. Run from the repo root:
    python scripts/build_demo.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloudsonde import metar                      # noqa: E402
from cloudsonde.analyze import analyze            # noqa: E402
from cloudsonde.fetch import rebuild_index, write_record  # noqa: E402
from cloudsonde.parse import parse_spc_text       # noqa: E402

config = json.loads((ROOT / "config" / "config.json").read_text())
out = ROOT / "docs" / "data"
cases = [("tests/fixtures/GYX_synthetic_winter.txt", "2026120912", "GYX", 0.5)]
if "--with-summer" in sys.argv:       # local visual testing only
    cases.append(("tests/fixtures/ALB_synthetic_summer.txt", "2026070912", "ALB", 29.0))
# INVENTED observations for the demo record only (station names are real, the reports are not).
DEMO_STATIONS = [dict(id="PWM", name="Portland", lat=43.65, lon=-70.31, elev_m=19.0),
                 dict(id="IZG", name="Fryeburg", lat=43.99, lon=-70.95, elev_m=137.0),
                 dict(id="LEW", name="Auburn Lewiston", lat=44.05, lon=-70.28, elev_m=88.0),
                 dict(id="MWN", name="Mount Washington", lat=44.27, lon=-71.30, elev_m=1917.0),
                 dict(id="ASH", name="Nashua", lat=42.78, lon=-71.51, elev_m=61.0)]
DEMO_REPORTS = {
    "PWM": "KPWM 091153Z 24006KT 5SM BR BKN030 OVC045 M02/M04 A3001 RMK AO2 SLP160 SYNTHETIC",
    "IZG": "KIZG 091153Z VRB04KT 7SM BKN028 M03/M05 A2999 RMK AO2 SYNTHETIC",
    "LEW": "KLEW 091153Z 25007KT 10SM SCT025 BKN100 M03/M06 A3000 RMK AO2 SYNTHETIC",
    "MWN": "KMWN 091153Z 28018G26KT 10SM CLR M07/M12 A2975 RMK AO2 SYNTHETIC",
    "ASH": "KASH 091153Z 22005KT 10SM CLR M02/M06 A3003 RMK AO2 SYNTHETIC",
}


def demo_obs(meta, valid):
    near = {s["id"]: s for s in metar.nearest_stations(DEMO_STATIONS, meta["lat"], meta["lon"], 150, 20)}
    out = []
    for sid, raw in DEMO_REPORTS.items():
        if sid in near:
            out.append(metar.obs_to_dict(metar.parse_metar(raw, valid), near[sid], valid))
    return dict(stations=out, source="SYNTHETIC demo reports (invented)", notes=[], radius_km=150, window_min=60,
                fetched=None)


for fixture, rid, stn, tmax in cases:
    snd = parse_spc_text((ROOT / fixture).read_text(), stn)
    meta = dict(config["stations"][stn]); meta["source_url"] = None
    obs = demo_obs(meta, snd.valid) if stn == "GYX" else None
    rec = analyze(snd, meta, tmax_c=tmax, tmax_source="demo value", synthetic=True, obs=obs)
    if stn == "GYX":      # INVENTED satellite numbers so the demo page shows the satellite panel
        am = dict(scan="2026-12-09T11:56:17Z", age_min=1.2, radius_km=50.0, n_pix=1100, cloud_frac=0.96, clear_frac=0.04, cloudy_frac=0.9,
                  satellite="GOES-19 (demo)", tops=dict(n=44, frac=dict(low=0.35, mid=0.55, high=0.10), p10=1500, p50=3400, p90=7200))
        pm = dict(am, scan="2026-12-09T17:56:17Z", cloud_frac=0.8, clear_frac=0.2, cloudy_frac=0.7,
                  tops=dict(n=40, frac=dict(low=0.7, mid=0.3, high=0.0), p10=900, p50=1900, p90=4300))
        rec["sat"] = dict(am=am, pm=pm, source="SYNTHETIC demo values (invented)", radius_km=50.0)
    write_record(out, rid, stn, rec)
    print("wrote", rid, stn)
rebuild_index(out, config)
