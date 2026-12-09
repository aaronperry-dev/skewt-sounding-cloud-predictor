import json
import math
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloudsonde import thermo as th                      # noqa: E402
from cloudsonde.analyze import analyze                   # noqa: E402
from cloudsonde.fetch import (drop_synthetic_if_real_exists, prune, rebuild_index,  # noqa: E402
                              resolve_run_time, spc_url, write_record)
from cloudsonde.parse import SoundingParseError, parse_iem_json, parse_spc_text  # noqa: E402
from cloudsonde.rules import GENERA                      # noqa: E402

FIX = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module")
def winter():
    return parse_spc_text((FIX / "GYX_synthetic_winter.txt").read_text())


@pytest.fixture(scope="module")
def summer():
    return parse_spc_text((FIX / "ALB_synthetic_summer.txt").read_text())


# ---------------------------------------------------------------- parsing
def test_parse_basic(winter):
    assert winter.station == "GYX"
    assert winter.valid == datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    assert np.all(np.diff(winter.p) < 0)
    assert np.all(np.diff(winter.z) > 0)
    assert np.isnan(winter.td[-1])            # humidity missing aloft (-9999 -> NaN)
    assert winter.sfc_z == 125.0


def test_parse_tolerates_whitespace_and_no_markers():
    txt = "\n".join(f"{p} {z} {t} {t-3} 270 20" for p, z, t in
                    [(1000, 100, 10), (900, 1000, 3), (800, 2000, -3), (700, 3100, -10),
                     (600, 4300, -18), (500, 5700, -28), (400, 7300, -40), (300, 9300, -54)])
    s = parse_spc_text(txt, "TST")
    assert s.station == "TST" and len(s.p) == 8


def test_parse_rejects_garbage():
    with pytest.raises(SoundingParseError):
        parse_spc_text("nothing useful here")


def test_parse_iem():
    prof = [dict(pres=1000 - 100 * i, hght=100 + 1000 * i, tmpc=10 - 8 * i, dwpc=5 - 9 * i, drct=270, sknt=10 + i)
            for i in range(9)]
    s = parse_iem_json({"profiles": [{"station": "KGYX", "valid": "2026-12-09T12:00:00Z", "profile": prof}]})
    assert s.station == "GYX" and s.source == "iem" and len(s.p) == 9


# ---------------------------------------------------------------- thermo
def test_saturation_vapour_pressure():
    assert th.es_water(0.0) == pytest.approx(6.11, abs=0.02)
    assert th.es_ice(0.0) == pytest.approx(6.11, abs=0.02)
    assert th.es_water(-20.0) > th.es_ice(-20.0)


def test_rh_and_lcl():
    assert th.rh_water(10.0, 10.0) == pytest.approx(100.0)
    p, t = th.lcl(25.0, 15.0, 1000.0)
    assert 850 < p < 880                       # ~125 m per degC of spread
    assert t < 15.0


def test_moist_adiabat_cooler_slower_than_dry():
    grid = np.arange(1000, 499, -25.0)
    moist = th.moist_ascent(grid, 20.0)
    dry = (20 + 273.15) * (grid / 1000) ** th.KAPPA - 273.15
    assert np.all(np.diff(moist) < 0)
    assert moist[-1] > dry[-1] + 10            # latent heating keeps it far warmer


# ---------------------------------------------------------------- analysis (winter)
def test_winter_detects_three_layers(winter):
    r = analyze(winter, tmax_c=0.5, synthetic=True)
    fam = [L["family"] for L in r["layers"]]
    assert fam == ["low", "mid", "high"]
    low = r["layers"][0]
    assert 400 < low["base_agl"] < 800 and 1200 < low["top_agl"] < 1500
    assert low["genera"].get("sc", 0) > 0.8            # capped + well mixed below -> stratocumulus
    assert r["layers"][1]["genera"].get("ac", 0) > 0.8  # thin mid layer -> altocumulus
    assert r["layers"][2]["genera"].get("ci", 0) > 0.8  # ice-saturated, thin -> cirrus
    assert r["scenarios"][0]["genera"]["sc"]["p"] > 0.9


def test_winter_no_deep_convection(winter):
    r = analyze(winter, tmax_c=0.5)
    sc = r["scenarios"][r["meta"]["default_scenario"]]
    assert not any(g in sc["genera"] and sc["genera"][g]["p"] > 0.3 for g in ("cg", "cb"))


# ---------------------------------------------------------------- analysis (summer)
def test_summer_convective_potential(summer):
    r = analyze(summer, tmax_c=29.0)
    assert r["indices"]["sfc_parcel"]["cape"] > 500
    hot = r["scenarios"][-1]
    assert hot["genera"].get("cb", {"p": 0})["p"] > 0.5
    cold = r["scenarios"][0]
    assert cold["genera"].get("cb", {"p": 0})["p"] < 0.1   # 12Z snapshot: thermals too shallow


def test_scenarios_thermal_top_monotonic(summer):
    r = analyze(summer, tmax_c=29.0)
    tops = [s["thermal_top_agl"] for s in r["scenarios"]]
    assert all(b >= a - 1 for a, b in zip(tops, tops[1:]))


# ---------------------------------------------------------------- output contract
@pytest.mark.parametrize("fx", ["winter", "summer"])
def test_output_is_valid_json_and_ids_known(fx, request):
    snd = request.getfixturevalue(fx)
    r = analyze(snd, {"name": "x"}, tmax_c=5.0, tmax_source="test", synthetic=True)
    text = json.dumps(r, allow_nan=False)           # no NaN/inf leaks
    assert "NaN" not in text
    for sc in r["scenarios"]:
        assert set(sc["genera"]) <= set(GENERA)
        assert 0.0 <= sc["sky_cover"] <= 1.0
        assert len(sc["parcel_t"]) == len(r["parcel_p"])
    assert r["meta"]["synthetic"] is True
    assert len(r["scenarios"]) == 31
    n = len(r["sounding"]["p"])
    assert all(len(r["sounding"][k]) == n for k in ("z_agl", "t", "td", "rh_w", "rh_i", "wdir", "wspd"))


def test_catalog_matches_genera():
    cat = json.loads((ROOT / "docs" / "clouds.json").read_text())
    assert [c["id"] for c in cat["clouds"]] == GENERA


def test_catalog_varieties_match_the_code():
    from cloudsonde.varieties import TAGS
    cat = json.loads((ROOT / "docs" / "clouds.json").read_text())
    assert {v["id"] for v in cat["varieties"]} == set(TAGS)
    for v in cat["varieties"]:
        name, kind, abbr, genera = TAGS[v["id"]]
        assert (v["kind"], v["abbr"], set(v["genera"])) == (kind, abbr, set(genera)), v["id"]
        assert v["kind"] in cat["families"] and set(v["genera"]) <= set(GENERA)


# ---------------------------------------------------------------- fetch helpers
def test_resolve_run_time():
    before = datetime(2026, 12, 9, 12, 30, tzinfo=timezone.utc)
    after = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)
    assert resolve_run_time(12, now=before) == datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    assert resolve_run_time(12, now=after) == datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    assert resolve_run_time(12, date="20261209") == datetime(2026, 12, 9, 12, tzinfo=timezone.utc)


def test_spc_url_matches_published_pattern():
    dt = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    assert spc_url(dt, "GYX") == "https://www.spc.noaa.gov/exper/soundings/26120912_OBS/GYX.txt"


def test_index_prune_and_demo_cleanup(tmp_path, winter):
    cfg = {"stations": {"GYX": {"name": "Gray, ME", "lat": 1, "lon": 2}}, "default_station": "GYX"}
    demo = analyze(winter, synthetic=True)
    real = analyze(winter, synthetic=False)
    write_record(tmp_path, "2026120912", "GYX", demo)
    assert drop_synthetic_if_real_exists(tmp_path) == []          # nothing real yet -> demo stays
    write_record(tmp_path, "2026120812", "GYX", real)
    write_record(tmp_path, "2026120712", "GYX", real)
    assert len(drop_synthetic_if_real_exists(tmp_path)) == 1
    assert prune(tmp_path, 1) == ["2026120712"]
    idx = rebuild_index(tmp_path, cfg)
    assert idx["stations"]["GYX"]["runs"] == ["2026120812"]


def test_photo_licence_filter():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fci", ROOT / "scripts" / "fetch_cloud_images.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert all(m.license_ok(x) for x in ("CC BY-SA 4.0", "CC BY 2.0", "CC0", "Public domain"))
    assert not any(m.license_ok(x) for x in ("CC BY-NC 2.0", "CC BY-ND 4.0", "", "Fair use"))


def _load_fci():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fci", ROOT / "scripts" / "fetch_cloud_images.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_photo_candidates_reject_video_and_diagrams():
    m = _load_fci()
    assert m.is_photo_name("Cirrus field.jpg") and m.is_photo_name("X.JPEG")
    assert not m.is_photo_name("Jet-contrails-tokyosky-japan-2018.webm")
    assert not m.is_photo_name("Commons-logo.svg") and not m.is_photo_name("Cloud diagram.jpg")
    assert m.is_stale(None) and m.is_stale({"title": "clip.webm"}) and not m.is_stale({"title": "a.jpg"})


def test_fetch_one_skips_bad_licence_and_video(tmp_path):
    m = _load_fci()

    class R:
        def __init__(self, js=None, content=b"", ctype="application/json"):
            self._js, self.content, self.headers = js, content, {"content-type": ctype}
        def json(self): return self._js
        def raise_for_status(self): pass

    meta = {"A.jpg": ("CC BY-NC 2.0", "t1"), "B.jpg": ("CC BY-SA 4.0", "t2")}

    class S:
        def get(self, url, params=None, timeout=0):
            if url == m.WIKI:
                return R({"query": {"pages": {"1": {"pageimage": "V.webm", "images": [{"title": "File:A.jpg"}, {"title": "File:B.jpg"}]}}}})
            if url == m.COMMONS:
                n = params["titles"][5:]
                lic, th = meta[n]
                return R({"query": {"pages": {"1": {"imageinfo": [{"thumburl": th, "descriptionurl": "d", "extmetadata": {
                    "Artist": {"value": "<b>Jane</b>"}, "LicenseShortName": {"value": lic}}}]}}}})
            return R(content=b"JPEGDATA", ctype="image/jpeg")

    dest = tmp_path / "x.jpg"
    got = m.fetch_one(S(), {"id": "x", "wiki": "X"}, dest)
    assert got["title"] == "B.jpg" and got["author"] == "Jane" and dest.read_bytes() == b"JPEGDATA"


# ---------------------------------------------------------------- METAR / ASOS observations
from cloudsonde import metar, verify                     # noqa: E402

KIZG = "KIZG 091554Z AUTO VRB05KT 10SM BKN060 07/M03 A2994 RMK AO2 SLP143 T00671028 TSNO"


def test_parse_metar_real_report_format():
    o = metar.parse_metar(KIZG)
    assert o.icao == "KIZG" and o.auto
    assert o.sky == [dict(cover="BKN", base_ft=6000, type=None)] and o.ceiling_ft == 6000
    assert (o.temp_c, o.dew_c) == (6.7, -2.8)                # tenths from the T group, not the rounded 07/M03
    assert o.vis_sm == 10 and o.wind_dir is None and o.wind_kt == 5
    assert o.slp_hpa == pytest.approx(1014.3)


def test_parse_metar_types_vis_wx_and_obscuration():
    o = metar.parse_metar("KABC 121153Z 18012KT 1 1/2SM -TSRA BKN030CB OVC080 22/20 A2990 RMK AO2 CB DSNT W SLP120")
    assert o.vis_sm == 1.5 and o.wx == ["-TSRA"] and metar.wx_text(o.wx) == "light thunderstorm with rain"
    assert o.sky[0]["type"] == "CB" and o.ceiling_ft == 3000
    assert o.remark_flags == ["CB DSNT W"]                   # must not swallow the S of SLP120
    f = metar.parse_metar("KMWN 091553Z 29035G48KT 1/4SM FG VV001 M05/M05 A2975 RMK AO2")
    assert f.vv_ft == 100 and f.ceiling_ft == 100 and f.gust_kt == 48 and f.vis_sm == 0.25 and f.temp_c == -5


def test_parse_metar_canadian_remark_cloud_types():
    o = metar.parse_metar("CYQB 091200Z 24010KT 15SM SCT025 BKN100 M02/M06 A3005 RMK SC3AC4 SLP193")
    assert [(t["code"], t["oktas"]) for t in o.remark_types] == [("SC", 3), ("AC", 4)]
    assert not metar.parse_metar(KIZG).remark_types          # US remarks must not produce false types


def test_parse_iem_csv_and_tgftp(monkeypatch):
    rows = metar.parse_iem_csv("station,valid,metar\nIZG,2026-12-09 11:53," + KIZG.replace("091554", "091153") + "\nPWM,2026-12-09 11:53,M\n")
    assert len(rows) == 1 and rows[0]["id"] == "IZG" and rows[0]["valid"] == datetime(2026, 12, 9, 11, 53, tzinfo=timezone.utc)

    class R:
        status_code = 200
        text = "2026/12/09 15:54\n" + KIZG + "\n"
    monkeypatch.setattr(metar, "_get", lambda *a, **k: R())
    t = metar.fetch_tgftp("KIZG")
    assert t["valid"] == datetime(2026, 12, 9, 15, 54, tzinfo=timezone.utc) and t["raw"].startswith("KIZG")


CATALOG = [dict(id="IZG", name="Fryeburg", lat=43.99, lon=-70.95, elev_m=137.0, state="ME"),
           dict(id="MWN", name="Mount Washington", lat=44.27, lon=-71.30, elev_m=1917.0, state="NH"),
           dict(id="PWM", name="Portland", lat=43.65, lon=-70.31, elev_m=19.0, state="ME"),
           dict(id="FAR", name="Far Away", lat=35.0, lon=-90.0, elev_m=100.0, state="TN")]


def test_nearest_stations_radius_order_and_bearing():
    near = metar.nearest_stations(CATALOG, 43.89, -70.25, radius_km=120)
    assert [s["id"] for s in near] == ["PWM", "IZG", "MWN"]
    assert near[0]["compass"] == "S" or near[0]["compass"] in ("SSE", "SE")
    assert metar.icao_of("IZG") == "KIZG" and metar.icao_of("0B1") is None


def test_collect_picks_report_nearest_12z(monkeypatch):
    v = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    rows = [dict(id="PWM", valid=datetime(2026, 12, 9, 11, 53, tzinfo=timezone.utc), raw="KPWM 091153Z 24005KT 10SM FEW040 02/M01 A3001"),
            dict(id="PWM", valid=datetime(2026, 12, 9, 11, 10, tzinfo=timezone.utc), raw="KPWM 091110Z 24005KT 10SM OVC040 02/M01 A3001"),
            dict(id="IZG", valid=datetime(2026, 12, 9, 9, 53, tzinfo=timezone.utc), raw="KIZG 090953Z 00000KT 10SM CLR 00/M02 A3001")]   # 2 h away
    monkeypatch.setattr(metar, "fetch_iem", lambda ids, t0, t1: rows)
    out = metar.collect(43.89, -70.25, v, CATALOG, use_tgftp=False)
    assert [s["id"] for s in out["stations"]] == ["PWM"]
    assert out["stations"][0]["sky"][0]["cover"] == "FEW" and out["stations"][0]["dt_min"] == -7


def test_pressure_conversion_and_layer_match(winter):
    rec = analyze(winter, dict(lat=43.89, lon=-70.25))
    L = rec["layers"][0]                                    # low deck 550-1325 m AGL, base ~940 hPa
    base_ft = int((L["base_agl"] + 100) / 0.3048 // 100 * 100)
    near = dict(id="PWM", icao="KPWM", name="Portland", lat=43.65, lon=-70.31, elev_m=winter.z[0], dist_km=26.0, bearing=190, compass="S",
                sky=[dict(cover="BKN", base_ft=base_ft, type=None, oktas="5-7", word="broken")], clear=False, temp_c=-4.0, dew_c=-5.0,
                vis_sm=6.0, ceiling_ft=base_ft, remark_types=[], remark_flags=[])
    clr = dict(near, id="IZG", icao="KIZG", sky=[], clear=True, ceiling_ft=None)
    blk = verify.annotate(dict(stations=[near, clr], source="test", notes=[]), winter.p, winter.z, winter.t, winter.td, rec["layers"])
    lay = blk["stations"][0]["sky"][0]
    assert lay["matched"] and lay["layer"] == 0
    assert abs(lay["p"] - L["p_base"]) < 25 and lay["t_env"] is not None
    assert blk["stations"][0]["verdict"] == "match"
    assert blk["stations"][1]["verdict"] == "clear_miss"    # sounding has a saturated deck, station reports none
    assert blk["summary"]["n"] == 2 and "1 of 2" in blk["summary"]["text"]


def test_summit_station_height_uses_msl(winter):
    """A station 1,900 m up: 100 ft above it is ~1,900 m MSL, not 30 m AGL of the sounding site."""
    rec = analyze(winter, dict(lat=43.89, lon=-70.25))
    st = dict(id="MWN", icao="KMWN", name="Mount Washington", lat=44.27, lon=-71.30, elev_m=1917.0, dist_km=94.0, bearing=300, compass="WNW",
              sky=[], vv=None, clear=False, temp_c=-8.0, dew_c=-8.0, vis_sm=0.25, ceiling_ft=100, remark_types=[], remark_flags=[])
    st["sky"] = [dict(cover="VV", base_ft=100, type=None, oktas="8", word="sky obscured")]
    blk = verify.annotate(dict(stations=[st], source="t", notes=[]), winter.p, winter.z, winter.t, winter.td, rec["layers"])
    lay = blk["stations"][0]["sky"][0]
    assert lay["base_msl"] == pytest.approx(1917 + 30, abs=1) and lay["z_agl"] == pytest.approx(1947 - winter.z[0], abs=2)
    assert blk["stations"][0]["in_cloud"] and "snd_at_station" in blk["stations"][0]


def test_analyze_with_obs_is_json_safe(winter):
    blk = dict(stations=[], source="test", notes=["none found"])
    rec = analyze(winter, dict(lat=43.89, lon=-70.25), obs=blk)
    json.dumps(rec, allow_nan=False)
    assert rec["obs"]["summary"]["n"] == 0 and "No METAR" in rec["obs"]["summary"]["text"]


def test_hill_station_above_layer_top_is_not_a_miss(winter):
    rec = analyze(winter, dict(lat=43.89, lon=-70.25))
    hill = dict(id="MWN", icao="KMWN", name="Mount Washington", lat=44.27, lon=-71.30, elev_m=1917.0, dist_km=94.0, bearing=300, compass="WNW",
                sky=[], clear=True, temp_c=-7.0, dew_c=-12.0, vis_sm=10.0, ceiling_ft=None, remark_types=[], remark_flags=[])
    blk = verify.annotate(dict(stations=[hill], source="t", notes=[]), winter.p, winter.z, winter.t, winter.td, rec["layers"])
    assert blk["stations"][0]["verdict"] == "clear_ok"          # low deck tops out near 1,450 m MSL, below the summit


def test_obs_backfill_into_archived_record(winter, monkeypatch):
    from cloudsonde import fetch
    rec = analyze(winter, dict(name="Gray", lat=43.89, lon=-70.25))
    rows = [dict(id="PWM", valid=datetime(2026, 12, 9, 11, 53, tzinfo=timezone.utc), raw="KPWM 091153Z 24005KT 10SM OVC030 02/M01 A3001")]
    monkeypatch.setattr(metar, "fetch_iem", lambda ids, t0, t1: rows)
    assert fetch.refresh_obs_in_record(rec, dict(obs=dict(use_tgftp=False)), CATALOG)
    assert rec["obs"]["stations"][0]["id"] == "PWM" and rec["obs"]["summary"]["n"] == 1
    json.dumps(rec, allow_nan=False)


def test_humid_but_undetected_cloud_is_a_near_miss(winter):
    """Observed cloud where the sounding reads humid-but-below-threshold is 'near', not 'miss'; a dry level is a miss."""
    rec = analyze(winter, dict(lat=43.89, lon=-70.25))
    z_between = (rec["layers"][0]["top_agl"] + rec["layers"][1]["base_agl"]) / 2.0      # dry air between the low and mid decks
    ft_dry = int(z_between / 0.3048 // 100 * 100)
    st = dict(id="PWM", icao="KPWM", name="Portland", lat=43.65, lon=-70.31, elev_m=winter.z[0], dist_km=26.0, bearing=190, compass="S",
              sky=[dict(cover="OVC", base_ft=ft_dry, type=None, oktas="8", word="overcast")], clear=False, temp_c=-3.0, dew_c=-5.0,
              vis_sm=10.0, ceiling_ft=ft_dry, remark_types=[], remark_flags=[])
    blk = verify.annotate(dict(stations=[st], source="t", notes=[]), winter.p, winter.z, winter.t, winter.td, rec["layers"])
    assert blk["stations"][0]["verdict"] in ("miss", "near")
    # shift the report so the sounding is humid but not inside a detected layer: force by raising the layer-detection bar
    import copy
    fake = copy.deepcopy(rec["layers"])
    for L in fake:
        L["base_agl"], L["top_agl"] = L["base_agl"] + 3000.0, L["top_agl"] + 3000.0      # pretend the layers were elsewhere
    ft_low = int(rec["layers"][0]["base_agl"] / 0.3048 // 100 * 100) + 300
    st2 = dict(st, sky=[dict(cover="OVC", base_ft=ft_low, type=None, oktas="8", word="overcast")], ceiling_ft=ft_low)
    blk2 = verify.annotate(dict(stations=[st2], source="t", notes=[]), winter.p, winter.z, winter.t, winter.td, fake)
    assert blk2["stations"][0]["verdict"] == "near" and blk2["summary"]["n_near"] == 1
    assert "humid but below the layer threshold" in blk2["summary"]["text"]


# ---------------------------------------------------------------- inversion-capped humid layer
def _bump_profile(inversion: bool):
    from cloudsonde.parse import Sounding
    z = np.arange(0.0, 9001.0, 100.0)
    t = 2.0 - 6.0 * z / 1000.0
    if inversion:
        t = t + 8.0 * np.clip((z - 1800.0) / 400.0, 0.0, 1.0)          # inversion: air at 2.2 km is warmer than at 1.6 km
    rh = 55.0 + 27.0 * np.exp(-((z - 1600.0) / 260.0) ** 2) - 20.0 * np.clip((z - 2200.0) / 500.0, 0.0, 1.0)
    rh = np.clip(rh, 25.0, 99.0)
    e = rh / 100.0 * 6.1094 * np.exp(17.625 * t / (243.04 + t))
    ln = np.log(e / 6.1094)
    td = 243.04 * ln / (17.625 - ln)
    p = 1000.0 * np.exp(-z / 8000.0)
    return Sounding("TST", datetime(2026, 12, 9, 12, tzinfo=timezone.utc), p, z + 100.0, t, td, np.full_like(z, 270.0), np.full_like(z, 15.0), "test")


def test_humid_layer_under_inversion_becomes_probable_stratocumulus():
    rec = analyze(_bump_profile(True), dict(lat=44.0, lon=-70.0))
    capped = [L for L in rec["layers"] if L["capped_humid"]]
    assert len(capped) == 1
    L = capped[0]
    assert L["rh_peak"] < 85 and 1000 < L["base_agl"] < 1800 and L["family"] == "low"
    assert 0.2 < L["prob"] < 0.9 and set(L["genera"]) <= {"st", "sc", "ns"}


def test_same_humid_bump_without_inversion_is_not_a_layer():
    assert not [L for L in analyze(_bump_profile(False), dict(lat=44.0, lon=-70.0))["layers"] if L["capped_humid"]]


def test_rebuild_index_is_a_noop_when_nothing_changed(tmp_path, winter):
    rec = analyze(winter, dict(name="Gray", lat=43.89, lon=-70.25))
    write_record(tmp_path, "2026120912", "GYX", rec)
    cfg = dict(stations={"GYX": dict(name="Gray, ME", lat=43.89, lon=-70.25)}, default_station="GYX")
    first = rebuild_index(tmp_path, cfg)
    text = (tmp_path / "index.json").read_text()
    again = rebuild_index(tmp_path, cfg)
    assert (tmp_path / "index.json").read_text() == text and again["updated"] == first["updated"]
    write_record(tmp_path, "2026121012", "GYX", rec)
    assert "2026121012" in rebuild_index(tmp_path, cfg)["stations"]["GYX"]["runs"]


# ------------------------------------------------------------------ GOES satellite check
def test_goes_scan_start_and_projection_roundtrip():
    from cloudsonde import goes
    s = goes.scan_start("ABI-L2-ACMC/2026/343/12/OR_ABI-L2-ACMC-M6_G19_s20263431201172_e20263431203545_c20263431204315.nc")
    assert s == datetime(2026, 12, 9, 12, 1, 17, tzinfo=timezone.utc)
    proj = goes.Proj({"perspective_point_height": [35786023.0], "semi_major_axis": [6378137.0],
                      "semi_minor_axis": [6356752.31414], "longitude_of_projection_origin": [-75.0]})
    x, y = proj.to_xy(43.89, -70.25)
    lat, lon = proj.to_latlon(np.array([x]), np.array([y]))
    assert abs(lat[0] - 43.89) < 1e-4 and abs(lon[0] + 70.25) < 1e-4


def test_goes_compare_flags_missed_and_hidden_bands():
    from cloudsonde import goes
    layers = [dict(base_agl=1600, top_agl=2000, prob=.9), dict(base_agl=5000, top_agl=6500, prob=.9)]
    blk = dict(cloud_frac=1.0, tops=dict(frac=dict(low=0.0, mid=1.0, high=0.0)))
    c = goes.compare(blk, layers, 1.0)
    assert c["cover"] == "agree" and c["bands"] == {"low": "hidden", "mid": "match"}      # low deck is under the mid deck
    blk2 = dict(cloud_frac=0.2, tops=dict(frac=dict(low=0.1, mid=0.1, high=0.8)))
    c2 = goes.compare(blk2, layers[:1], 0.9)
    assert c2["cover"] == "too_cloudy" and c2["bands"]["high"] == "missed"                # thin cirrus the profile did not show
    assert goes.compare(dict(cloud_frac=0.9), [], 0.0)["cover"] == "too_clear"


def test_sat_backfill_waits_for_the_scan_and_never_overwrites(monkeypatch, winter):
    from cloudsonde import fetch, goes
    rec = analyze(winter, {"lat": 43.89, "lon": -70.25, "name": "Gray"})
    rec["meta"]["valid"] = "2026-12-09T12:00:00Z"
    rec["meta"]["synthetic"] = False
    calls = []

    def fake(t, lat, lon, elev, radius, age):
        calls.append(t.hour)
        return dict(scan=t.isoformat(), age_min=1.0, radius_km=radius, n_pix=500, cloud_frac=0.5, clear_frac=0.5, cloudy_frac=0.4,
                    satellite="GOES-19", tops=dict(n=20, frac=dict(low=0.5, mid=0.5, high=0.0), p10=900, p50=2500, p90=4000))
    monkeypatch.setattr(goes, "sample", fake)
    cfg = {}
    morning = datetime(2026, 12, 9, 13, 40, tzinfo=timezone.utc)
    assert fetch.refresh_sat_in_record(rec, cfg, now=morning)
    assert calls == [12] and "am" in rec["sat"] and "pm" not in rec["sat"]               # afternoon scan not there yet
    assert not fetch.refresh_sat_in_record(rec, cfg, now=morning)                         # nothing new, no extra request
    evening = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)
    assert fetch.refresh_sat_in_record(rec, cfg, now=evening)
    assert calls == [12, 18] and rec["sat"]["pm"] and set(rec["sat"]["check"]) == {"am", "pm"}
    assert not fetch.refresh_sat_in_record(rec, cfg, now=evening) and calls == [12, 18]


def test_sat_miss_is_retried_until_the_give_up_time(monkeypatch, winter):
    from cloudsonde import fetch, goes
    rec = analyze(winter, {"lat": 43.89, "lon": -70.25, "name": "Gray"})
    rec["meta"].update(valid="2026-12-09T12:00:00Z", synthetic=False)
    monkeypatch.setattr(goes, "sample", lambda *a, **k: None)
    assert not fetch.refresh_sat_in_record(rec, {}, now=datetime(2026, 12, 9, 13, 0, tzinfo=timezone.utc))   # data lag: try again later
    assert fetch.refresh_sat_in_record(rec, {}, now=datetime(2026, 12, 9, 23, 0, tzinfo=timezone.utc))       # long past: record the miss
    assert rec["sat"]["am"] is None and rec["sat"]["pm"] is None


# ---------------------------------------------------------------- species, varieties, features
def _snd(rh_layers, t_nodes, wind, rh_bg=30.0, top=14000.0, dz=100.0):
    """Synthetic profile: RH slabs [(z0, z1, rh)], temperature nodes [(z, T)], wind(z) -> (dir, kt)."""
    from cloudsonde.parse import Sounding
    z = np.arange(0.0, top + 1.0, dz)
    t = np.interp(z, [a for a, _ in t_nodes], [b for _, b in t_nodes])
    rh = np.full_like(z, rh_bg)
    for z0, z1, v in rh_layers:
        rh[(z >= z0) & (z <= z1)] = v
    e = rh / 100.0 * 6.1094 * np.exp(17.625 * t / (243.04 + t))
    ln = np.log(e / 6.1094)
    td = 243.04 * ln / (17.625 - ln)
    w = np.array([wind(float(x)) for x in z])
    return Sounding("TST", datetime(2026, 12, 9, 12, tzinfo=timezone.utc), 1000.0 * np.exp(-z / 7600.0), z + 100.0, t, td, w[:, 0], w[:, 1], "test")


def _tags(snd, genus, lo=0.0, hi=1e9):
    """{tag id: score} for the layer overlapping [lo, hi] m AGL whose dominant genus is ``genus``."""
    rec = analyze(snd, dict(lat=44.0, lon=-70.0))
    for L in rec["layers"]:
        if L["base_agl"] <= hi and L["top_agl"] >= lo and max(L["genera"], key=L["genera"].get) == genus:
            return {t["id"]: t["score"] for t in L["tags"] if not t["default"]}, L, rec
    raise AssertionError(f"no {genus} layer in {[(L['base_agl'], L['top_agl'], L['genera']) for L in rec['layers']]}")


_COLD = [(0, 0.0), (4000, -16.0), (6500, -32.0), (14000, -60.0)]          # stable, but close to moist-adiabatic, through the 5-6.5 km layer


def test_undulatus_needs_shear_across_stable_air():
    sheared = lambda z: (260.0, float(np.interp(z, [4500, 6500], [40.0, 100.0])))
    steady = lambda z: (260.0, 60.0)
    tags, L, _ = _tags(_snd([(5000, 6500, 97.0)], _COLD, sheared), "as", 4000, 7000)
    assert tags.get("undulatus", 0) >= 0.4
    assert "Richardson" in next(t["why"] for t in L["tags"] if t["id"] == "undulatus")
    tags2, L2, _ = _tags(_snd([(5000, 6500, 97.0)], _COLD, steady), "as", 4000, 7000)
    assert tags2.get("undulatus", 0) < 0.25
    assert "undulatus" in L["label"] and "undulatus" not in (L2["label"] or "")


def test_lenticularis_needs_strong_flow_and_is_never_better_than_possible():
    t = [(0, 0.0), (3000, -12.0), (3500, -14.0), (14000, -60.0)]
    tags, _, _ = _tags(_snd([(3000, 3400, 98.0)], t, lambda z: (270.0, 55.0)), "ac", 2500, 4000)
    assert 0.25 <= tags.get("lenticularis", 0) <= 0.5
    calm, _, _ = _tags(_snd([(3000, 3400, 98.0)], t, lambda z: (270.0, 8.0)), "ac", 2500, 4000)
    assert "lenticularis" not in calm


def test_virga_needs_dry_air_below_the_base():
    t = [(0, 3.0), (5000, -28.0), (14000, -60.0)]
    wind = lambda z: (250.0, 20.0)
    dry, _, _ = _tags(_snd([(5000, 6500, 97.0)], t, wind, rh_bg=30.0), "as", 4500, 7000)
    humid, _, _ = _tags(_snd([(4000, 4950, 77.0), (5000, 6500, 97.0)], t, wind, rh_bg=30.0), "as", 4500, 7000)   # humid (but sub-85%) air under the base
    assert dry.get("virga", 0) >= 0.5 and humid.get("virga", 0) < 0.25


def test_radiatus_needs_steady_wind_through_a_capped_mixed_layer():
    t = [(0, 8.0), (1000, -1.5), (1400, -3.5), (1700, 0.5), (3000, -8.0), (14000, -60.0)]   # dry-adiabatic to 1 km, cloud, then a +4 C inversion
    steady = lambda z: (280.0, 22.0)
    veering = lambda z: (float(np.interp(z, [0, 1400], [200.0, 320.0])), 6.0)
    tags, _, _ = _tags(_snd([(1000, 1400, 97.0)], t, steady), "sc", 900, 1500)
    assert tags.get("radiatus", 0) >= 0.4
    weak, _, _ = _tags(_snd([(1000, 1400, 97.0)], t, veering), "sc", 900, 1500)
    assert weak.get("radiatus", 0) < 0.25


@pytest.mark.parametrize("fx", ["winter", "summer"])
def test_tags_are_well_formed(fx, request):
    from cloudsonde.varieties import TAGS
    r = analyze(request.getfixturevalue(fx), {"name": "x"}, tmax_c=12.0, tmax_source="test", synthetic=True)
    assert r["meta"]["tags_rev"] >= 1
    seen = list(r["layers"]) + [sc["cloud"] for sc in r["scenarios"] if sc["cloud"]]
    for item in seen:
        species = {}
        for t in item["tags"]:
            name, kind, abbr, genera = TAGS[t["id"]]
            assert t["kind"] == kind and t["genus"] in genera and 0.0 <= t["score"] <= 1.0 and t["why"]
            if kind == "species":
                species.setdefault(t["genus"], []).append(t["id"])
        assert all(len(v) == 1 for v in species.values()), species          # one species per genus
    json.dumps(r, allow_nan=False)


def test_label_names_likely_forms_and_hedges_possible_ones():
    from cloudsonde.rules import DEFAULT_RULES as R
    from cloudsonde.varieties import phrase
    tags = [dict(id="undulatus", kind="variety", genus="as", score=0.7, default=False, why=""),
            dict(id="virga", kind="feature", genus="as", score=0.65, default=False, why=""),
            dict(id="fluctus", kind="feature", genus="as", score=0.45, default=False, why=""),
            dict(id="opacus", kind="variety", genus="as", score=0.9, default=True, why=""),
            dict(id="translucidus", kind="variety", genus="as", score=0.9, default=False, why="")]
    assert phrase("altostratus", tags, "as", R) == "altostratus undulatus with virga (possibly fluctus)"
    assert phrase("altostratus", [], "as", R) == "altostratus"


def test_convective_tags_follow_glaciation_and_cape():
    from cloudsonde.rules import DEFAULT_RULES as R
    from cloudsonde.varieties import convective_tags, stability_profile
    from cloudsonde.layers import regular_grid
    snd = _snd([], [(0, 20.0), (14000, -60.0)], lambda z: (270.0, 12.0))
    g = regular_grid(snd, R)
    stab = stability_profile(g, R)
    base = dict(base_agl=1500.0, top_agl=11000.0, depth=9500.0, prob=0.9, cape=2500.0, top_t=-45.0)
    ids = {t["id"] for t in convective_tags(g, stab, base, dict(cb=0.8), dict(thermal_top_agl=2000.0), R)}
    assert {"capillatus", "incus"} <= ids
    young = dict(base, top_t=-12.0, cape=80.0, top_agl=6000.0)
    ids2 = {t["id"] for t in convective_tags(g, stab, young, dict(cb=0.8), dict(thermal_top_agl=2000.0), R)}
    assert "calvus" in ids2 and "incus" not in ids2 and "capillatus" not in ids2


def test_photo_fetcher_only_takes_files_named_for_the_variety(tmp_path):
    m = _load_fci()
    assert m.wanted({"id": "x"}, "Anything.jpg")
    c = {"id": "undulatus", "match": ["undulatus"]}
    assert m.wanted(c, "Altocumulus_undulatus_over_Berlin.jpg") and not m.wanted(c, "Altocumulus stratiformis.jpg")


def test_old_records_get_tags_backfilled_with_obs_kept(tmp_path, winter):
    from cloudsonde.fetch import backfill_tags
    rec = analyze(winter, dict(name="Gray", lat=43.89, lon=-70.25), tmax_c=5.0, tmax_source="NWS test")
    rec["obs"] = {"stations": [], "summary": {"n": 0}}
    old = json.loads(json.dumps(rec))
    old["meta"].pop("tags_rev")
    for L in old["layers"]:
        L.pop("tags"), L.pop("label")
    write_record(tmp_path, "2026120912", "GYX", old)
    assert backfill_tags(tmp_path) == 1
    new = json.loads((tmp_path / "runs" / "2026120912" / "GYX.json").read_text())
    assert new["meta"]["tags_rev"] >= 1 and new["meta"]["tmax_source"] == "NWS test" and "reanalyzed" in new["meta"]
    assert all("tags" in L for L in new["layers"]) and len(new["layers"]) == len(rec["layers"])
    assert backfill_tags(tmp_path) == 0                      # idempotent
