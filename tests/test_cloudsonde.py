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
