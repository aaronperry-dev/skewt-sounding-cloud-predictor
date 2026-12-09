"""METAR / ASOS observations near a sounding site.

What a METAR does and does not say about clouds
-----------------------------------------------
* Sky condition is reported as *cover* (FEW/SCT/BKN/OVC) plus a *base height* in hundreds of
  feet above the station.  The only cloud *types* a US METAR names are ``CB`` and ``TCU``
  appended to a layer (``BKN030CB``).  Canadian and some manual reports add types in the
  remarks (``SC4AC2`` = 4/8 stratocumulus, 2/8 altocumulus); those are decoded when present.
* ASOS/AWOS ceilometers only see up to 12,000 ft (3.66 km) AGL, so mid and high cloud
  (altostratus, cirrus ...) is normally *absent* from the report even when it is there.
* Heights are above the *station*, so a mountain-top station such as KMWN (Mount Washington,
  1,917 m) is converted to MSL and then to a pressure level with the sounding.

Sources
-------
* IEM ASOS archive (``asos.py``): any time, many stations per request.  Primary source.
* NWS ``tgftp`` per-station text files: hold only the *latest* report (two lines: a
  ``YYYY/MM/DD HH:MM`` stamp, then the METAR), so they can only stand in when the requested
  time is still recent.
* IEM network GeoJSON: station list with coordinates and elevation, cached to
  ``config/obs_stations.json`` so the lookup is made once.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import pathlib
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import requests

log = logging.getLogger("cloudsonde.metar")

UA = "cloudsonde/0.1 (personal weather dashboard; +https://github.com/aaronperry-dev)"
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_NET = "https://mesonet.agron.iastate.edu/geojson/network/{net}.geojson"
TGFTP = "https://tgftp.nws.noaa.gov/data/observations/metar/stations/{icao}.TXT"

CEILOMETER_LIMIT_M = 3658.0           # 12,000 ft AGL: top of the ASOS laser ceilometer
FT = 0.3048
STATES = ("AL AR AZ CA CO CT DE FL GA IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ "
          "NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY DC").split()

COVER_FRAC = {"CLR": 0.0, "SKC": 0.0, "NCD": 0.0, "NSC": 0.0, "FEW": 0.19, "SCT": 0.44, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}
COVER_OKTAS = {"FEW": "1-2", "SCT": "3-4", "BKN": "5-7", "OVC": "8", "VV": "8"}
COVER_WORD = {"FEW": "few", "SCT": "scattered", "BKN": "broken", "OVC": "overcast", "VV": "sky obscured"}

WX_WORDS = {"DZ": "drizzle", "RA": "rain", "SN": "snow", "SG": "snow grains", "IC": "ice crystals", "PL": "ice pellets",
            "GR": "hail", "GS": "small hail", "UP": "unknown precip", "BR": "mist", "FG": "fog", "FU": "smoke", "VA": "volcanic ash",
            "DU": "dust", "SA": "sand", "HZ": "haze", "PY": "spray", "SQ": "squalls", "FC": "funnel cloud", "SS": "sandstorm",
            "DS": "duststorm", "PO": "dust whirls"}
WX_DESC = {"MI": "shallow", "BC": "patchy", "PR": "partial", "DR": "drifting", "BL": "blowing", "SH": "showers of",
           "TS": "thunderstorm with", "FZ": "freezing"}
_WX_RE = re.compile(r"^([-+]|VC)?(MI|BC|PR|DR|BL|SH|TS|FZ)?((?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS)+)$")
_SKY_RE = re.compile(r"^(FEW|SCT|BKN|OVC)(\d{3})(CB|TCU)?$")
_TYPE_RE = re.compile(r"(CI|CC|CS|AC|AS|NS|SC|ST|CU|CB|TCU|ACC|SF|CF|AF|NC)(\d)")
TYPE_TO_GENUS = {"CI": "ci", "CC": "cc", "CS": "cs", "AC": "ac", "AS": "as", "NS": "ns", "SC": "sc", "ST": "st",
                 "CU": "cu_med", "CB": "cb", "TCU": "cg", "ACC": "acc", "SF": "st", "CF": "cu_hum", "AF": "ac", "NC": "ns"}


# ------------------------------------------------------------------ data classes
@dataclass
class Obs:
    icao: str
    valid: datetime                      # UTC
    raw: str
    auto: bool = False
    wind_dir: int | None = None
    wind_kt: int | None = None
    gust_kt: int | None = None
    vis_sm: float | None = None
    wx: list[str] = field(default_factory=list)          # raw codes, e.g. "-RA", "BR"
    sky: list[dict] = field(default_factory=list)        # {cover, base_ft, type}
    vv_ft: int | None = None
    temp_c: float | None = None
    dew_c: float | None = None
    altim_inhg: float | None = None
    slp_hpa: float | None = None
    remark_types: list[dict] = field(default_factory=list)   # {code, genus, oktas}
    remark_flags: list[str] = field(default_factory=list)    # e.g. "CB DSNT W", "VIRGA"
    clear: bool = False

    @property
    def ceiling_ft(self) -> int | None:
        c = [s["base_ft"] for s in self.sky if s["cover"] in ("BKN", "OVC")]
        if self.vv_ft is not None:
            c.append(self.vv_ft)
        return min(c) if c else None


# ------------------------------------------------------------------ parsing
def _num_t(s: str) -> float:
    return -float(s[1:]) if s.startswith("M") else float(s)


def parse_metar(raw: str, valid: datetime | None = None) -> Obs:
    """Decode the parts of a METAR/SPECI that matter for clouds.  Never raises on odd tokens."""
    raw = " ".join(raw.replace("=", " ").split())
    body, _, rmk = raw.partition(" RMK ")
    toks = body.split()
    if toks and toks[0] in ("METAR", "SPECI"):
        toks = toks[1:]
    icao = toks[0] if toks else "????"
    if valid is None:
        m = re.search(r"\b(\d{2})(\d{2})(\d{2})Z\b", body)
        now = datetime.now(timezone.utc)
        if m:
            d, hh, mm = map(int, m.groups())
            base = now.replace(day=1)
            try:
                valid = base.replace(day=d, hour=hh, minute=mm, second=0, microsecond=0)
            except ValueError:
                valid = now
            if valid > now + timedelta(hours=2):         # report from the previous month
                valid = (base - timedelta(days=1)).replace(day=d, hour=hh, minute=mm, second=0, microsecond=0)
        else:
            valid = now
    o = Obs(icao=icao, valid=valid, raw=raw, auto="AUTO" in toks)

    for t in toks[2:]:
        m = re.match(r"^(VRB|\d{3})(\d{2,3})(?:G(\d{2,3}))?KT$", t)
        if m:
            o.wind_dir = None if m.group(1) == "VRB" else int(m.group(1))
            o.wind_kt = int(m.group(2))
            o.gust_kt = int(m.group(3)) if m.group(3) else None
            continue
        m = _SKY_RE.match(t)
        if m:
            o.sky.append(dict(cover=m.group(1), base_ft=int(m.group(2)) * 100, type=m.group(3)))
            continue
        m = re.match(r"^VV(\d{3})$", t)
        if m:
            o.vv_ft = int(m.group(1)) * 100
            continue
        if t in ("CLR", "SKC", "NCD", "NSC", "CAVOK"):
            o.clear = True
            continue
        m = re.match(r"^(M?\d{2})/(M?\d{2})?$", t)
        if m and o.temp_c is None:
            o.temp_c = _num_t(m.group(1))
            o.dew_c = _num_t(m.group(2)) if m.group(2) else None
            continue
        m = re.match(r"^A(\d{4})$", t)
        if m:
            o.altim_inhg = int(m.group(1)) / 100.0
            continue
        m = re.match(r"^Q(\d{4})$", t)
        if m:
            o.altim_inhg = int(m.group(1)) / 33.8639
            continue
        if _WX_RE.match(t) and not re.match(r"^\d", t):
            o.wx.append(t)

    # visibility: "10SM", "1/2SM", "1 1/2SM", "M1/4SM"; ICAO metres "9999"
    m = re.search(r"(?:^|\s)(M)?(?:(\d+)\s)?(?:(\d+)/(\d+)|(\d+))SM(?:\s|$)", body)
    if m:
        whole = float(m.group(2) or 0)
        frac = (float(m.group(3)) / float(m.group(4))) if m.group(3) else float(m.group(5) or 0)
        o.vis_sm = whole + frac
    else:
        m = re.search(r"\s(\d{4})(?:\s|$)", body)
        if m and 0 < int(m.group(1)) <= 9999:
            o.vis_sm = round(int(m.group(1)) / 1609.34, 2)

    # precise temperatures and SLP from remarks
    if rmk:
        m = re.search(r"\bT([01])(\d{3})([01])(\d{3})\b", rmk)
        if m:
            o.temp_c = (-1 if m.group(1) == "1" else 1) * int(m.group(2)) / 10.0
            o.dew_c = (-1 if m.group(3) == "1" else 1) * int(m.group(4)) / 10.0
        else:
            m = re.search(r"\bT([01])(\d{3})\b", rmk)
            if m:
                o.temp_c = (-1 if m.group(1) == "1" else 1) * int(m.group(2)) / 10.0
        m = re.search(r"\bSLP(\d{3})\b", rmk)
        if m:
            v = int(m.group(1)) / 10.0
            o.slp_hpa = v + (1000.0 if v < 50 else 900.0)
        for flag in re.findall(r"\b(?:CB|TCU|CBMAM|ACC|ACSL|CCSL|SCSL|VIRGA|LTG[A-Z]*)(?: (?:DSNT|VC|OHD|ALQDS|[NSEW]{1,2}\b(?: MOV [NSEW]{1,2}\b)?))*", rmk):
            o.remark_flags.append(flag.strip())
        for code, n in _TYPE_RE.findall(re.sub(r"\b(?:SLP|T|P|\d)\S*", " ", rmk)):
            if code in TYPE_TO_GENUS:
                o.remark_types.append(dict(code=code, genus=TYPE_TO_GENUS[code], oktas=int(n)))
    if o.vv_ft is None and any(s["cover"] == "OVC" and s["base_ft"] <= 0 for s in o.sky):
        o.vv_ft = 0
    return o


def wx_text(codes: list[str]) -> str:
    out = []
    for c in codes:
        m = _WX_RE.match(c)
        if not m:
            continue
        inten, desc, phen = m.groups()
        words = [WX_WORDS.get(phen[i:i + 2], phen[i:i + 2]) for i in range(0, len(phen), 2)]
        s = " and ".join(words)
        if desc:
            s = f"{WX_DESC[desc]} {s}"
        if inten == "-":
            s = "light " + s
        elif inten == "+":
            s = "heavy " + s
        elif inten == "VC":
            s += " in the vicinity"
        out.append(s)
    return ", ".join(out)


# ------------------------------------------------------------------ geometry
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def compass(deg: float) -> str:
    return ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"][int((deg + 11.25) // 22.5) % 16]


def nearest_stations(catalog: list[dict], lat: float, lon: float, radius_km: float = 120.0, limit: int = 14) -> list[dict]:
    """Catalog entries (id, lat, lon, ...) within the radius, nearest first, with dist/bearing added."""
    out = []
    for s in catalog:
        d = haversine_km(lat, lon, s["lat"], s["lon"])
        if d <= radius_km:
            out.append(dict(s, dist_km=round(d, 1), bearing=round(bearing_deg(lat, lon, s["lat"], s["lon"])),
                            compass=compass(bearing_deg(lat, lon, s["lat"], s["lon"]))))
    out.sort(key=lambda s: s["dist_km"])
    return out[:limit]


def icao_of(station_id: str) -> str | None:
    """IEM ids for US ASOS are the 3-letter FAA ids; the ICAO id is K + id.  Ids with digits have no ICAO id here."""
    if len(station_id) == 4 and station_id.isalpha():
        return station_id
    if len(station_id) == 3 and station_id.isalpha():
        return "K" + station_id
    return None


# ------------------------------------------------------------------ network
def _get(url: str, **kw) -> requests.Response:
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=45, **kw)
            if r.status_code in (404, 204):
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


def load_catalog(path: pathlib.Path, max_age_days: int = 90, force: bool = False) -> list[dict]:
    """Station list from the cache file; rebuilt from the IEM network GeoJSON files when missing or old."""
    if path.exists() and not force:
        try:
            data = json.loads(path.read_text())
            built = datetime.fromisoformat(data["built"].replace("Z", "+00:00"))
            if datetime.now(timezone.utc) - built < timedelta(days=max_age_days) and data.get("stations"):
                return data["stations"]
        except (ValueError, KeyError, OSError):
            pass
    stations: list[dict] = []
    failures = 0
    for st in STATES:
        net = f"{st}_ASOS"
        if failures >= 3:                       # network is down: stop instead of retrying 49 times
            log.warning("station list: giving up after repeated network errors")
            break
        try:
            r = _get(IEM_NET.format(net=net))
            failures = 0
            if r.status_code != 200:
                continue
            for f in r.json().get("features", []):
                pr, (lon, lat) = f.get("properties", {}), f["geometry"]["coordinates"][:2]
                if pr.get("online") is False:
                    continue
                stations.append(dict(id=pr.get("sid") or f.get("id"), name=(pr.get("sname") or "").title(),
                                     lat=round(float(lat), 4), lon=round(float(lon), 4),
                                     elev_m=round(float(pr.get("elevation") or 0.0), 0), state=st))
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            failures += isinstance(exc, requests.RequestException)
            log.warning("station list %s failed: %s", net, exc)
        time.sleep(0.2)
    if stations:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(built=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                                        source="Iowa Environmental Mesonet network GeoJSON", stations=stations),
                                   separators=(",", ":")))
        log.info("station catalog: %d stations cached to %s", len(stations), path)
    return stations


def parse_iem_csv(text: str) -> list[dict]:
    """Rows of ``station,valid,lon,lat,elevation,metar`` (``format=onlycomma``)."""
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        raw = (r.get("metar") or "").strip()
        if not raw or raw == "M":
            continue
        try:
            valid = datetime.strptime(r["valid"].strip(), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        rows.append(dict(id=r.get("station", "").strip(), valid=valid, raw=raw))
    return rows


def fetch_iem(ids: list[str], t0: datetime, t1: datetime) -> list[dict]:
    """All routine + special reports for the given stations between t0 and t1 (UTC)."""
    if not ids:
        return []
    params = [("station", i) for i in ids] + [
        ("data", "metar"), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("elev", "no"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", "3"), ("report_type", "4"),
        ("year1", t0.year), ("month1", t0.month), ("day1", t0.day), ("hour1", t0.hour), ("minute1", t0.minute),
        ("year2", t1.year), ("month2", t1.month), ("day2", t1.day), ("hour2", t1.hour), ("minute2", t1.minute)]
    r = _get(IEM_ASOS, params=params)
    return parse_iem_csv(r.text) if r.status_code == 200 else []


def fetch_tgftp(icao: str) -> dict | None:
    """Latest report from the NWS text file: line 1 ``YYYY/MM/DD HH:MM`` (UTC), line 2 the METAR."""
    r = _get(TGFTP.format(icao=icao))
    if r.status_code != 200:
        return None
    lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    try:
        valid = datetime.strptime(lines[0], "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return dict(valid=valid, raw=" ".join(lines[1:]))


# ------------------------------------------------------------------ collection
def collect(lat: float, lon: float, valid: datetime, catalog: list[dict], radius_km: float = 120.0,
            limit: int = 14, window_min: int = 60, use_tgftp: bool = True) -> dict:
    """Observations nearest in time to ``valid`` (within +-window_min) from stations within the radius.

    Returns ``{"stations": [...], "source": str, "notes": [...]}`` where each station entry holds
    the decoded Obs fields plus distance, bearing and station elevation.
    """
    near = nearest_stations(catalog, lat, lon, radius_km, limit * 2)
    notes: list[str] = []
    if not near:
        return dict(stations=[], source=None, notes=["no stations in the catalog within the search radius"])
    by_id = {s["id"]: s for s in near}
    t0, t1 = valid - timedelta(minutes=window_min + 5), valid + timedelta(minutes=window_min + 5)
    rows: list[dict] = []
    src = "Iowa Environmental Mesonet ASOS archive"
    try:
        rows = fetch_iem(list(by_id), t0, t1)
    except requests.RequestException as exc:
        notes.append(f"IEM archive unavailable ({exc.__class__.__name__})")
    got: dict[str, tuple[float, dict]] = {}
    for r in rows:
        s = by_id.get(r["id"])
        if not s:
            continue
        dt = abs((r["valid"] - valid).total_seconds()) / 60.0
        if dt > window_min:
            continue
        # prefer the report nearest in time; a routine METAR beats a SPECI at equal distance
        score = dt + (0.5 if r["raw"].startswith("SPECI") else 0.0)
        if s["id"] not in got or score < got[s["id"]][0]:
            got[s["id"]] = (score, r)

    # tgftp only has the newest report; use it only for stations IEM did not return, and only if it falls in the window
    if use_tgftp and datetime.now(timezone.utc) - valid < timedelta(hours=6):
        n = 0
        for s in near:
            if s["id"] in got or n >= 6:
                continue
            ic = icao_of(s["id"])
            if not ic:
                continue
            n += 1
            try:
                r = fetch_tgftp(ic)
            except requests.RequestException:
                continue
            if r and abs((r["valid"] - valid).total_seconds()) / 60.0 <= window_min:
                got[s["id"]] = (abs((r["valid"] - valid).total_seconds()) / 60.0, dict(r, id=s["id"]))
                src += " + NWS tgftp latest reports"
            time.sleep(0.3)

    out = []
    for sid, (_, r) in got.items():
        s = by_id[sid]
        o = parse_metar(r["raw"], r["valid"])
        o.valid = r["valid"]
        out.append(obs_to_dict(o, s, valid))
    out.sort(key=lambda d: d["dist_km"])
    out = out[:limit]
    if not out:
        notes.append(f"no METAR/ASOS reports found within +-{window_min} min of {valid:%H:%MZ} for stations within {radius_km:.0f} km")
    return dict(stations=out, source=src, notes=notes)


def obs_to_dict(o: Obs, s: dict, ref: datetime) -> dict:
    sky = [dict(cover=x["cover"], base_ft=x["base_ft"], type=x["type"],
                oktas=COVER_OKTAS[x["cover"]], word=COVER_WORD[x["cover"]]) for x in o.sky]
    if o.vv_ft is not None and not any(x["cover"] == "VV" for x in sky):
        sky.append(dict(cover="VV", base_ft=o.vv_ft, type=None, oktas="8", word=COVER_WORD["VV"]))
    return dict(
        id=s["id"], icao=icao_of(s["id"]) or o.icao, name=s.get("name"), lat=s["lat"], lon=s["lon"], elev_m=s.get("elev_m", 0.0),
        dist_km=s["dist_km"], bearing=s["bearing"], compass=s["compass"],
        valid=o.valid.isoformat().replace("+00:00", "Z"), dt_min=round((o.valid - ref).total_seconds() / 60.0),
        raw=o.raw, auto=o.auto, speci=o.raw.startswith("SPECI"),
        wind_dir=o.wind_dir, wind_kt=o.wind_kt, gust_kt=o.gust_kt, vis_sm=o.vis_sm,
        wx=o.wx, wx_text=wx_text(o.wx), sky=sky, clear=bool(o.clear and not sky), ceiling_ft=o.ceiling_ft,
        temp_c=o.temp_c, dew_c=o.dew_c, slp_hpa=o.slp_hpa, remark_types=o.remark_types, remark_flags=o.remark_flags,
    )
