"""GOES-East (ABI Level 2) cloud mask and cloud-top height around a sounding site.

A satellite looks DOWN, so it sees the top of the highest cloud and nothing beneath it. That makes it a good
check on three things the sounding alone can only guess at: how much of the sky near the site is cloudy at all,
whether there is cloud at the heights the profile says (as seen from above), and whether high cloud that the
profile misses (dry radiosonde humidity aloft) is really there.

Products (public NOAA buckets on AWS, no key needed; CONUS scan every 5 minutes):
  ABI-L2-ACMC   clear-sky mask, 2 km          (ACM: 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy)
  ABI-L2-ACHAC  cloud-top height, 10 km      (HT, metres; treated as above mean sea level)

Needs numpy and h5py. Everything here fails soft: callers treat a missing satellite block as "no check".
"""
from __future__ import annotations

import logging
import math
import re
import tempfile
import pathlib
from datetime import datetime, timedelta, timezone

import requests

log = logging.getLogger("cloudsonde.goes")

# Cloud-top bands (m above ground) used when comparing with the sounding's layers.
LOW_MAX_M = 2500.0
MID_MAX_M = 6500.0
BANDS = ("low", "mid", "high")

GOES_EAST_SWITCH = datetime(2025, 4, 8, tzinfo=timezone.utc)      # GOES-19 became GOES-East in April 2025


def bucket_for(t: datetime) -> str:
    return "noaa-goes19" if t >= GOES_EAST_SWITCH else "noaa-goes16"


def _http(url: str, **kw) -> requests.Response:
    last = None
    for i in range(3):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "cloud-sounding-viewer (github pages project)"}, **kw)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {url}")
            if r.status_code in (403, 404):
                break
        except requests.RequestException as exc:
            last = exc
    raise last  # type: ignore[misc]


_KEY_RE = re.compile(r"<Key>([^<]+)</Key>")
_START_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


def scan_start(key: str) -> datetime | None:
    m = _START_RE.search(key)
    if not m:
        return None
    y, doy, hh, mm, ss = (int(g) for g in m.groups())
    return datetime(y, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def list_keys(bucket: str, product: str, hour: datetime) -> list[str]:
    prefix = f"{product}/{hour.year}/{hour.timetuple().tm_yday:03d}/{hour.hour:02d}/"
    r = _http(f"https://{bucket}.s3.amazonaws.com/", params={"list-type": 2, "prefix": prefix, "max-keys": 100})
    return _KEY_RE.findall(r.text)


def nearest_key(bucket: str, product: str, t: datetime, max_age_min: float = 20.0) -> tuple[str, datetime] | None:
    """Scan whose mid-time is closest to `t` (looks in the hour before, of and after t)."""
    best = None
    for dh in (-1, 0, 1):
        hr = (t + timedelta(hours=dh)).replace(minute=0, second=0, microsecond=0)
        try:
            keys = list_keys(bucket, product, hr)
        except Exception as exc:                                  # noqa: BLE001
            log.debug("listing %s %s failed: %s", product, hr, exc)
            continue
        for k in keys:
            s = scan_start(k)
            if s is None or not k.endswith(".nc"):
                continue
            d = abs((s + timedelta(seconds=150) - t).total_seconds()) / 60.0
            if best is None or d < best[0]:
                best = (d, k, s)
    if best is None or best[0] > max_age_min:
        return None
    return best[1], best[2]


_cache: dict[str, str] = {}


def download(bucket: str, key: str) -> str:
    """Download one granule (cached for the life of the process: every station shares the same CONUS file)."""
    if key in _cache and pathlib.Path(_cache[key]).exists():
        return _cache[key]
    r = _http(f"https://{bucket}.s3.amazonaws.com/{key}")
    fd = tempfile.NamedTemporaryFile(prefix="goes_", suffix=".nc", delete=False)
    fd.write(r.content)
    fd.close()
    _cache[key] = fd.name
    while len(_cache) > 6:                                       # keep a handful (stations share files); drop the oldest
        old_key = next(iter(_cache))
        try:
            pathlib.Path(_cache.pop(old_key)).unlink()
        except OSError:
            pass
    return fd.name


# ------------------------------------------------------------------ geostationary projection (GOES-R PUG, vol. 3)
class Proj:
    def __init__(self, attrs):
        a = {k: float(attrs[k][0]) if hasattr(attrs[k], "__len__") else float(attrs[k]) for k in
             ("perspective_point_height", "semi_major_axis", "semi_minor_axis", "longitude_of_projection_origin")}
        self.H = a["perspective_point_height"] + a["semi_major_axis"]
        self.req, self.rpol = a["semi_major_axis"], a["semi_minor_axis"]
        self.lam0 = math.radians(a["longitude_of_projection_origin"])
        self.e2 = (self.req ** 2 - self.rpol ** 2) / self.req ** 2

    def to_xy(self, lat: float, lon: float) -> tuple[float, float]:
        phi, lam = math.radians(lat), math.radians(lon)
        phic = math.atan((self.rpol ** 2 / self.req ** 2) * math.tan(phi))
        rc = self.rpol / math.sqrt(1.0 - self.e2 * math.cos(phic) ** 2)
        sx = self.H - rc * math.cos(phic) * math.cos(lam - self.lam0)
        sy = -rc * math.cos(phic) * math.sin(lam - self.lam0)
        sz = rc * math.sin(phic)
        return math.asin(-sy / math.sqrt(sx * sx + sy * sy + sz * sz)), math.atan(sz / sx)

    def to_latlon(self, x, y):
        import numpy as np
        cx, sx_, cy, sy_ = np.cos(x), np.sin(x), np.cos(y), np.sin(y)
        a = sx_ ** 2 + cx ** 2 * (cy ** 2 + (self.req ** 2 / self.rpol ** 2) * sy_ ** 2)
        b = -2.0 * self.H * cx * cy
        c = self.H ** 2 - self.req ** 2
        disc = b * b - 4.0 * a * c
        ok = disc >= 0
        rs = (-b - np.sqrt(np.where(ok, disc, np.nan))) / (2.0 * a)
        sx = rs * cx * cy
        sy = -rs * sx_
        sz = rs * cx * sy_
        lat = np.degrees(np.arctan((self.req ** 2 / self.rpol ** 2) * sz / np.sqrt((self.H - sx) ** 2 + sy ** 2)))
        lon = np.degrees(self.lam0 - np.arctan(sy / (self.H - sx)))
        return lat, lon


def _haversine_km(lat1, lon1, lat2, lon2):
    import numpy as np
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _window(h5, var: str, lat: float, lon: float, radius_km: float):
    """Pixels of `var` within radius_km of (lat, lon): (values array, mask of selected pixels, window arrays)."""
    import numpy as np
    proj = Proj(h5["goes_imager_projection"].attrs)
    xs, ys = h5["x"], h5["y"]
    xv = xs[:].astype("f8") * float(xs.attrs["scale_factor"][0]) + float(xs.attrs["add_offset"][0])
    yv = ys[:].astype("f8") * float(ys.attrs["scale_factor"][0]) + float(ys.attrs["add_offset"][0])
    x0, y0 = proj.to_xy(lat, lon)
    dx = abs(float(xv[1] - xv[0]))                               # radians per pixel
    pix_km = dx * (proj.H - proj.req) / 1000.0                   # ~2 km (ACM) / ~10 km (ACHA) at the sub-point
    n = int(radius_km / max(pix_km * 0.6, 0.5)) + 3              # generous: pixels are larger than that off-nadir
    ix, iy = int(np.argmin(np.abs(xv - x0))), int(np.argmin(np.abs(yv - y0)))
    ia, ib = max(ix - n, 0), min(ix + n + 1, len(xv))
    ja, jb = max(iy - n, 0), min(iy + n + 1, len(yv))
    if not (xv.min() <= x0 <= xv.max() and yv.min() <= y0 <= yv.max()):
        return None                                              # site is outside the CONUS sector
    X, Y = np.meshgrid(xv[ia:ib], yv[ja:jb])
    la, lo = proj.to_latlon(X, Y)
    sel = _haversine_km(lat, lon, la, lo) <= radius_km
    arr = h5[var][ja:jb, ia:ib]
    return arr, sel


def read_cloud_mask(path: str, lat: float, lon: float, radius_km: float) -> dict | None:
    import h5py, numpy as np
    with h5py.File(path, "r") as h5:
        w = _window(h5, "ACM", lat, lon, radius_km)
        if w is None:
            return None
        acm, sel = w
        v = acm[sel]
        v = v[v <= 3]                                            # 255 = fill / off-scan
        if v.size < 20:
            return None
        return dict(n=int(v.size), cloud_frac=float(np.mean(v >= 2)), clear_frac=float(np.mean(v <= 1)),
                    cloudy_frac=float(np.mean(v == 3)))


def read_cloud_tops(path: str, lat: float, lon: float, radius_km: float, elev_m: float) -> dict | None:
    import h5py, numpy as np
    with h5py.File(path, "r") as h5:
        w = _window(h5, "HT", lat, lon, radius_km)
        if w is None:
            return None
        raw, sel = w
        qual = _window(h5, "DQF", lat, lon, radius_km)[0]       # same window, so same shape as `raw`
        sc = float(h5["HT"].attrs["scale_factor"][0])
        ok = sel & (raw != 65535) & (qual != 3)
        ht = raw[ok].astype("f8") * sc
        ht = ht - float(elev_m or 0.0)                           # to metres above the station's ground
        ht = ht[ht > 0]
        if ht.size < 3:
            return dict(n=int(ht.size), top_frac=None)
        frac = {"low": float(np.mean(ht < LOW_MAX_M)), "mid": float(np.mean((ht >= LOW_MAX_M) & (ht < MID_MAX_M))),
                "high": float(np.mean(ht >= MID_MAX_M))}
        return dict(n=int(ht.size), top_frac=frac,
                    top_p10=float(np.percentile(ht, 10)), top_p50=float(np.percentile(ht, 50)), top_p90=float(np.percentile(ht, 90)))


def sample(t: datetime, lat: float, lon: float, elev_m: float = 0.0, radius_km: float = 50.0,
           max_age_min: float = 20.0, bucket: str | None = None) -> dict | None:
    """Cloud fraction and cloud-top heights within radius_km of the site at the scan nearest `t`."""
    bucket = bucket or bucket_for(t)
    mk = nearest_key(bucket, "ABI-L2-ACMC", t, max_age_min)
    hk = nearest_key(bucket, "ABI-L2-ACHAC", t, max_age_min)
    if mk is None:
        return None
    mask = read_cloud_mask(download(bucket, mk[0]), lat, lon, radius_km)
    if mask is None:
        return None
    out = dict(scan=mk[1].isoformat().replace("+00:00", "Z"), age_min=round(abs((mk[1] + timedelta(seconds=150) - t).total_seconds()) / 60.0, 1),
               radius_km=radius_km, n_pix=mask["n"], cloud_frac=round(mask["cloud_frac"], 2), clear_frac=round(mask["clear_frac"], 2),
               cloudy_frac=round(mask["cloudy_frac"], 2), satellite=bucket.replace("noaa-", "").upper().replace("GOES", "GOES-"))
    if hk is not None:
        try:
            tops = read_cloud_tops(download(bucket, hk[0]), lat, lon, radius_km, elev_m)
        except Exception as exc:                                  # noqa: BLE001
            log.warning("cloud-top read failed: %s", exc)
            tops = None
        if tops and tops.get("top_frac"):
            out["tops"] = dict(n=tops["n"], frac={k: round(v, 2) for k, v in tops["top_frac"].items()},
                               p10=round(tops["top_p10"]), p50=round(tops["top_p50"]), p90=round(tops["top_p90"]))
    return out


# ------------------------------------------------------------------ comparison with the sounding analysis
COVER_TOL = 0.25            # predicted vs satellite cloud fraction closer than this = agree
BAND_PRESENT = 0.15         # a band "is seen" when at least this share of cloud-top pixels are in it


def layer_band(L: dict) -> str:
    mid = 0.5 * (float(L["base_agl"]) + float(L["top_agl"]))
    return "low" if mid < LOW_MAX_M else ("mid" if mid < MID_MAX_M else "high")


def compare(blk: dict, layers: list[dict], pred_cover: float | None, min_prob: float = 0.5) -> dict:
    """What the satellite says about the predicted sky. Satellites cannot see beneath a higher deck, so a
    predicted lower layer that is not seen is only called 'hidden' when higher cloud covers the site."""
    frac = blk.get("cloud_frac")
    out: dict = {"sat_cover": frac, "pred_cover": pred_cover}
    if frac is not None and pred_cover is not None:
        d = pred_cover - frac
        out["cover"] = "agree" if abs(d) <= COVER_TOL else ("too_cloudy" if d > 0 else "too_clear")
    tops = (blk.get("tops") or {}).get("frac")
    if tops:
        pred = {b: any(layer_band(L) == b and (L.get("prob") or 0) >= min_prob for L in layers) for b in BANDS}
        seen = {b: tops[b] >= BAND_PRESENT for b in BANDS}
        res = {}
        for i, b in enumerate(BANDS):
            above = any(seen[x] for x in BANDS[i + 1:])
            if pred[b] and seen[b]:
                res[b] = "match"
            elif seen[b] and not pred[b]:
                res[b] = "missed"
            elif pred[b] and not seen[b]:
                res[b] = "hidden" if above else "not_seen"
        out["bands"] = res
        out["pred_bands"] = [b for b in BANDS if pred[b]]
        out["seen_bands"] = [b for b in BANDS if seen[b]]
    return out


def sat_text(sat: dict) -> str:
    """One readable sentence for the front end / logs."""
    bits = []
    for key, name in (("am", "12Z"), ("pm", "PM")):
        b = (sat or {}).get(key)
        if not b:
            continue
        c = (sat.get("check") or {}).get(key) or {}
        s = f"{name}: satellite {round(b['cloud_frac'] * 100)}% cloudy"
        if c.get("pred_cover") is not None:
            s += f" vs {round(c['pred_cover'] * 100)}% predicted"
        bits.append(s)
    return "; ".join(bits)
