"""Optional: today's forecast high from the NWS API, used as the default afternoon Tmax."""
from __future__ import annotations

import logging

import requests

log = logging.getLogger("cloudsonde.nws")
HEADERS = {"User-Agent": "cloudsonde/0.1 (personal weather dashboard)", "Accept": "application/geo+json"}


def forecast_high_c(lat: float, lon: float, valid, timeout: float = 15.0):
    """Return (tmax_c, label) for the daytime period that starts on the sounding's date, or None."""
    try:
        r = requests.get(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        url = r.json()["properties"]["forecast"]
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        periods = r.json()["properties"]["periods"]
    except Exception as exc:  # network, schema, rate limit...
        log.warning("NWS forecast unavailable: %s", exc)
        return None
    day = valid.strftime("%Y-%m-%d") if valid else None
    for per in periods:
        if not per.get("isDaytime"):
            continue
        if day and str(per.get("startTime", ""))[:10] != day:
            continue
        t = per.get("temperature")
        if t is None:
            continue
        c = (float(t) - 32.0) * 5.0 / 9.0 if per.get("temperatureUnit", "F") == "F" else float(t)
        return c, per.get("name", "daytime")
    return None
