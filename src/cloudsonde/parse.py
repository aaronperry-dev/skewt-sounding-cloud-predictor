"""Parsers for upper-air sounding text/JSON into a common ``Sounding`` object.

SPC "OBS" sounding text files (``.../exper/soundings/YYMMDDHH_OBS/XXX.txt``) use the
SHARPPy-style layout::

    %TITLE%
     GYX   261209/1200

       LEVEL       HGHT       TEMP       DWPT       WDIR       WSPD
    -------------------------------------------------------------------
    %RAW%
     1008.00,    125.00,     -4.10,     -6.20,    240.00,      8.00
     ...
    %END%

Columns: pressure (hPa), height (m MSL), temperature (C), dewpoint (C),
wind direction (deg), wind speed (kt). Missing values are ``-9999``.
The parser is deliberately tolerant (commas or whitespace, optional markers).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

MISSING_THRESHOLD = -9998.0


class SoundingParseError(ValueError):
    pass


@dataclass
class Sounding:
    station: str
    valid: datetime | None
    p: np.ndarray          # hPa, descending
    z: np.ndarray          # m MSL
    t: np.ndarray          # degC
    td: np.ndarray         # degC (NaN where humidity missing)
    wdir: np.ndarray       # deg
    wspd: np.ndarray       # kt
    source: str = "spc"
    notes: list[str] = field(default_factory=list)

    @property
    def sfc_z(self) -> float:
        return float(self.z[0])


_TITLE_RE = re.compile(r"^\s*([A-Za-z0-9]{3,5})\s+(\d{6})/(\d{4})")
_NUM_RE = re.compile(r"^[\s,+\-.\d eE]+$")


def _parse_valid(yymmdd: str, hhmm: str) -> datetime:
    return datetime(2000 + int(yymmdd[0:2]), int(yymmdd[2:4]), int(yymmdd[4:6]),
                    int(hhmm[0:2]), int(hhmm[2:4]), tzinfo=timezone.utc)


def _finish(station, valid, rows, source) -> Sounding:
    arr = np.array(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise SoundingParseError("sounding rows have too few columns")
    n = arr.shape[1]
    cols = {
        "p": arr[:, 0], "z": arr[:, 1], "t": arr[:, 2], "td": arr[:, 3],
        "wdir": arr[:, 4] if n > 4 else np.full(len(arr), np.nan),
        "wspd": arr[:, 5] if n > 5 else np.full(len(arr), np.nan),
    }
    for k, v in cols.items():
        v = v.copy()
        v[v <= MISSING_THRESHOLD] = np.nan
        cols[k] = v
    keep = np.isfinite(cols["p"]) & np.isfinite(cols["t"]) & np.isfinite(cols["z"])
    for k in cols:
        cols[k] = cols[k][keep]
    if len(cols["p"]) < 8:
        raise SoundingParseError(f"only {len(cols['p'])} usable levels")
    order = np.argsort(-cols["p"], kind="stable")
    for k in cols:
        cols[k] = cols[k][order]
    # drop duplicate pressures
    _, uniq = np.unique(-cols["p"], return_index=True)
    uniq = np.sort(uniq)
    for k in cols:
        cols[k] = cols[k][uniq]
    notes = []
    bad = np.isfinite(cols["td"]) & (cols["td"] > cols["t"])
    if bad.any():
        cols["td"][bad] = cols["t"][bad]
        notes.append(f"{int(bad.sum())} levels had dewpoint > temperature and were clamped")
    # heights must increase as pressure decreases
    if np.any(np.diff(cols["z"]) <= 0):
        keep = np.concatenate([[True], np.diff(cols["z"]) > 0])
        for k in cols:
            cols[k] = cols[k][keep]
        notes.append("non-monotonic heights removed")
    return Sounding(station=station, valid=valid, notes=notes, source=source, **cols)


def parse_spc_text(text: str, station: str | None = None) -> Sounding:
    """Parse an SPC sounding text file."""
    lines = text.splitlines()
    valid = None
    st = station
    for ln in lines[:12]:
        m = _TITLE_RE.match(ln)
        if m:
            st = st or m.group(1).upper()
            valid = _parse_valid(m.group(2), m.group(3))
            break
    start, end = 0, len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().upper() == "%RAW%":
            start = i + 1
        elif ln.strip().upper() == "%END%" and i > start:
            end = i
            break
    rows = []
    for ln in lines[start:end]:
        if not ln.strip() or not _NUM_RE.match(ln):
            continue
        parts = [x for x in re.split(r"[,\s]+", ln.strip()) if x]
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        if len(vals) >= 4:
            rows.append(vals[:6] + [np.nan] * (6 - len(vals[:6])))
    if not rows:
        raise SoundingParseError("no numeric sounding rows found")
    return _finish(st or "UNK", valid, rows, "spc")


def parse_iem_json(obj: dict, station: str | None = None) -> Sounding:
    """Parse the Iowa Environmental Mesonet ``/json/raob.py`` response."""
    profiles = obj.get("profiles") or []
    if not profiles:
        raise SoundingParseError("IEM response has no profiles")
    prof = profiles[0]
    valid = None
    if prof.get("valid"):
        valid = datetime.fromisoformat(prof["valid"].replace("Z", "+00:00"))
    rows = []
    for lv in prof.get("profile", []):
        def g(*keys):
            for k in keys:
                if lv.get(k) is not None:
                    return float(lv[k])
            return -9999.0
        rows.append([g("pres"), g("hght"), g("tmpc"), g("dwpc"), g("drct"), g("sknt")])
    if not rows:
        raise SoundingParseError("IEM profile is empty")
    st = station or (prof.get("station") or "UNK")
    st = st[1:] if len(st) == 4 and st.startswith("K") else st
    return _finish(st, valid, rows, "iem")
