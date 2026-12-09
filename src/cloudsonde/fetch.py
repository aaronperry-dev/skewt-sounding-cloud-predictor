"""Download soundings, analyze them, and write the JSON the web page reads.

Usage (from the repo root)::

    python -m cloudsonde.fetch                       # latest 12Z run for the configured stations
    python -m cloudsonde.fetch --date 20261209       # a specific day
    python -m cloudsonde.fetch --stations GYX,ALB --force
    python -m cloudsonde.fetch --obs-only            # re-pull METAR/ASOS for records already archived
    python -m cloudsonde.fetch --sat-only            # (re)fill the GOES cloud-mask / cloud-top check

Source order: the SPC text file (``--source spc``) is used only if SPC's robots.txt allows
this client; otherwise (or on failure) the Iowa Environmental Mesonet RAOB JSON API is used.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import shutil
import sys
import time
import urllib.robotparser
from datetime import datetime, timedelta, timezone

import requests

import numpy as np

from . import goes, metar, nws, verify
from . import varieties as vr
from .analyze import analyze
from .parse import Sounding, SoundingParseError, parse_iem_json, parse_spc_text

log = logging.getLogger("cloudsonde")
UA = "cloudsonde/0.1 (personal weather dashboard; +https://github.com/aaronperry-dev)"
SPC_BASE = "https://www.spc.noaa.gov/exper/soundings"
IEM_URL = "https://mesonet.agron.iastate.edu/json/raob.py"
AVAILABLE_AFTER = timedelta(minutes=55)   # SPC/IEM usually have a cycle ~1 h after nominal time


# ------------------------------------------------------------------ pure helpers
def resolve_run_time(cycle: int, now: datetime | None = None, date: str | None = None) -> datetime:
    """Nominal UTC time of the run to fetch."""
    now = now or datetime.now(timezone.utc)
    if date:
        d = datetime.strptime(date, "%Y%m%d")
        return datetime(d.year, d.month, d.day, cycle, tzinfo=timezone.utc)
    cand = datetime(now.year, now.month, now.day, cycle, tzinfo=timezone.utc)
    if now < cand + AVAILABLE_AFTER:
        cand -= timedelta(days=1)
    return cand


def spc_url(dt: datetime, station: str) -> str:
    return f"{SPC_BASE}/{dt:%y%m%d%H}_OBS/{station}.txt"


def run_id(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H")


def write_record(out_dir: pathlib.Path, rid: str, station: str, record: dict) -> pathlib.Path:
    path = out_dir / "runs" / rid / f"{station}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, separators=(",", ":"), allow_nan=False))
    return path


def is_real_record(path: pathlib.Path) -> bool:
    try:
        return not json.loads(path.read_text()).get("meta", {}).get("synthetic", False)
    except Exception:
        return False


def rebuild_index(out_dir: pathlib.Path, config: dict) -> dict:
    stations: dict[str, dict] = {}
    runs_dir = out_dir / "runs"
    for rdir in sorted(runs_dir.glob("*")) if runs_dir.exists() else []:
        for f in rdir.glob("*.json"):
            stn = f.stem
            meta = config.get("stations", {}).get(stn, {})
            ent = stations.setdefault(stn, dict(name=meta.get("name", stn), lat=meta.get("lat"), lon=meta.get("lon"), runs=[]))
            ent["runs"].append(rdir.name)
    for ent in stations.values():
        ent["runs"].sort(reverse=True)
    idx = dict(updated=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
               default_station=config.get("default_station", "GYX"), stations=dict(sorted(stations.items())))
    path = out_dir / "index.json"
    try:                      # keep the file (and its timestamp) untouched if nothing changed, so no-op runs make no commit
        old = json.loads(path.read_text())
        if {k: v for k, v in old.items() if k != "updated"} == {k: v for k, v in idx.items() if k != "updated"}:
            return old
    except (OSError, ValueError):
        pass
    path.write_text(json.dumps(idx, indent=1))
    return idx


def prune(out_dir: pathlib.Path, keep: int) -> list[str]:
    runs_dir = out_dir / "runs"
    if not runs_dir.exists():
        return []
    ids = sorted((d.name for d in runs_dir.iterdir() if d.is_dir()), reverse=True)
    removed = ids[keep:]
    for rid in removed:
        shutil.rmtree(runs_dir / rid, ignore_errors=True)
    return removed


def drop_synthetic_if_real_exists(out_dir: pathlib.Path) -> list[str]:
    """Remove the shipped demo (synthetic) records once any real observation is archived."""
    files = list((out_dir / "runs").glob("*/*.json")) if (out_dir / "runs").exists() else []
    if not any(is_real_record(f) for f in files):
        return []
    gone = []
    for f in files:
        if not is_real_record(f):
            f.unlink()
            gone.append(str(f.relative_to(out_dir)))
            if not any(f.parent.iterdir()):
                f.parent.rmdir()
    return gone


# ------------------------------------------------------------------ network
def _get(url: str, **kw) -> requests.Response:
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=30, **kw)
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


def spc_allowed(url: str) -> bool:
    """Honour robots.txt for this client."""
    base = "/".join(url.split("/")[:3])
    try:
        r = requests.get(base + "/robots.txt", headers={"User-Agent": UA}, timeout=20)
    except requests.RequestException as exc:
        log.warning("robots.txt unreachable (%s); treating SPC as not allowed this run", exc)
        return False
    if r.status_code == 404 or 400 <= r.status_code < 500 and r.status_code not in (401, 403, 429):
        return True
    if r.status_code != 200:
        return False
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(r.text.splitlines())
    return rp.can_fetch(UA, url)


def fetch_sounding(station: str, dt: datetime, source: str = "auto") -> Sounding | None:
    """Return a Sounding or None if no data is available (yet)."""
    if source in ("auto", "spc"):
        url = spc_url(dt, station)
        if spc_allowed(url):
            r = _get(url)
            if r.status_code == 200:
                try:
                    snd = parse_spc_text(r.text, station)
                    snd.notes.append(f"source: {url}")
                    return snd
                except SoundingParseError as exc:
                    log.warning("%s: SPC parse failed (%s)", station, exc)
            else:
                log.info("%s: SPC returned %s", station, r.status_code)
        else:
            log.warning("SPC robots.txt does not allow this client for %s; using IEM", url)
        if source == "spc":
            return None
    r = _get(IEM_URL, params={"ts": dt.strftime("%Y%m%d%H%M"), "station": "K" + station})
    if r.status_code != 200:
        return None
    try:
        snd = parse_iem_json(r.json(), station)
        snd.notes.append("source: Iowa Environmental Mesonet RAOB archive")
        return snd
    except (SoundingParseError, ValueError) as exc:
        log.info("%s: IEM has no usable profile (%s)", station, exc)
        return None


# ------------------------------------------------------------------ observations
OBS_DEFAULTS = dict(enabled=True, radius_km=120, max_stations=14, window_min=60, use_tgftp=True,
                    catalog="config/obs_stations.json")


def obs_settings(config: dict) -> dict:
    return {**OBS_DEFAULTS, **config.get("obs", {})}


def collect_obs(meta: dict, valid: datetime, config: dict, catalog: list[dict]) -> dict | None:
    """METAR/ASOS near the sounding site; never raises (observations are optional)."""
    cfg = obs_settings(config)
    if not cfg["enabled"] or meta.get("lat") is None or not catalog:
        return None
    try:
        block = metar.collect(meta["lat"], meta["lon"], valid, catalog, radius_km=float(cfg["radius_km"]),
                              limit=int(cfg["max_stations"]), window_min=int(cfg["window_min"]),
                              use_tgftp=bool(cfg["use_tgftp"]))
    except Exception as exc:                                    # noqa: BLE001
        log.warning("observations skipped: %s", exc)
        return None
    block.update(radius_km=float(cfg["radius_km"]), window_min=int(cfg["window_min"]),
                 fetched=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"))
    return block


def refresh_obs_in_record(record: dict, config: dict, catalog: list[dict]) -> bool:
    """Re-pull observations for an archived record using the profile stored in it."""
    m, S = record["meta"], record["sounding"]
    if not m.get("valid"):
        return False
    valid = datetime.fromisoformat(m["valid"].replace("Z", "+00:00"))
    block = collect_obs(m, valid, config, catalog)
    if block is None:
        return False
    z0 = float(m.get("station_elev_m") or 0.0)
    nan = float("nan")
    verify.annotate(block, S["p"], [z + z0 for z in S["z_agl"]], [nan if v is None else v for v in S["t"]],
                    [nan if v is None else v for v in S["td"]], record["layers"])
    record["obs"] = block
    return True


# ------------------------------------------------------------------ satellite (GOES) check
SAT_DEFAULTS = dict(enabled=True, radius_km=50, pm_hour_utc=18, max_age_min=20, pm_delay_min=30, give_up_hours=3)


def sat_settings(config: dict) -> dict:
    return {**SAT_DEFAULTS, **config.get("sat", {})}


def _pm_layers(record: dict) -> list[dict]:
    """Layers the afternoon scenario implies: the 12Z layers plus its convective cloud if that is likely."""
    layers = list(record.get("layers") or [])
    sc = record["scenarios"][record["meta"]["default_scenario"]]
    c = sc.get("cloud")
    if c and (c.get("prob") or 0) >= 0.5:
        layers.append(dict(base_agl=c["base_agl"], top_agl=c["top_agl"], prob=c["prob"]))
    return layers


def refresh_sat_in_record(record: dict, config: dict, now: datetime | None = None, force: bool = False) -> bool:
    """Add whichever GOES blocks (12Z, afternoon) can be filled now. Returns True when the record changed.

    A block is retried on later runs until it exists; after `give_up_hours` past its scan time a miss is
    recorded as null so old records are not re-queried forever (e.g. a site outside the CONUS sector)."""
    cfg = sat_settings(config)
    m = record["meta"]
    if not cfg["enabled"] or not m.get("valid") or m.get("lat") is None or m.get("synthetic"):
        return False
    now = now or datetime.now(timezone.utc)
    valid = datetime.fromisoformat(m["valid"].replace("Z", "+00:00"))
    times = {"am": valid, "pm": valid.replace(hour=int(cfg["pm_hour_utc"]), minute=0, second=0, microsecond=0)}
    sat = dict(record.get("sat") or {})
    changed = False
    for key, t in times.items():
        if key in sat and not force:
            continue
        if now < t + timedelta(minutes=float(cfg["pm_delay_min"] if key == "pm" else 15)):
            continue                                              # scan not available yet
        try:
            blk = goes.sample(t, m["lat"], m["lon"], float(m.get("station_elev_m") or 0.0), float(cfg["radius_km"]),
                              float(cfg["max_age_min"]))
        except Exception as exc:                                  # noqa: BLE001 - satellite data are optional
            log.warning("%s GOES %s check skipped: %s", m.get("station"), key, exc)
            blk = None
        if blk is None and now < t + timedelta(hours=float(cfg["give_up_hours"])):
            continue
        sat[key] = blk
        changed = True
    if not changed:
        return False
    sat.update(source="NOAA GOES ABI L2 (ACMC cloud mask, ACHAC cloud-top height)", radius_km=float(cfg["radius_km"]))
    try:
        chk = {}
        if sat.get("am"):
            chk["am"] = goes.compare(sat["am"], record["layers"], record["scenarios"][0].get("sky_cover"))
        if sat.get("pm"):
            chk["pm"] = goes.compare(sat["pm"], _pm_layers(record), record["scenarios"][m["default_scenario"]].get("sky_cover"))
        sat["check"] = chk
    except Exception as exc:                                      # noqa: BLE001
        log.warning("satellite comparison skipped: %s", exc)
    record["sat"] = sat
    return True


def backfill_sat(out: pathlib.Path, config: dict) -> int:
    """Fill missing satellite blocks in every archived record (the afternoon scan only exists hours after the
    morning run is written). Records that already have both blocks cost nothing."""
    n = 0
    for path in sorted((out / "runs").glob("*/*.json")):
        try:
            rec = json.loads(path.read_text())
            if refresh_sat_in_record(rec, config):
                write_record(out, path.parent.name, path.stem, rec)
                n += 1
                log.info("%s %s: satellite check updated (%s)", path.parent.name, path.stem, goes.sat_text(rec["sat"]))
        except Exception as exc:                                  # noqa: BLE001
            log.warning("%s: satellite backfill skipped: %s", path, exc)
    return n


def _sounding_from_record(rec: dict) -> Sounding:
    """Rebuild a Sounding from the arrays stored in an archived record (p >= 100 hPa, rounded)."""
    S, m = rec["sounding"], rec["meta"]
    f = lambda a: np.array([np.nan if x is None else x for x in a], dtype=float)
    return Sounding(m["station"], datetime.fromisoformat(m["valid"].replace("Z", "+00:00")), f(S["p"]),
                    f(S["z_agl"]) + float(m["station_elev_m"]), f(S["t"]), f(S["td"]), f(S["wdir"]), f(S["wspd"]), m.get("source") or "iem")


def reanalyze_record(rec: dict) -> dict:
    """Re-run the analysis on the sounding stored in a record, keeping its observations, satellite block and
    forecast high. Used to add fields that newer versions of the analysis produce (species/varieties)."""
    m = rec["meta"]
    new = analyze(_sounding_from_record(rec), dict(name=m.get("name"), lat=m.get("lat"), lon=m.get("lon"), source_url=m.get("source_url")),
                  tmax_c=m.get("tmax_c"), tmax_source=m.get("tmax_source"), synthetic=bool(m.get("synthetic")), obs=rec.get("obs"))
    new["meta"]["generated"] = m.get("generated") or new["meta"]["generated"]
    new["meta"]["reanalyzed"] = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    if rec.get("sat") is not None:
        new["sat"] = rec["sat"]
    return new


def backfill_tags(out: pathlib.Path) -> int:
    """Re-analyse archived records written before species/varieties existed (meta.tags_rev missing or older)."""
    n = 0
    for path in sorted((out / "runs").glob("*/*.json")):
        try:
            rec = json.loads(path.read_text())
            if (rec.get("meta") or {}).get("tags_rev", 0) >= vr.TAGS_REV or "sounding" not in rec:
                continue
            write_record(out, path.parent.name, path.stem, reanalyze_record(rec))
            n += 1
            log.info("%s %s: species/variety tags added", path.parent.name, path.stem)
        except Exception as exc:                                  # noqa: BLE001
            log.warning("%s: tag backfill skipped: %s", path, exc)
    return n


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/config.json")
    ap.add_argument("--out", default="docs/data")
    ap.add_argument("--cycle", type=int)
    ap.add_argument("--date", help="YYYYMMDD (UTC); default: latest available")
    ap.add_argument("--stations", help="comma-separated station ids; default from config")
    ap.add_argument("--source", choices=["auto", "spc", "iem"], default="auto")
    ap.add_argument("--force", action="store_true", help="re-fetch even if already archived")
    ap.add_argument("--no-nws", action="store_true", help="skip the NWS forecast-high lookup")
    ap.add_argument("--no-obs", action="store_true", help="skip the METAR/ASOS lookup")
    ap.add_argument("--obs-only", action="store_true", help="only (re)pull METAR/ASOS for records already archived")
    ap.add_argument("--no-sat", action="store_true", help="skip the GOES satellite check")
    ap.add_argument("--sat-only", action="store_true", help="only (re)fill the GOES check for records already archived")
    ap.add_argument("--refresh-stations", action="store_true", help="rebuild the cached METAR station list")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = json.loads(pathlib.Path(args.config).read_text())
    cycle = args.cycle if args.cycle is not None else int(config.get("cycle", 12))
    dt = resolve_run_time(cycle, date=args.date)
    rid = run_id(dt)
    stations = [s.strip().upper() for s in (args.stations or ",".join(config["fetch_stations"])).split(",") if s.strip()]
    out = pathlib.Path(args.out)
    log.info("run %s, stations %s", rid, ",".join(stations))

    catalog: list[dict] = []
    if obs_settings(config)["enabled"] and not args.no_obs:
        try:
            catalog = metar.load_catalog(pathlib.Path(obs_settings(config)["catalog"]), force=args.refresh_stations)
        except Exception as exc:                                # noqa: BLE001
            log.warning("METAR station list unavailable: %s", exc)

    if args.obs_only:
        n = 0
        for stn in stations:
            path = out / "runs" / rid / f"{stn}.json"
            if not path.exists():
                continue
            rec = json.loads(path.read_text())
            if refresh_obs_in_record(rec, config, catalog):
                write_record(out, rid, stn, rec)
                n += 1
                log.info("%s: observations updated (%d stations)", stn, len(rec["obs"]["stations"]))
        log.info("done: observations refreshed for %d records", n)
        return 0

    use_sat = sat_settings(config)["enabled"] and not args.no_sat
    if args.sat_only:
        n = 0
        for stn in stations:
            path = out / "runs" / rid / f"{stn}.json"
            if path.exists():
                rec = json.loads(path.read_text())
                if refresh_sat_in_record(rec, config, force=args.force):
                    write_record(out, rid, stn, rec)
                    n += 1
                    log.info("%s: satellite check updated (%s)", stn, goes.sat_text(rec["sat"]))
        log.info("done: satellite check refreshed for %d records", n)
        return 0

    ok = skipped = missing = 0
    for stn in stations:
        path = out / "runs" / rid / f"{stn}.json"
        if path.exists() and is_real_record(path) and not args.force:
            skipped += 1
            rec = json.loads(path.read_text())
            changed = False
            if catalog and not args.no_obs:                       # archived before observations existed (or none found yet)
                if not (rec.get("obs") or {}).get("stations") and refresh_obs_in_record(rec, config, catalog):
                    changed = True
                    log.info("%s: added observations to archived record (%d stations)", stn, len(rec["obs"]["stations"]))
            if changed:
                write_record(out, rid, stn, rec)
            continue
        try:
            snd = fetch_sounding(stn, dt, args.source)
        except Exception as exc:
            log.error("%s: fetch failed: %s", stn, exc)
            missing += 1
            continue
        if snd is None:
            log.warning("%s: no sounding available for %s yet", stn, rid)
            missing += 1
            continue
        meta = dict(config.get("stations", {}).get(stn, {}))
        meta["source_url"] = spc_url(dt, stn) if snd.source == "spc" else IEM_URL
        tmax = src = None
        if config.get("use_nws_forecast_high", True) and not args.no_nws and meta.get("lat") is not None:
            res = nws.forecast_high_c(meta["lat"], meta["lon"], snd.valid)
            if res:
                tmax, src = res[0], f"NWS forecast ({res[1]})"
        obs = None if args.no_obs else collect_obs(meta, snd.valid or dt, config, catalog)
        record = analyze(snd, meta, tmax_c=tmax, tmax_source=src, obs=obs)
        if use_sat:
            refresh_sat_in_record(record, config)
        write_record(out, rid, stn, record)
        ok += 1
        log.info("%s: wrote %s%s", stn, path, f" ({len(obs['stations'])} METAR stations)" if obs else "")
        time.sleep(1.0)      # be polite

    backfill_tags(out)
    if use_sat:
        backfill_sat(out, config)
    removed = prune(out, int(config.get("retention_runs", 30)))
    removed += drop_synthetic_if_real_exists(out)
    rebuild_index(out, config)
    log.info("done: %d written, %d already archived, %d unavailable, %d old runs pruned", ok, skipped, missing, len(removed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
