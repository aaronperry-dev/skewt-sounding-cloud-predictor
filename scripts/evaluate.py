"""Score the sounding-based layer detection against METAR/ASOS sky cover (and, with --sat, GOES satellite
cloud fraction and cloud-top bands) over a range of past days.

For each station-day the 12Z sounding is analysed with each candidate rule set and compared with the
mean sky cover (max of the reported layers, FEW=.19 SCT=.44 BKN=.75 OVC=1.0) of the stations within the
search radius.  Only cloud below 12,000 ft is compared, because that is what ASOS ceilometers see.

    PYTHONPATH=src python scripts/evaluate.py --start 20261125 --end 20261209 --stations GYX,CAR,ALB,OKX,BUF

Prints one table: for every rule set the mean absolute cover error, the bias (predicted - observed), and a
2x2 table for "mostly cloudy" (cover >= 0.6) so thresholds can be tuned on evidence rather than by eye.

With --sat a second table compares the predicted sky cover with the GOES-East cloud mask within 50 km of the
site, at 12Z (morning) and at --pm-hour (afternoon, using the profile's default afternoon high), and counts how
often a cloud-top band (low / mid / high) is seen from space but not predicted.  Add --no-metar to score only
against the satellite.  The satellite sees tops, not bases, and cannot see under a higher deck.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloudsonde import fetch, goes, metar      # noqa: E402
from cloudsonde.analyze import analyze         # noqa: E402
from cloudsonde.rules import DEFAULT_RULES     # noqa: E402

RULESETS = {
    "no capped-layer rule":          replace(DEFAULT_RULES, capped_rh_min=999.0),
    "capped, centre 80":             replace(DEFAULT_RULES, capped_center=80.0),
    "capped, centre 77":             replace(DEFAULT_RULES, capped_center=77.0),
    "capped, centre 83 (default)":   DEFAULT_RULES,
    "capped, min 68 / centre 77":    replace(DEFAULT_RULES, capped_rh_min=68.0, capped_center=77.0),
    "capped, drop 10 / inv 0.5":     replace(DEFAULT_RULES, capped_drop=10.0, capped_inv_c=0.5),
    "plain edge 80 / core 85":       replace(DEFAULT_RULES, capped_rh_min=999.0, rh_edge=80.0, rh_cloud=85.0),
}
BASE = "no capped-layer rule"


def _pm_layers(rec: dict) -> list[dict]:
    layers = list(rec["layers"])
    c = rec["scenarios"][rec["meta"]["default_scenario"]].get("cloud")
    if c and (c.get("prob") or 0) >= 0.5:
        layers.append(dict(base_agl=c["base_agl"], top_agl=c["top_agl"], prob=c["prob"]))
    return layers


def print_sat(sat_rows: dict, args) -> None:
    """Predicted cover vs GOES cloud fraction, plus how often each cloud-top band is seen but not predicted."""
    print(f"\nSatellite check (GOES cloud mask within 50 km; cloudy = fraction >= {args.cloudy}; 'agree' = within {goes.COVER_TOL:.2f})")
    print(f"{'rule set':32s} {'time':4s} {'n':>3s} {'MAE':>5s} {'bias':>6s} | {'hit':>4s} {'miss':>4s} {'false':>5s} {'corr.neg':>8s} | {'agree':>6s} | band cloud seen from space but not predicted (low/mid/high)")
    for name, rows in sat_rows.items():
        for j, label in enumerate(("12Z", f"{args.pm_hour}Z")):
            c = [r[j] for r in rows if r[j] and r[j].get("pred_cover") is not None]
            if not c:
                continue
            pred = np.array([x["pred_cover"] for x in c]); obs = np.array([x["sat_cover"] for x in c])
            oc, pc = obs >= args.cloudy, pred >= args.cloudy
            agree = np.mean([x.get("cover") == "agree" for x in c])
            missed = {b: sum(1 for x in c if (x.get("bands") or {}).get(b) == "missed") for b in goes.BANDS}
            nb = sum(1 for x in c if x.get("bands"))
            print(f"{name:32s} {label:4s} {len(c):3d} {np.mean(np.abs(pred - obs)):5.2f} {np.mean(pred - obs):+6.2f} | "
                  f"{int((oc & pc).sum()):4d} {int((oc & ~pc).sum()):4d} {int((~oc & pc).sum()):5d} {int((~oc & ~pc).sum()):8d} | {100 * agree:5.0f}% | "
                  + " / ".join(f"{missed[b]}" for b in goes.BANDS) + f"  of {nb}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--stations", default="GYX,CAR,ALB,OKX,BUF")
    ap.add_argument("--min-obs", type=int, default=3, help="need at least this many nearby reports")
    ap.add_argument("--cloudy", type=float, default=0.6)
    ap.add_argument("--sat", action="store_true", help="also score against GOES cloud mask / cloud tops")
    ap.add_argument("--pm-hour", type=int, default=18, help="UTC hour of the afternoon satellite scan")
    ap.add_argument("--no-metar", action="store_true", help="do not require METAR reports (use with --sat)")
    args = ap.parse_args()
    config = json.loads((ROOT / "config" / "config.json").read_text())
    catalog = metar.load_catalog(ROOT / "config" / "obs_stations.json")
    d0 = datetime.strptime(args.start, "%Y%m%d").replace(tzinfo=timezone.utc)
    d1 = datetime.strptime(args.end, "%Y%m%d").replace(tzinfo=timezone.utc)
    rows = {k: [] for k in RULESETS}
    sat_rows = {k: [] for k in RULESETS}
    days = n_days = 0
    d = d0
    while d <= d1:
        dt = d.replace(hour=12)
        for stn in [s.strip().upper() for s in args.stations.split(",")]:
            meta = dict(config["stations"][stn])
            try:
                snd = fetch.fetch_sounding(stn, dt, "iem")
            except Exception as exc:                                # noqa: BLE001
                print(f"{dt:%Y%m%d} {stn}: sounding failed ({exc})", file=sys.stderr)
                continue
            if snd is None:
                continue
            obs = None if args.no_metar else fetch.collect_obs(meta, dt, dict(obs=dict(use_tgftp=False)), catalog)
            have_obs = bool(obs) and len(obs["stations"]) >= args.min_obs
            if not have_obs and not args.sat:
                continue
            sat = {}
            if args.sat:
                for key, t in (("am", dt), ("pm", dt.replace(hour=args.pm_hour))):
                    try:
                        sat[key] = goes.sample(t, meta["lat"], meta["lon"], float(snd.z[0]), 50.0)
                    except Exception as exc:                        # noqa: BLE001
                        print(f"{dt:%Y%m%d} {stn}: GOES {key} failed ({exc})", file=sys.stderr)
                        sat[key] = None
            if not have_obs and not any(sat.values()):
                continue
            n_days += 1
            for name, rules in RULESETS.items():
                rec = analyze(snd, meta, rules=rules, obs=copy.deepcopy(obs) if have_obs else None)
                if args.sat:
                    k = rec["meta"]["default_scenario"]
                    cmp_am = goes.compare(sat["am"], rec["layers"], rec["scenarios"][0]["sky_cover"]) if sat.get("am") else None
                    cmp_pm = goes.compare(sat["pm"], _pm_layers(rec), rec["scenarios"][k]["sky_cover"]) if sat.get("pm") else None
                    sat_rows[name].append((cmp_am, cmp_pm))
                if not have_obs:
                    continue
                o = rec["obs"]
                rows[name].append((o["summary"]["obs_cover"], o["summary"]["pred_cover_low"], o["summary"]["n_match"] + o["summary"]["n_clear_ok"],
                                   o["summary"]["n_near"], o["summary"]["n_miss"] + o["summary"]["n_clear_miss"], o["summary"]["n"]))
            if have_obs:
                print(f"{dt:%Y%m%d} {stn}: {len(obs['stations'])} reports, obs cover {rows[BASE][-1][0]:.2f}, "
                      f"predicted {rows[BASE][-1][1]:.2f}", file=sys.stderr)
            if args.sat and sat.get("am"):
                c = sat_rows[BASE][-1][0] or {}
                print(f"{dt:%Y%m%d} {stn}: satellite 12Z {sat['am']['cloud_frac']:.2f} vs predicted {c.get('pred_cover')}"
                      + (f"; 18Z {sat['pm']['cloud_frac']:.2f}" if sat.get("pm") else ""), file=sys.stderr)
        d += timedelta(days=1)
        days += 1
    if args.sat:
        print_sat(sat_rows, args)
    if not any(rows.values()):
        return 0
    print(f"\n{n_days} station-days with >= {args.min_obs} nearby reports ({args.start}-{args.end}), cloudy = cover >= {args.cloudy}\n")
    print(f"{'rule set':32s} {'MAE':>5s} {'bias':>6s} | {'hit':>4s} {'miss':>4s} {'false':>5s} {'corr.neg':>8s} | {'agree':>6s} {'near':>5s} {'wrong':>6s}  (station verdicts)")
    for name, r in rows.items():
        if not r:
            continue
        a = np.array(r, dtype=float)
        obs_c, pred_c = a[:, 0], a[:, 1]
        oc, pc = obs_c >= args.cloudy, pred_c >= args.cloudy
        hit, miss, fa, cn = int((oc & pc).sum()), int((oc & ~pc).sum()), int((~oc & pc).sum()), int((~oc & ~pc).sum())
        tot = a[:, 5].sum()
        print(f"{name:32s} {np.mean(np.abs(pred_c - obs_c)):5.2f} {np.mean(pred_c - obs_c):+6.2f} | {hit:4d} {miss:4d} {fa:5d} {cn:8d} | "
              f"{100 * a[:, 2].sum() / tot:5.0f}% {100 * a[:, 3].sum() / tot:4.0f}% {100 * a[:, 4].sum() / tot:5.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
