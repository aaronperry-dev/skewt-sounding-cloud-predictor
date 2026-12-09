"""Score the sounding-based layer detection against METAR/ASOS sky cover over a range of past days.

For each station-day the 12Z sounding is analysed with each candidate rule set and compared with the
mean sky cover (max of the reported layers, FEW=.19 SCT=.44 BKN=.75 OVC=1.0) of the stations within the
search radius.  Only cloud below 12,000 ft is compared, because that is what ASOS ceilometers see.

    PYTHONPATH=src python scripts/evaluate.py --start 20261125 --end 20261209 --stations GYX,CAR,ALB,OKX,BUF

Prints one table: for every rule set the mean absolute cover error, the bias (predicted - observed), and a
2x2 table for "mostly cloudy" (cover >= 0.6) so thresholds can be tuned on evidence rather than by eye.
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

from cloudsonde import fetch, metar            # noqa: E402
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--stations", default="GYX,CAR,ALB,OKX,BUF")
    ap.add_argument("--min-obs", type=int, default=3, help="need at least this many nearby reports")
    ap.add_argument("--cloudy", type=float, default=0.6)
    args = ap.parse_args()
    config = json.loads((ROOT / "config" / "config.json").read_text())
    catalog = metar.load_catalog(ROOT / "config" / "obs_stations.json")
    d0 = datetime.strptime(args.start, "%Y%m%d").replace(tzinfo=timezone.utc)
    d1 = datetime.strptime(args.end, "%Y%m%d").replace(tzinfo=timezone.utc)
    rows = {k: [] for k in RULESETS}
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
            obs = fetch.collect_obs(meta, dt, dict(obs=dict(use_tgftp=False)), catalog)
            if not obs or len(obs["stations"]) < args.min_obs:
                continue
            n_days += 1
            for name, rules in RULESETS.items():
                rec = analyze(snd, meta, rules=rules, obs=copy.deepcopy(obs))
                o = rec["obs"]
                rows[name].append((o["summary"]["obs_cover"], o["summary"]["pred_cover_low"], o["summary"]["n_match"] + o["summary"]["n_clear_ok"],
                                   o["summary"]["n_near"], o["summary"]["n_miss"] + o["summary"]["n_clear_miss"], o["summary"]["n"]))
            print(f"{dt:%Y%m%d} {stn}: {len(obs['stations'])} reports, obs cover {rows[BASE][-1][0]:.2f}, "
                  f"predicted {rows[BASE][-1][1]:.2f}", file=sys.stderr)
        d += timedelta(days=1)
        days += 1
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
