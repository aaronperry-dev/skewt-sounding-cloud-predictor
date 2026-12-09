"""Build the shipped DEMO record from the synthetic fixture (clearly flagged synthetic).

The first real scheduled run removes it automatically. Run from the repo root:
    python scripts/build_demo.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloudsonde.analyze import analyze            # noqa: E402
from cloudsonde.fetch import rebuild_index, write_record  # noqa: E402
from cloudsonde.parse import parse_spc_text       # noqa: E402

config = json.loads((ROOT / "config" / "config.json").read_text())
out = ROOT / "docs" / "data"
cases = [("tests/fixtures/GYX_synthetic_winter.txt", "2026120912", "GYX", 0.5)]
if "--with-summer" in sys.argv:       # local visual testing only
    cases.append(("tests/fixtures/ALB_synthetic_summer.txt", "2026070912", "ALB", 29.0))
for fixture, rid, stn, tmax in cases:
    snd = parse_spc_text((ROOT / fixture).read_text(), stn)
    meta = dict(config["stations"][stn]); meta["source_url"] = None
    rec = analyze(snd, meta, tmax_c=tmax, tmax_source="demo value", synthetic=True)
    write_record(out, rid, stn, rec)
    print("wrote", rid, stn)
rebuild_index(out, config)
