# Cloud Sounding Viewer

A GitHub Pages dashboard that reads the daily **12Z upper-air sounding**, interrogates it (skew-T, layer detection,
parcel theory) and predicts which **cloud types may be seen overhead** in the morning and afternoon, with photos.

* Back end: Python (`src/cloudsonde`, numpy only) runs in GitHub Actions and writes JSON to `docs/data/`.
* Front end: static HTML/JS in `docs/` (no build step, no libraries) served by GitHub Pages.

## Set up (once)

1. Create a repo (e.g. `cloud-sounding-viewer`), push this folder to `main`.
2. **Settings > Pages > Build and deployment > Source: GitHub Actions.**
3. **Actions > "Update soundings and deploy site" > Run workflow.** It runs the tests, downloads the cloud photos,
   fetches the soundings, commits the JSON, and deploys. After that it runs daily at about 13:40, 14:25 and 15:15 UTC.
4. Site: `https://<user>.github.io/<repo>/`. The amber **DEMO** badge disappears once real data is archived.

Edit `config/config.json` to change stations (`fetch_stations`), cycle (`12`), or archive length (`retention_runs`).
Station lat/lon are approximate and only used to look up the NWS forecast high.

## Data sources

* Primary: `https://www.spc.noaa.gov/exper/soundings/YYMMDDHH_OBS/XXX.txt`. The fetcher **checks SPC's robots.txt for its
  own user agent first**; if SPC disallows it, or the file is missing, it falls back to the Iowa Environmental Mesonet
  RAOB JSON API. A one-hour-old sounding is expected before the fetch succeeds, so later cron slots act as retries.
* Afternoon high: NWS forecast (api.weather.gov) when available, else a crude 850 hPa mixing estimate. The slider overrides it.

## Inversion-capped humid layers

Comparing against METAR showed that radiosonde humidity can peak at 80-85% inside a real stratocumulus deck. The `capped_*` settings in `src/cloudsonde/rules.py` keep a humid local maximum (>= 72% effective RH) as a probable layer when RH drops 15+ points within 600 m above it and an inversion caps it. `scripts/evaluate.py` scores such settings against observations; on 74 station-days (25 Nov - 9 Dec 2026, five northeast stations) it cut the cover bias from -0.08 to about -0.04 with no extra false alarms. That is a small sample from one regime, so treat the numbers as indicative.

## METAR / ASOS observations

For every sounding the fetcher also pulls surface reports from airports within `obs.radius_km` (default 120 km) whose time is within `obs.window_min` (default 60 min) of the sounding, and stores them in the same JSON file. Source: the Iowa Environmental Mesonet ASOS archive (any date, many stations per request). The NWS `tgftp` text files (e.g. `https://tgftp.nws.noaa.gov/data/observations/metar/stations/KIZG.TXT`) hold **only the latest report**, so they are used only as a fallback for stations the archive did not return while the sounding is still recent.

What the page does with them:

- Each cloud base (feet above the *station*) is converted to metres MSL and then to a **pressure level and environment temperature using the sounding**, so a mountain station such as KMWN (1,917 m) is placed correctly.
- It is tested against the moist layers detected in the sounding (inside, or within a height tolerance) and shown as a check mark in the table, as filled/hollow triangles on the sky column and skew-T, and as a "METAR check" chip.
- CB / TCU in the sky groups, and cloud types in the remarks (Canadian style `SC4AC2`), mark the matching cloud cards "in METAR".

Limits: a METAR names cloud *type* only for CB/TCU. ASOS ceilometers see only to 12,000 ft above the station, so an empty sky group means "no cloud below 12,000 ft", not a clear sky, and mid/high cloud is mostly absent.

```bash
PYTHONPATH=src python -m cloudsonde.fetch --obs-only      # (re)pull observations for archived records
PYTHONPATH=src python -m cloudsonde.fetch --no-obs        # skip them
PYTHONPATH=src python -m cloudsonde.fetch --refresh-stations   # rebuild config/obs_stations.json
```

To check the layer detection against the observations over past days (it prints agreement with several RH-threshold settings):

```bash
PYTHONPATH=src python scripts/evaluate.py --start 20261125 --end 20261209 --stations GYX,CAR,ALB,OKX,BUF
```

The station list (`config/obs_stations.json`, built from the IEM network GeoJSON files) is cached and committed by the workflow; it is rebuilt after 90 days. Settings live under `"obs"` in `config/config.json`. Records archived before this feature get observations added automatically on the next scheduled run.

## How the prediction works

See the "How it works" panel on the page. Short version: effective RH (water above -10 C, ice below) finds moist layers;
each layer is typed from height, temperature, thickness, in-layer lapse rate vs moist adiabat, capping inversion and
sub-cloud mixing. Daytime cumulus come from a mixed-layer parcel heated to the afternoon high (31 precomputed scenarios,
+0 to +30 F). All thresholds are in `src/cloudsonde/rules.py`; they are **heuristic defaults, not validated**. Tune them
against ASOS sky cover or webcams.

## Photos and licensing

Cards show real photographs from **Wikimedia Commons** (free licences only: CC0, public domain, CC BY, CC BY-SA),
downloaded by `scripts/fetch_cloud_images.py` with author and licence printed under each image. Photos from the
**WMO International Cloud Atlas are not bundled**: its copyright page limits copying to personal, non-commercial use and
forbids redistribution. Each card links to the matching Atlas page instead. To use Atlas photos, request permission from
publications@wmo.int. If a photo is missing, the card falls back to the Wikipedia lead image, then to a drawn illustration.

## Develop

```bash
pip install -r requirements.txt
python -m pytest -q tests                 # parser, thermo, cloud logic, fetch helpers
python scripts/build_demo.py              # rebuild the synthetic demo record
cd docs && python -m http.server 8000     # preview at http://localhost:8000
PYTHONPATH=src python -m cloudsonde.fetch --stations GYX --force   # real fetch (needs network)
```

`tests/fixtures/*.txt` are **synthetic** profiles in the SPC layout (invented, flagged as such), not observations.

## Light / dark mode

The page opens in light mode. The button in the top bar switches to dark mode and the choice is remembered in that browser (`localStorage`, key `csv-theme`). Page colours are CSS variables in `docs/style.css` (`:root` = light, `:root[data-theme="dark"]` = dark); the skew-T and sky-column drawings take their colours from the `PALS` table at the top of `docs/app.js` and are redrawn when you switch. The sky in the Sky overhead column stays a sky in both modes.

## Satellite check (GOES)

Each record also carries a `sat` block built from NOAA's public GOES-East ABI Level 2 products on AWS (no key): the **clear-sky mask** (`ABI-L2-ACMC`, 2 km) and the **cloud-top height** (`ABI-L2-ACHAC`, 10 km). Within 50 km of the sounding site it stores the cloudy fraction and the share of cloud tops that are low (< 2.5 km AGL), mid (2.5-6.5 km) or high, at the 12Z scan and at the afternoon scan (18Z, `sat.pm_hour_utc` in `config.json`). The page's *Satellite check* panel compares those with the predicted sky cover and layers and flags cloud tops the sounding did not show ("missed") or predicted layers hidden under a higher deck.

- The afternoon scan does not exist when the morning run is written, so the 21:17 UTC schedule (and every later run) fills it in; a record with both blocks costs nothing on later runs. `python -m cloudsonde.fetch --sat-only [--date YYYYMMDD] [--force]` does it by hand (workflow input `sat_only`).
- A satellite sees only the top of the highest cloud, so it cannot confirm or deny layers beneath it, and heights of thin or low cloud can be off by 1 km or more. Treat band differences as hints and cover differences as the firmer signal.
- Needs `h5py` (in `requirements.txt`). Everything fails soft: with no satellite data the panel says so and nothing else changes.
- `PYTHONPATH=src python scripts/evaluate.py --start 20261110 --end 20261209 --sat --no-metar` scores every rule set against the satellite over a date range (the afternoon prediction uses the profile's default high, not an NWS forecast).

## Species, varieties and features

Beyond the genus (stratocumulus, altostratus ...), each detected layer is scored for the finer WMO names
(`src/cloudsonde/varieties.py`; thresholds in `rules.py`):

| Form | Kind | Evidence used |
|---|---|---|
| undulatus | variety | Richardson number (shear against stability, ~400 m span) in stably stratified air; strongest for ac / as / cc |
| fluctus (Kelvin-Helmholtz billows) | feature | same, but Ri below ~0.25 |
| lenticularis | species | thin stable layer in strong flow; **needs terrain**, so it is never better than "possible" |
| floccus | species | weakly unstable thin mid layer over drier air |
| uncinus / fibratus / spissatus | species | shear in a cirrus layer / strong flow in cirrostratus / thick ice layer |
| radiatus (cloud streets) | variety | steady wind with little direction change through a capped, mixed boundary layer |
| opacus / translucidus | variety | layer thickness and expected cover (opacus is the ordinary case and is not shown) |
| virga | feature | thick, cold mid layer over drier air below its base |
| pannus | feature | thin low cloud under a deep nimbostratus / altostratus layer |
| calvus / capillatus, incus, pileus | species / feature | heated-parcel cloud top temperature, CAPE, moist air above the tower |

Each tag carries a score (0-1) that means *the chance of this form if the cloud is there*, capped well below 1,
because a radiosonde is one thin line through the atmosphere. 60% and up is named outright in labels, 40-60% as
"possibly". The page shows forms that reach 15% (combined with the chance of the cloud) as cards, in the sky
column labels (`AS und`, `SC rad`) and in the layer table.

**Honest status:** these are physically motivated rules, **not validated** against observations; the satellite
check cannot see wave patterns or streets. An early version flagged undulatus on over 80% of altostratus layers, so
the thresholds were tightened until, over 30 days (Nov-Dec 2026) of GYX / CAR / ALB / OKX / BUF 12Z soundings,
the shear-driven forms flag a minority of layers: undulatus "possible" or better on 4 of 6 altostratus, 3 of 12
altocumulus, 1 of 18 stratocumulus and 0 of 31 stratus layers; fluctus on 3 of 46 cirrus and 1 of 12 altocumulus
layers. Those samples are small and from a windy winter month, so treat them as a sanity check, not a skill score.
Gaps (perlucidus, lacunosus), asperitas, mammatus and arcus cannot be told from a profile and are not predicted.

Records archived before this existed are re-analysed from their stored sounding on the next run
(`backfill_tags`, only when `meta.tags_rev` is missing or older), keeping their METAR and satellite blocks.
`scripts/fetch_cloud_images.py` also downloads photos for these entries, accepting only files whose names contain
the variety's name (so, for example, "undulatus" never gets a random altocumulus photo); otherwise the page shows
a photo of the genus labelled as an example.
