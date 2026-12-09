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
