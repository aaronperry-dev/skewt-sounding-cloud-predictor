"""Download openly-licensed cloud photographs from Wikimedia Commons into docs/img/clouds/.

For every cloud in docs/clouds.json this:
  1. asks Wikipedia for the cloud article's lead image, plus the other images in the article,
  2. walks those candidates (JPEG photos only, never video/diagrams) and reads each file's
     licence and author from Wikimedia Commons,
  3. keeps the first one with a free licence (CC0 / public domain / CC BY / CC BY-SA, no NC or ND), and
  4. saves an ~800 px JPEG plus author/licence info in docs/data/cloud_credits.json,
     which the web page prints under each photo.

WMO International Cloud Atlas photos are deliberately NOT used: its copyright page allows
personal, non-commercial copying only and forbids redistribution. The page links to the Atlas
instead (the "wmo" field in clouds.json).

Run from the repo root (needs network, e.g. a GitHub Actions runner):
    python scripts/fetch_cloud_images.py [--force]
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import re
import sys
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = "cloudsonde-dashboard/0.1 (personal weather dashboard; https://github.com/aaronperry-dev) python-requests"
WIKI = "https://en.wikipedia.org/w/api.php"
COMMONS = "https://commons.wikimedia.org/w/api.php"
MAX_CANDIDATES = 8
SKIP_WORDS = ("logo", "icon", "flag", "symbol", "map", "diagram", "chart", "commons-", "question", "stub", "edit-", "wiki")


def license_ok(short_name: str) -> bool:
    """True for CC0 / public domain / CC BY(-SA); False for NC, ND, fair-use or unknown."""
    s = (short_name or "").strip().lower()
    if not s or any(bad in s for bad in ("-nc", " nc", "-nd", " nd", "fair use", "non-free", "all rights")):
        return False
    return s.startswith(("cc0", "public domain", "pd", "cc by", "cc-by", "attribution"))


def is_photo_name(name: str) -> bool:
    n = name.lower()
    return n.endswith((".jpg", ".jpeg")) and not any(w in n for w in SKIP_WORDS)


def clean_html(v: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", v or ""))).strip()


def candidates(session, title):
    """Lead image first, then the other JPEG photos used in the article."""
    r = session.get(WIKI, params=dict(action="query", format="json", redirects=1, prop="pageimages|images",
                                      piprop="name", imlimit=60, titles=title), timeout=30)
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    names = []
    if page.get("pageimage"):
        names.append(page["pageimage"].replace("_", " "))
    for im in page.get("images", []):
        n = im["title"].split(":", 1)[-1]
        if n not in names:
            names.append(n)
    return [n for n in names if is_photo_name(n)][:MAX_CANDIDATES]


def file_meta(session, filename):
    r = session.get(COMMONS, params=dict(action="query", format="json", prop="imageinfo", iiprop="extmetadata|url",
                                         iiurlwidth=800, titles="File:" + filename), timeout=30)
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    info = (page.get("imageinfo") or [{}])[0]
    md = info.get("extmetadata", {})
    g = lambda k: clean_html(md.get(k, {}).get("value", ""))
    return dict(author=g("Artist") or "Unknown author", license=g("LicenseShortName"), license_url=g("LicenseUrl"),
                page=info.get("descriptionurl"), title=filename), info.get("thumburl")


def wanted(cloud, filename: str) -> bool:
    """Species/varieties/features list ``match`` words their photo file names must contain (e.g. "undulatus"),
    so a variety never gets a random lead image of its genus; the page then shows its genus photo instead."""
    words = [w.lower() for w in cloud.get("match", [])]
    return not words or any(w in filename.lower() for w in words)


def fetch_one(session, cloud, dest: pathlib.Path):
    """Return the credit dict for the first usable candidate (and write the JPEG), or None."""
    seen = set()
    names = []
    for title in [cloud["wiki"], *cloud.get("wiki_alt", [])]:
        try:
            cands = candidates(session, title)
        except Exception as exc:                                # noqa: BLE001
            print(f"  {cloud['id']}: {title}: {exc}")
            continue
        for n in cands:
            if n not in seen:
                seen.add(n)
                names.append(n)
    for filename in names:
        if not wanted(cloud, filename):
            continue
        meta, thumb = file_meta(session, filename)
        if not thumb or not license_ok(meta["license"]):
            print(f"  {cloud['id']}: skip {filename} (licence '{meta['license']}')")
            continue
        img = session.get(thumb, timeout=60)
        img.raise_for_status()
        if "jpeg" not in img.headers.get("content-type", ""):
            print(f"  {cloud['id']}: skip {filename} (not a JPEG)")
            continue
        dest.write_bytes(img.content)
        return meta
    return None


def is_stale(credit) -> bool:
    return not credit or not str(credit.get("title", "")).lower().endswith((".jpg", ".jpeg"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cat = json.loads((ROOT / "docs" / "clouds.json").read_text())
    catalog = [c for c in cat["clouds"] + cat.get("varieties", []) if c.get("photo", True)]
    out_dir = ROOT / "docs" / "img" / "clouds"
    out_dir.mkdir(parents=True, exist_ok=True)
    cred_path = ROOT / "docs" / "data" / "cloud_credits.json"
    credits = json.loads(cred_path.read_text()) if cred_path.exists() else {}
    s = requests.Session()
    s.headers["User-Agent"] = UA
    got = skipped = 0
    for c in catalog:
        dest = out_dir / f"{c['id']}.jpg"
        if dest.exists() and not is_stale(credits.get(c["id"])) and not args.force:
            skipped += 1
            continue
        try:
            meta = fetch_one(s, c, dest)
        except Exception as exc:
            print(f"  {c['id']}: failed ({exc})")
            continue
        if meta:
            credits[c["id"]] = meta
            got += 1
            print(f"  {c['id']}: {meta['title']} - {meta['author']} - {meta['license']}")
        else:
            credits.pop(c["id"], None)
            dest.unlink(missing_ok=True)       # never keep a stale, unlicensed or video-derived image
            print(f"  {c['id']}: no freely-licensed JPEG found; page will use its fallback")
        time.sleep(0.5)
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    cred_path.write_text(json.dumps(credits, indent=1, ensure_ascii=False))
    print(f"photos: {got} downloaded, {skipped} already present, {len(catalog) - got - skipped} fell back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
