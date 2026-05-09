"""Download real known-geothermal-site datasets and merge them into a single labeled file.

Sources (all free, public):
  1. NREL — U.S. Operating Geothermal Power Plants (shapefile)
  2. NREL — U.S. Developing Geothermal Plants (shapefile)
  3. NREL/GDR — U.S. Low-Temperature Hydrothermal Resources (shapefile, submission 842)

Output:
  data/known_sites/known_geothermal_sites.csv
  data/known_sites/known_geothermal_sites.geojson

Each row is one site with columns:
  name, source, type, state, lat, lon

The "source" column tags which dataset the site came from so downstream code can
weight or filter (e.g., "operating" sites are higher-confidence positives than
"low-temp delineated areas").
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "known_sites" / "raw"
OUT_DIR = ROOT / "data" / "known_sites"

SOURCES = [
    {
        "key": "operating",
        "url": "https://www.nlr.gov/docs/libraries/gis/operating-geothermal-plants.zip",
        "type_label": "operating-power-plant",
    },
    {
        "key": "developing",
        "url": "https://www.nlr.gov/docs/libraries/gis/developing-geothermal-plants.zip",
        "type_label": "developing-power-plant",
    },
    {
        "key": "lowtemp",
        "url": "https://gdr.openei.org/files/842/us_low_temp_hydro_shps_080316.zip",
        "type_label": "low-temp-hydrothermal",
    },
]

USER_AGENT = "geoprospect-data-fetcher/1.0 (research; ranjanj1@umbc.edu)"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name}  ({dest.stat().st_size/1024:.0f} KB)")
        return
    print(f"  GET {url}")
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=60) as r:
        data = r.read()
    dest.write_bytes(data)
    print(f"  saved {dest.name}  ({len(data)/1024:.0f} KB)")


def unzip(zip_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    return sorted(out_dir.rglob("*.shp"))


def to_points(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Reproject to EPSG:4326 and reduce any non-point geometries to centroids."""
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    else:
        gdf = gdf.to_crs(4326)
    if not (gdf.geometry.geom_type == "Point").all():
        gdf = gdf.copy()
        gdf["geometry"] = gdf.geometry.centroid
    return gdf


def pick_name_col(cols: list[str]) -> str | None:
    for cand in ("PLANT_NAME", "NAME", "FEATURE", "Name", "name", "SITE_NAME", "PLANT", "RESOURCE"):
        if cand in cols:
            return cand
    return None


def pick_state_col(cols: list[str]) -> str | None:
    for cand in ("STATE", "State", "state", "ST", "STATE_ABBR"):
        if cand in cols:
            return cand
    return None


def harvest_shapefile(shp: Path, source_key: str, type_label: str) -> pd.DataFrame:
    gdf = gpd.read_file(shp)
    gdf = to_points(gdf)
    name_col = pick_name_col(list(gdf.columns))
    state_col = pick_state_col(list(gdf.columns))
    df = pd.DataFrame({
        "name":   gdf[name_col].astype(str) if name_col else f"{source_key}-{shp.stem}",
        "source": source_key,
        "type":   type_label,
        "state":  gdf[state_col].astype(str) if state_col else None,
        "lon":    gdf.geometry.x,
        "lat":    gdf.geometry.y,
        "src_shp": shp.name,
    })
    return df


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: list[pd.DataFrame] = []
    for src in SOURCES:
        print(f"\n=== {src['key']} ===")
        zip_path = RAW_DIR / f"{src['key']}.zip"
        try:
            download(src["url"], zip_path)
        except Exception as e:
            print(f"  FAILED to download {src['key']}: {e}", file=sys.stderr)
            continue

        try:
            extract_dir = RAW_DIR / src["key"]
            shapefiles = unzip(zip_path, extract_dir)
            print(f"  extracted {len(shapefiles)} shapefile(s)")
        except Exception as e:
            print(f"  FAILED to unzip {src['key']}: {e}", file=sys.stderr)
            continue

        for shp in shapefiles:
            try:
                df = harvest_shapefile(shp, src["key"], src["type_label"])
                print(f"  {shp.name}: {len(df)} rows, cols inferred name/state from shapefile")
                all_rows.append(df)
            except Exception as e:
                print(f"  FAILED to read {shp.name}: {e}", file=sys.stderr)

    if not all_rows:
        print("\nNo data downloaded — aborting.", file=sys.stderr)
        return 1

    combined = pd.concat(all_rows, ignore_index=True)
    combined = combined.dropna(subset=["lat", "lon"])
    combined = combined[(combined["lat"].between(20, 75)) & (combined["lon"].between(-170, -65))]

    csv_path = OUT_DIR / "known_geothermal_sites.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}  ({len(combined)} rows)")

    gdf = gpd.GeoDataFrame(
        combined,
        geometry=gpd.points_from_xy(combined["lon"], combined["lat"]),
        crs=4326,
    )
    gj_path = OUT_DIR / "known_geothermal_sites.geojson"
    gdf.to_file(gj_path, driver="GeoJSON")
    print(f"Wrote {gj_path}")

    print("\nBy source:")
    print(combined.groupby("source").size())
    print("\nBy state (top 10):")
    print(combined["state"].fillna("?").value_counts().head(10))

    return 0


if __name__ == "__main__":
    sys.exit(main())
