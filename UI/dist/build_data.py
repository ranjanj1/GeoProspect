"""Build static data.js for the ThermalRank fast UI.

Reads the same datasets app.py loads, applies the same filters, pre-bins
heavy fields (gravity / magnetics), simplifies fault geometry, computes the
0.2 deg coverage grids and the KDE-separation samples. Emits a single
`data.js` defining `window.GP_DATA = {...}` so the static UI has zero runtime
Python dependency.

Run from project root:
    python UI/dist/build_data.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binned_statistic_2d

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "data.js"

LON_MIN, LON_MAX = -125, -102
LAT_MIN, LAT_MAX = 31, 49

AGE_REGEX = {
    "Holocene (latest Quat + historic)": r"latest Quaternary|historic",
    "Late Quaternary":                   r"^late Quaternary$",
    "Middle and late Quaternary":        r"middle and late",
    "Undifferentiated Quaternary":       r"undifferentiated",
    "Other":                             None,
}
AGE_KEYS = list(AGE_REGEX.keys())


def log(msg: str) -> None:
    print(f"[build_data] {msg}", flush=True)


def round_records(df: pd.DataFrame, dp: dict[str, int]) -> list[dict]:
    """Round numeric columns and emit list-of-dicts with NaN -> None."""
    df = df.copy()
    for col, p in dp.items():
        if col in df.columns:
            df[col] = df[col].round(p)
    recs = df.to_dict(orient="records")
    for r in recs:
        for k, v in r.items():
            if isinstance(v, float) and not np.isfinite(v):
                r[k] = None
    return recs


def grid_disp(lons, lats, vals, nx=120, ny=90):
    stat, le, ae, _ = binned_statistic_2d(lons, lats, vals, statistic="mean", bins=[nx, ny])
    lc = (le[:-1] + le[1:]) / 2
    ac = (ae[:-1] + ae[1:]) / 2
    LG, AG = np.meshgrid(lc, ac)
    mask = ~np.isnan(stat.T)
    return pd.DataFrame({"lon": LG[mask], "lat": AG[mask], "val": stat.T[mask]})


def main() -> None:
    t0 = time.time()
    log(f"project root: {ROOT}")

    # ── HF (equilibrium) ────────────────────────────────────────────────
    hf = (
        pd.read_csv(
            DATA / "heat/staging.smu_hf_view_materialized.csv",
            usecols=["latitude", "longitude", "heat_flow", "quality_code", "state"],
        )
        .dropna(subset=["heat_flow", "latitude", "longitude"])
        .query("quality_code in ['A','G','C','B'] and 0 < heat_flow < 500")
        .rename(columns={"longitude": "lon", "latitude": "lat"})
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .reset_index(drop=True)
    )
    hf["state"] = hf["state"].fillna("")
    log(f"HF: {len(hf):,}")

    # ── BHT ────────────────────────────────────────────────────────────
    bht = (
        pd.read_csv(
            DATA / "heat/staging.smu_bht_view_materialized.csv",
            usecols=["latitude", "longitude", "well_ave_hf", "quality"],
        )
        .dropna(subset=["well_ave_hf", "latitude", "longitude"])
        .query("quality != 'BHT-X' and 0 < well_ave_hf < 500")
        .rename(columns={"longitude": "lon", "latitude": "lat"})
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .reset_index(drop=True)
    )
    log(f"BHT: {len(bht):,}")

    # ── Gravity (pre-binned) ───────────────────────────────────────────
    grav_raw = (
        pd.read_csv(
            DATA / "gravity-geotiff/bouguer.xyz",
            sep=r"\s+", header=None, names=["lon", "lat", "mgal"],
        )
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .reset_index(drop=True)
    )
    grav = grid_disp(grav_raw["lon"], grav_raw["lat"], grav_raw["mgal"], nx=120, ny=90)
    grav = grav.rename(columns={"val": "mgal"})
    log(f"Gravity: {len(grav_raw):,} raw -> {len(grav):,} binned cells")

    # ── Magnetics (pre-binned, also subsample raw before bin) ─────────
    mag_raw = (
        pd.read_csv(
            DATA / "Faults/magnetic.xyz",
            sep=r"\s+", header=None, names=["lon", "lat", "nT"],
        )
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .iloc[::4]
        .reset_index(drop=True)
    )
    mag = grid_disp(mag_raw["lon"], mag_raw["lat"], mag_raw["nT"], nx=120, ny=90)
    mag = mag.rename(columns={"val": "nT"})
    log(f"Magnetics: {len(mag_raw):,} raw (x4 sub) -> {len(mag):,} binned cells")

    # ── Faults (age-categorized + simplified) ──────────────────────────
    fdf = (
        gpd.read_file(DATA / "Faults/Qfaults_GIS/SHP/Qfaults_US_Database.shp")
        .cx[LON_MIN:LON_MAX, LAT_MIN:LAT_MAX]
        .copy()
    )
    age_col = next((c for c in fdf.columns if "age" in c.lower()), None)
    if age_col:
        fdf = fdf.rename(columns={age_col: "age"})
        fdf["age_cat"] = "Other"
        for cat, regex in AGE_REGEX.items():
            if regex is None:
                continue
            mask = fdf["age"].astype(str).str.contains(regex, case=False, na=False, regex=True)
            fdf.loc[mask, "age_cat"] = cat
    else:
        fdf["age_cat"] = "Other"

    # Simplify geometry to cut vertex count. tolerance ~0.005 deg (~500 m).
    fdf["geometry"] = fdf.geometry.simplify(0.005, preserve_topology=False)

    # Compact encoding: per-age flat arrays of vertex pairs with NaN as
    # polyline break ("MoveTo"). Cuts ~5x vs the per-segment dict form.
    faults_compact: dict[str, list[float]] = {}
    seg_count = 0
    vert_count = 0
    for cat in AGE_KEYS:
        flat: list[float] = []
        sub = fdf[fdf["age_cat"] == cat]
        for geom in sub.geometry:
            if geom is None or geom.is_empty:
                continue
            parts = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
            for p in parts:
                xs, ys = p.xy
                if len(xs) < 2:
                    continue
                # filter degenerate (all identical) segments
                if max(xs) - min(xs) < 1e-4 and max(ys) - min(ys) < 1e-4:
                    continue
                if flat:
                    flat.append(None)  # break sentinel
                    flat.append(None)
                for x, y in zip(xs, ys):
                    flat.append(round(float(y), 4))
                    flat.append(round(float(x), 4))
                seg_count += 1
                vert_count += len(xs)
        faults_compact[cat] = flat
    log(f"Faults: {len(fdf):,} segments -> {seg_count:,} kept ({vert_count:,} verts, compact)")

    # ── Sites ──────────────────────────────────────────────────────────
    sites_df = (
        pd.read_csv(DATA / "known_sites/known_geothermal_sites.csv")
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .reset_index(drop=True)
    )
    sites_keep = ["name", "lat", "lon", "type", "state"]
    sites_df = sites_df[[c for c in sites_keep if c in sites_df.columns]].copy()
    sites_df["name"] = sites_df["name"].fillna("Unnamed").astype(str)
    sites_df["state"] = sites_df.get("state", pd.Series([""] * len(sites_df))).fillna("")
    # 1,395 of 1,694 low-temp sites have numeric "names" (flow ratios, not labels).
    # Replace those with a type-based fallback so the UI shows something readable.
    type_label = {
        "operating-power-plant":  "Operating geothermal site",
        "developing-power-plant": "Developing geothermal site",
        "low-temp-hydrothermal":  "Low-temp hydrothermal",
    }
    is_numeric = sites_df["name"].str.match(r"^-?\d+\.?\d*$")
    sites_df.loc[is_numeric, "name"] = sites_df.loc[is_numeric].apply(
        lambda r: f"{type_label.get(r.get('type'), 'Hydrothermal site')} ({r.get('state','')} {r['lat']:.2f}, {r['lon']:.2f})".strip(),
        axis=1,
    )
    log(f"Sites: {len(sites_df):,} ({int(is_numeric.sum()):,} numeric names relabeled)")

    # ── Scored grid (+ optional CNN merge) ────────────────────────────
    sg = pd.read_parquet(DATA / "processed/scored_grid.parquet")
    cnn_path = DATA / "processed/scored_grid_cnn.parquet"
    if cnn_path.exists():
        cnn = pd.read_parquet(cnn_path)[["lon", "lat", "cnn_score"]]
        sg = sg.merge(cnn, on=["lon", "lat"], how="left")
        sg["ensemble_score"] = (sg["score"] + sg["cnn_score"].fillna(0)) / 2
        log("CNN scores merged into scored_grid")
    log(f"Scored grid: {len(sg):,} cells")

    grid_cols = [
        "lon", "lat", "score", "cnn_score", "ensemble_score",
        "hf_mean", "hf_max", "hf_n",
        "bht_mean", "gravity_mean", "magnetics_mean",
        "fault_length_total", "fault_length_holocene",
        "dist_nearest_fault", "dist_nearest_holocene",
        "dist_to_nearest_site", "is_geothermal", "is_novel",
    ]
    grid_cols = [c for c in grid_cols if c in sg.columns]
    g = sg[grid_cols].copy()

    # Columnar emission — drops the repeated key names per row (~10x smaller
    # than orient='records' for 41K cells).
    grid_round = {
        "lat": 3, "lon": 3,
        "score": 4, "cnn_score": 4, "ensemble_score": 4,
        "hf_mean": 1, "hf_max": 1,
        "bht_mean": 1, "gravity_mean": 1, "magnetics_mean": 0,
        "fault_length_total": 2, "fault_length_holocene": 2,
        "dist_nearest_fault": 2, "dist_nearest_holocene": 2,
        "dist_to_nearest_site": 1,
    }
    grid_columnar: dict[str, list] = {}
    for c in grid_cols:
        s = g[c]
        if c in grid_round:
            s = s.round(grid_round[c])
        if s.dtype.kind == "f":
            arr = s.to_numpy()
            grid_columnar[c] = [None if not np.isfinite(v) else float(v) for v in arr]
        else:
            grid_columnar[c] = s.fillna(0).astype(int).tolist()

    # SHAP — top-3 features per high-score cell, indexed by row index.
    # Most cells (low score) are never inspected so we only ship explanations
    # where score > 0.03 OR is_geothermal == 1 OR dist_to_nearest_site < 100km.
    shap_cols = [c for c in sg.columns if c.startswith("shap_")]
    shap_payload: dict = {"feats": [], "by_idx": {}}
    if shap_cols:
        feat_names = [c[len("shap_"):] for c in shap_cols]
        shap_payload["feats"] = feat_names
        shap_arr = sg[shap_cols].fillna(0).to_numpy()
        score_arr = sg["score"].fillna(0).to_numpy()
        is_geo = sg.get("is_geothermal", pd.Series([0] * len(sg))).fillna(0).to_numpy()
        d2site = sg.get("dist_to_nearest_site", pd.Series([1e9] * len(sg))).fillna(1e9).to_numpy()
        keep_mask = (score_arr > 0.03) | (is_geo == 1) | (d2site < 100)
        for i in np.where(keep_mask)[0]:
            row = shap_arr[i]
            order = np.argsort(-np.abs(row))[:3]
            entries = [[int(j), round(float(row[j]), 3)] for j in order if row[j] != 0]
            if entries:
                shap_payload["by_idx"][int(i)] = entries
        log(f"SHAP: {len(shap_payload['by_idx']):,}/{len(sg):,} cells (score>0.03 or labeled or near-site)")

    # ── Coverage grids (0.2 deg, mirrors app.py:_cov) ─────────────────
    RES = 0.2
    lb = np.arange(LON_MIN, LON_MAX + RES, RES)
    ab = np.arange(LAT_MIN, LAT_MAX + RES, RES)
    lc = ((lb[:-1] + lb[1:]) / 2).round(3).tolist()
    ac = ((ab[:-1] + ab[1:]) / 2).round(3).tolist()

    def _gc(lons, lats):
        H, _, _ = np.histogram2d(np.asarray(lons), np.asarray(lats), bins=[lb, ab])
        return H.T  # rows=lat, cols=lon

    coverage = {
        "hf":    _gc(hf["lon"], hf["lat"]).astype(int).tolist(),
        "bht":   _gc(bht["lon"], bht["lat"]).astype(int).tolist(),
        "grav":  np.log1p(_gc(grav_raw["lon"], grav_raw["lat"])).round(2).tolist(),
        "sites": _gc(sites_df["lon"], sites_df["lat"]).astype(int).tolist(),
    }

    # ── KDE samples (same as app.py:240-256) ──────────────────────────
    gt = cKDTree(grav_raw[["lon", "lat"]].values)
    mt = cKDTree(mag_raw[["lon", "lat"]].values)
    ht = cKDTree(hf[["lon", "lat"]].values)

    sites_xy = sites_df[["lon", "lat"]].values
    sites_kde = {
        "gravity":   grav_raw["mgal"].values[gt.query(sites_xy)[1]].round(1).tolist(),
        "magnetics": mag_raw["nT"].values[mt.query(sites_xy)[1]].round(0).tolist(),
        "heat_flow": hf["heat_flow"].values[ht.query(sites_xy)[1]].round(1).tolist(),
    }

    rng = np.random.default_rng(42)
    rp = np.column_stack([
        rng.uniform(LON_MIN, LON_MAX, 5000),
        rng.uniform(LAT_MIN, LAT_MAX, 5000),
    ])
    random_kde = {
        "gravity":   grav_raw["mgal"].values[gt.query(rp)[1]].round(1).tolist(),
        "magnetics": mag_raw["nT"].values[mt.query(rp)[1]].round(0).tolist(),
        "heat_flow": hf["heat_flow"].values[ht.query(rp)[1]].round(1).tolist(),
    }
    log(f"KDE: {len(sites_kde['gravity']):,} site samples + {len(random_kde['gravity']):,} random")

    # ── Cities (search) ────────────────────────────────────────────────
    cities = [
        {"n": "Reno, NV",         "lat": 39.53, "lon": -119.81},
        {"n": "Las Vegas, NV",    "lat": 36.17, "lon": -115.14},
        {"n": "Salt Lake City, UT", "lat": 40.76, "lon": -111.89},
        {"n": "Denver, CO",       "lat": 39.74, "lon": -104.99},
        {"n": "Phoenix, AZ",      "lat": 33.45, "lon": -112.07},
        {"n": "Albuquerque, NM",  "lat": 35.08, "lon": -106.65},
        {"n": "Boise, ID",        "lat": 43.62, "lon": -116.20},
        {"n": "Portland, OR",     "lat": 45.52, "lon": -122.68},
        {"n": "Seattle, WA",      "lat": 47.61, "lon": -122.33},
        {"n": "San Francisco, CA","lat": 37.77, "lon": -122.42},
        {"n": "Los Angeles, CA",  "lat": 34.05, "lon": -118.24},
        {"n": "Sacramento, CA",   "lat": 38.58, "lon": -121.49},
        {"n": "Yellowstone",      "lat": 44.42, "lon": -110.59},
        {"n": "Mammoth Lakes, CA","lat": 37.64, "lon": -118.97},
    ]

    # ── Assemble + emit ────────────────────────────────────────────────
    payload = {
        "bounds": {"LON_MIN": LON_MIN, "LON_MAX": LON_MAX,
                   "LAT_MIN": LAT_MIN, "LAT_MAX": LAT_MAX},
        "AGE_KEYS": AGE_KEYS,
        "hf":   round_records(hf,   {"lat": 4, "lon": 4, "heat_flow": 1}),
        "bht":  round_records(bht,  {"lat": 4, "lon": 4, "well_ave_hf": 1}),
        "grav": round_records(grav, {"lat": 3, "lon": 3, "mgal": 1}),
        "mag":  round_records(mag,  {"lat": 3, "lon": 3, "nT": 0}),
        "faults": faults_compact,
        "sites":  round_records(sites_df, {"lat": 4, "lon": 4}),
        "grid":   grid_columnar,
        "shap":   shap_payload,
        "coverage": {
            "lons": lc, "lats": ac,
            **coverage,
        },
        "kde": {"random": random_kde, "sites": sites_kde},
        "cities": cities,
        "stats": {
            "hf": len(hf), "bht": len(bht),
            "grav_raw": len(grav_raw), "grav_binned": len(grav),
            "mag_raw": len(mag_raw), "mag_binned": len(mag),
            "faults_raw": int(len(fdf)), "faults_simplified": seg_count,
            "sites": len(sites_df), "grid": len(g),
        },
    }

    body = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    OUT.write_text(f"window.GP_DATA = {body};\n", encoding="utf-8")
    size_mb = OUT.stat().st_size / 1e6
    log(f"wrote {OUT}  ({size_mb:.2f} MB)")
    log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FAILED: {e!r}")
        sys.exit(1)
