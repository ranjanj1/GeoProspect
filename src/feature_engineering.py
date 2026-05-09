# src/feature_engineering.py
# Run from project root: python src/feature_engineering.py
# Output: data/processed/feature_matrix.parquet
#
# One row per 0.1° grid cell covering WUS.
# Features: heat flow stats, gravity, magnetics, fault density/distance, label.

import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

ROOT = Path(__file__).parent.parent
DATA = ROOT / 'data'
OUT  = ROOT / 'data' / 'processed'
OUT.mkdir(exist_ok=True)

LON_MIN, LON_MAX = -125, -102
LAT_MIN, LAT_MAX = 31, 49
GRID_RES      = 0.1   # degrees per cell
RADIUS_DEG    = 0.5   # aggregation radius (~50 km)
LABEL_RADIUS  = 0.05  # a cell is "positive" if a known site is within this

# ─── BUILD GRID ───────────────────────────────────────────────────────────────
lon_c = np.arange(LON_MIN + GRID_RES/2, LON_MAX, GRID_RES)
lat_c = np.arange(LAT_MIN + GRID_RES/2, LAT_MAX, GRID_RES)
LON_G, LAT_G = np.meshgrid(lon_c, lat_c)
grid = pd.DataFrame({'lon': LON_G.ravel(), 'lat': LAT_G.ravel()})
G = grid[['lon', 'lat']].values
print(f"Grid: {len(grid):,} cells  ({len(lon_c)} lon × {len(lat_c)} lat)")

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("Loading data...", flush=True)

hf = (pd.read_csv(DATA / 'heat/staging.smu_hf_view_materialized.csv',
       usecols=['latitude','longitude','heat_flow','quality_code'])
      .dropna(subset=['heat_flow','latitude','longitude'])
      .query("quality_code in ['A','G','C','B'] and 0 < heat_flow < 500")
      .rename(columns={'longitude':'lon','latitude':'lat'})
      .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
      .reset_index(drop=True))

bht = (pd.read_csv(DATA / 'heat/staging.smu_bht_view_materialized.csv',
        usecols=['latitude','longitude','well_ave_hf','quality'])
       .dropna(subset=['well_ave_hf','latitude','longitude'])
       .query("quality != 'BHT-X' and 0 < well_ave_hf < 500")
       .rename(columns={'longitude':'lon','latitude':'lat'})
       .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
       .reset_index(drop=True))

grav = (pd.read_csv(DATA / 'gravity-geotiff/bouguer.xyz',
         sep=r'\s+', header=None, names=['lon','lat','mgal'])
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .reset_index(drop=True))

mag = (pd.read_csv(DATA / 'Faults/magnetic.xyz',
        sep=r'\s+', header=None, names=['lon','lat','nT'])
       .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
       .reset_index(drop=True))

faults_gdf = (gpd.read_file(DATA / 'Faults/Qfaults_GIS/SHP/Qfaults_US_Database.shp')
              .cx[LON_MIN:LON_MAX, LAT_MIN:LAT_MAX].copy())
_age_col = next((c for c in faults_gdf.columns if 'age' in c.lower()), None)
if _age_col:
    faults_gdf['is_holocene'] = faults_gdf[_age_col].astype(str).str.contains(
        'latest Quaternary|historic', case=False, na=False)
else:
    faults_gdf['is_holocene'] = False

sites = (pd.read_csv(DATA / 'known_sites/known_geothermal_sites.csv')
         .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
         .reset_index(drop=True))

print(f"  HF={len(hf):,}  BHT={len(bht):,}  Grav={len(grav):,}  "
      f"Mag={len(mag):,}  Faults={len(faults_gdf):,}  Sites={len(sites):,}")

# ─── FAULT PREPROCESSING ──────────────────────────────────────────────────────
print("Processing fault geometries...", flush=True)

# Compute segment length in km using UTM projection
faults_proj = faults_gdf.to_crs('EPSG:32611')
faults_gdf['length_km'] = faults_proj.geometry.length / 1000
faults_gdf['cx'] = faults_gdf.geometry.centroid.x
faults_gdf['cy'] = faults_gdf.geometry.centroid.y
faults_clean = faults_gdf[['cx','cy','length_km','is_holocene']].dropna().reset_index(drop=True)

holo = faults_clean[faults_clean['is_holocene']].reset_index(drop=True)
print(f"  All segments: {len(faults_clean):,}  Holocene: {len(holo):,}")

fault_tree = cKDTree(faults_clean[['cx','cy']].values)
holo_tree  = cKDTree(holo[['cx','cy']].values) if len(holo) else None

# ─── BUILD KDTREES ────────────────────────────────────────────────────────────
hf_tree    = cKDTree(hf[['lon','lat']].values)
bht_tree   = cKDTree(bht[['lon','lat']].values)
grav_tree  = cKDTree(grav[['lon','lat']].values)
mag_tree   = cKDTree(mag[['lon','lat']].values)
sites_tree = cKDTree(sites[['lon','lat']].values)

# ─── COMPUTE FEATURES ─────────────────────────────────────────────────────────
print(f"Computing features for {len(grid):,} cells...", flush=True)

# Helper: radius query → aggregate
def _radius_agg(tree, values, G, r, aggs):
    results = tree.query_ball_point(G, r=r, workers=-1)
    out = {}
    for agg in aggs:
        if agg == 'mean':
            out['mean'] = np.array([values[idx].mean() if len(idx) else np.nan for idx in results])
        elif agg == 'max':
            out['max']  = np.array([values[idx].max()  if len(idx) else np.nan for idx in results])
        elif agg == 'n':
            out['n']    = np.array([len(idx) for idx in results], dtype=float)
        elif agg == 'sum':
            out['sum']  = np.array([values[idx].sum()  if len(idx) else 0.0    for idx in results])
    return out, results

# 1. Equilibrium heat flow
print("  [1/7] Heat flow...", flush=True)
hf_agg, _ = _radius_agg(hf_tree, hf['heat_flow'].values, G, RADIUS_DEG,
                         ['mean', 'max', 'n'])

# 2. BHT
print("  [2/7] BHT...", flush=True)
bht_agg, _ = _radius_agg(bht_tree, bht['well_ave_hf'].values, G, RADIUS_DEG, ['mean'])

# 3. Gravity (nearest cell — already a dense grid, no radius needed)
print("  [3/7] Gravity...", flush=True)
_, gi = grav_tree.query(G, k=1, workers=-1)
gravity_mean = grav['mgal'].values[gi]

# 4. Magnetics (nearest cell)
print("  [4/7] Magnetics...", flush=True)
_, mi = mag_tree.query(G, k=1, workers=-1)
magnetics_mean = mag['nT'].values[mi]

# 5. Fault density (total and Holocene length within radius)
print("  [5/7] Fault density...", flush=True)
fault_results = fault_tree.query_ball_point(G, r=RADIUS_DEG, workers=-1)
fl_all   = faults_clean['length_km'].values
fl_holo  = faults_clean['is_holocene'].values

fault_length_total    = np.zeros(len(G))
fault_length_holocene = np.zeros(len(G))
for i, idx in enumerate(fault_results):
    if idx:
        idx_arr = np.asarray(idx)
        fault_length_total[i]    = fl_all[idx_arr].sum()
        fault_length_holocene[i] = fl_all[idx_arr][fl_holo[idx_arr]].sum()

# 6. Distance to nearest fault / Holocene fault (degrees → km)
print("  [6/7] Fault distances...", flush=True)
fd_deg, _ = fault_tree.query(G, k=1, workers=-1)
dist_nearest_fault = fd_deg * 111.0

if holo_tree is not None:
    hd_deg, _ = holo_tree.query(G, k=1, workers=-1)
    dist_nearest_holocene = hd_deg * 111.0
else:
    dist_nearest_holocene = np.full(len(G), np.nan)

# 7. Labels and distance to known sites
print("  [7/7] Labels...", flush=True)
site_results = sites_tree.query_ball_point(G, r=LABEL_RADIUS, workers=-1)
is_geothermal = np.array([1 if idx else 0 for idx in site_results])

sd_deg, _ = sites_tree.query(G, k=1, workers=-1)
dist_to_nearest_site = sd_deg * 111.0

# ─── ASSEMBLE FEATURE MATRIX ──────────────────────────────────────────────────
feat = grid.copy()
feat['hf_mean']               = hf_agg['mean']
feat['hf_max']                = hf_agg['max']
feat['hf_n']                  = hf_agg['n']
feat['bht_mean']              = bht_agg['mean']
feat['gravity_mean']          = gravity_mean
feat['magnetics_mean']        = magnetics_mean
feat['fault_length_total']    = fault_length_total
feat['fault_length_holocene'] = fault_length_holocene
feat['dist_nearest_fault']    = dist_nearest_fault
feat['dist_nearest_holocene'] = dist_nearest_holocene
feat['dist_to_nearest_site']  = dist_to_nearest_site
feat['is_geothermal']         = is_geothermal

# ─── SAVE ─────────────────────────────────────────────────────────────────────
out_path = OUT / 'feature_matrix.parquet'
feat.to_parquet(out_path, index=False)

n_pos  = feat['is_geothermal'].sum()
n_tot  = len(feat)
n_null = feat.isnull().sum()

print(f"\nSaved → {out_path}")
print(f"  Rows: {n_tot:,}  |  Positives: {n_pos:,} ({n_pos/n_tot*100:.1f}%)  |  Negatives: {n_tot-n_pos:,}")
print(f"\nNull counts per feature:")
print(n_null[n_null > 0].to_string() if n_null.any() else "  none")
print(f"\nFeature summary:")
print(feat.drop(columns=['lon','lat','is_geothermal']).describe().round(2).to_string())

if __name__ == '__main__':
    pass  # all logic runs at import / top level for pipeline compatibility
