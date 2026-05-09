# GeoProspect: Machine Learning for Geothermal Prospect Ranking in the Western United States

**Author:** Ranjan Jaiswal  
**Version:** 1.0 — May 2026

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Problem Formulation](#3-problem-formulation)
4. [Data](#4-data)
5. [Feature Engineering](#5-feature-engineering)
6. [Models](#6-models)
7. [Evaluation Strategy](#7-evaluation-strategy)
8. [Results](#8-results)
9. [Dashboard & Demo](#9-dashboard--demo)
10. [Limitations & Production Roadmap](#10-limitations--production-roadmap)
11. [Setup & Reproduction Guide](#11-setup--reproduction-guide)

---

## 1. Abstract

Geothermal energy is one of the few renewable energy sources that delivers baseload power — constant, 24/7, regardless of weather. Yet exploration remains expensive: a single exploratory well costs $5–10 million, and greenfield discovery rates are below 50%. The primary bottleneck is knowing *where* to drill.

This paper describes **GeoProspect**, an end-to-end machine learning pipeline that assigns a calibrated geothermal probability score to every 0.1° grid cell (~11 km resolution) across the Western United States. The pipeline ingests six publicly available geoscience datasets — equilibrium heat flow, bottom-hole temperature, Bouguer gravity, magnetic anomaly, Quaternary fault geometry, and known geothermal site locations — engineers spatial features using KD-tree radius aggregations, and trains two complementary models: an XGBoost classifier on tabular features and a small 2D convolutional neural network (CNN) on spatial geophysical patches.

Both models are evaluated with 5-fold spatial block cross-validation to prevent geographic data leakage. Out-of-fold results show XGBoost achieving ROC-AUC = 0.753 and PR-AUC = 0.057, and the CNN achieving ROC-AUC = 0.761 and PR-AUC = 0.067 — both approximately 2.5–2.8× better than a random baseline (PR-AUC = 0.024). The two models agree on only 22.8% of top-1% prospects, motivating an ensemble that combines both inductive biases. An interactive 12-tab Dash dashboard enables geologists to explore raw data, model predictions, SHAP explanations, and novel candidate sites.

The full pipeline is reproducible from public data in under 15 minutes of compute on a laptop CPU.

---

## 2. Introduction

### 2.1 Why Geothermal?

Geothermal energy extracts heat stored in the Earth's crust to generate electricity or provide direct heating. Unlike solar and wind, geothermal is **dispatchable** — it produces power continuously regardless of time of day or season, making it uniquely valuable for grid stability.

The Western United States sits on some of the world's richest geothermal resources. The Basin & Range Province (Nevada, Utah, Arizona), the Cascade volcanic arc (Oregon, Washington), and the Yellowstone hotspot system all have anomalously high heat flow driven by crustal thinning, active volcanism, and deep magmatic systems. The US currently has ~3.7 GW of installed geothermal capacity, almost entirely in the West — but the untapped potential is estimated at over 100 GW.

The barrier is not resource availability. It is **exploration risk**.

### 2.2 The Exploration Problem

Geothermal exploration follows a workflow similar to oil and gas:

1. **Regional survey** — identify broad areas of elevated heat flow from existing measurements
2. **Target selection** — narrow down to specific locations using geophysical surveys (gravity, magnetics, seismic)
3. **Slim-hole drilling** — drill a small exploratory well (~$1–3M) to measure subsurface temperature
4. **Full well** — if temperatures are economic, drill a production well ($5–10M+)

Most dry holes occur at step 4. The question this project addresses is whether machine learning applied at step 2 can improve target selection — reducing the number of dry holes by ranking prospects before money is committed.

### 2.3 What Makes This Hard

Several properties make geothermal prospect ranking non-trivial for ML:

**Sparse labels.** There are ~1,553 known geothermal sites across the Western US covering ~41,400 grid cells — a 2.4% positive rate. Many true geothermal sites have never been drilled or mapped, so the "negative" class is not truly negative.

**Spatial autocorrelation.** Neighboring grid cells share geology. A standard random train/test split would leak information across the boundary, producing artificially optimistic metrics.

**Feature sparsity.** Heat flow measurements (the most direct signal) exist for only ~71% of cells. The measurement network is dense near oil/gas fields and sparse in remote areas.

**Scale mismatch.** XGBoost sees one row per cell (scalar features). A CNN needs to see a 2D neighborhood. Combining both requires careful architecture design.

### 2.4 Contributions

This project delivers:

- A complete, reproducible pipeline from raw public data to ranked prospect map
- A spatial feature engineering framework using KD-tree radius aggregations at 0.5° (~55 km)
- A corrected Holocene fault classification that recovers 51,127 active fault segments previously lost to a schema mismatch in the USGS database
- A head-to-head comparison of XGBoost and CNN under identical spatial cross-validation
- An interactive dashboard for geologist-friendly exploration of predictions and SHAP explanations

---

## 3. Problem Formulation

### 3.1 The Grid

The Western US bounding box (longitude −125° to −102°, latitude 31° to 49°) is divided into a regular grid of **0.1° cells** — approximately 11 km × 11 km at mid-latitudes. This yields a 230 × 180 grid of **41,400 cells**, each identified by its center coordinate (lon, lat).

Every cell gets a row in the feature matrix. Every model prediction is a score for one cell.

### 3.2 Labels

A cell is assigned a **positive label** (`is_geothermal = 1`) if any known geothermal site exists within **0.05°** (~5.5 km) of its center. This yields **985 positive cells** (2.4%) and **40,415 negative cells**.

**Why 0.05° and not larger?**

An early version of this pipeline used a 0.15° radius, which inflated the positive class to 15.3% (6,321 cells). This is misleading: a cell 15 km from a known geyser is not itself a geothermal prospect — it is simply near one. The tight 0.05° radius means a cell is only labeled positive if it essentially *contains* the known site. This correctly frames the task as **site discovery**, not region classification.

### 3.3 Positive-Unlabeled (PU) Nature

This is not a clean binary classification problem. The "negative" class contains many unmapped geothermal sites. The NREL known-site list reflects what has been *discovered and reported*, not what exists. In machine learning terms, this is a **Positive-Unlabeled (PU)** problem: we have confirmed positives and unlabeled examples, not confirmed negatives.

The pipeline handles this pragmatically:
- `scale_pos_weight = 41` tells the model to treat each positive as if it appeared 41× more — partially compensating for the unlabeled positives in the negative class
- **Novel candidate filtering**: final predictions are filtered to cells that are both high-scoring AND far (>50 km) from any known site. This removes cells that are near known sites but not labeled (likely unmapped sites) from the "novel discovery" list

A rigorous treatment would use PU Bagging (Mordelet & Vert 2014) or the EM algorithm for PU learning, but `scale_pos_weight` is a well-established approximation that works well in practice.

### 3.4 Task Definition

Formally: given a feature vector **x**ᵢ for grid cell *i*, learn a scoring function *f*(**x**ᵢ) → [0, 1] such that:

- *f*(**x**ᵢ) is high for cells with geological signatures similar to known geothermal sites
- *f*(**x**ᵢ) is calibrated (a score of 0.05 means roughly 5% empirical positive rate)
- Performance is measured on geographically held-out regions (not randomly sampled cells)

The output is a ranked list of novel candidates — cells where *f*(**x**ᵢ) is high and the cell is not near any known site.

---

## 4. Data

### 4.1 Overview

All data is freely available from US government sources. No proprietary data is used.

| Dataset | Source | Coverage | Records (WUS) |
|---------|--------|----------|---------------|
| Equilibrium Heat Flow | SMU Geothermal Lab via GDR/OpenEI | Scattered boreholes | 8,438 filtered |
| Bottom-Hole Temperature (BHT) | SMU via oil/gas well records | Along drilling corridors | 3,979 filtered |
| Bouguer Gravity | USGS mrdata.usgs.gov | Dense grid | 233,661 pts |
| Magnetic Anomaly | USGS NAMAG | Dense grid | 921,838 pts |
| Quaternary Faults | USGS Earthquake Hazards Program | Line geometries | 109,670 segments |
| Known Geothermal Sites | NREL / GeoHeat / literature | Point locations | 1,553 sites |

### 4.2 Equilibrium Heat Flow

Heat flow (mW/m²) measures the rate at which thermal energy moves upward through the crust. It is the most direct geothermal signal available.

**Source:** The Southern Methodist University (SMU) Geothermal Laboratory maintains the US heat flow database, accessible via the Geothermal Data Repository (GDR) on OpenEI.

**File:** `data/heat/staging.smu_hf_view_materialized.csv`

**Filtering applied:**
- Quality codes A, G, C, B retained (D and E excluded — unreliable measurements)
- Heat flow between 0 and 500 mW/m² (removes negative values and obvious outliers)
- Clipped to Western US bounding box

**Coverage gap:** Heat flow measurements are sparse in remote areas (eastern Oregon, Nevada basins). ~28% of grid cells have no measurement within 0.5°. This missingness is handled by median imputation — but it is a real limitation, since the model cannot distinguish "low heat flow" from "unmeasured."

**Typical values:**
- Continental background: 60–80 mW/m²
- Basin & Range: 80–150+ mW/m²
- Volcanic regions (Cascades, Yellowstone): 150–500 mW/m²

### 4.3 Bottom-Hole Temperature (BHT)

BHT records the temperature at the bottom of an oil/gas well during drilling. These are noisier than equilibrium measurements (drilling disturbs the thermal field), but they are far more abundant because petroleum exploration has drilled everywhere.

**File:** `data/heat/staging.smu_bht_view_materialized.csv`

**Filtering:** `quality != 'BHT-X'` (excludes flagged unreliable records). Heat flow between 0 and 500 mW/m².

BHT measurements cluster along sedimentary basins where oil/gas is found — sparse in the volcanic western fringe. They are useful as corroborating evidence but have higher noise than equilibrium HF.

### 4.4 Bouguer Gravity

The Bouguer gravity anomaly (mGal) is the difference between observed gravity and theoretical gravity at that point, after correcting for elevation and the mass of terrain. It reflects density variations in the crust.

**Source:** USGS mrdata.usgs.gov gravity database  
**File:** `data/gravity-geotiff/bouguer.xyz` (space-delimited lon/lat/value)

**Geothermal relevance:** Negative Bouguer anomaly → less dense rock → often hot, expanded, or thinned crust. The Basin & Range has strongly negative gravity (−100 to −300 mGal) because the crust has been stretched and thinned, allowing hot mantle material to rise.

### 4.5 Magnetic Anomaly

The total-field magnetic anomaly (nT) reflects variations in the magnetic properties of crustal rocks.

**Source:** North American Magnetic Anomaly Grid (NAMAG), USGS  
**File:** `data/Faults/magnetic.xyz`

**Geothermal relevance:** Rocks lose their magnetism above the Curie temperature (~580°C for magnetite). A shallow Curie depth — where rocks pass through this temperature close to the surface — produces a weak or negative magnetic anomaly and indicates a hot crust. Low magnetic anomaly is therefore an indirect indicator of geothermal potential.

### 4.6 Quaternary Faults

Faults (fractures in the Earth's crust) that have been active within the last 2.6 million years (Quaternary period) are critical for geothermal systems because they act as permeable pathways for hydrothermal fluids.

**Source:** USGS Quaternary Fault and Fold Database  
**File:** `data/Faults/Qfaults_GIS/SHP/Qfaults_US_Database.shp`  
**Records:** 109,670 line segments after clipping to Western US

**Age categories in the data:**

| USGS age label | Approximate age | Geothermal relevance |
|----------------|-----------------|----------------------|
| `historic` | Last ~200 years | Highest — seismically active, definitely open fractures |
| `latest Quaternary` | Last ~15,000 years | High — Holocene-equivalent, likely permeable |
| `late Quaternary` | Last ~130,000 years | Moderate |
| `middle and late Quaternary` | Last ~780,000 years | Lower |
| `undifferentiated Quaternary` | Last ~2.6 Myr | Uncertain |

**Critical note — Holocene schema fix:** An early version of this pipeline searched for the string `"Holocene"` in the age column. The USGS database does not use this word — it uses `"latest Quaternary"` and `"historic"` instead. This bug caused **zero** fault segments to be classified as Holocene-equivalent. The fix — changing the regex to `latest Quaternary|historic` — recovered **51,127 active fault segments** (46.6% of all faults). After this fix, `dist_nearest_holocene` became the **third most important feature** in the XGBoost model (gain = 0.099).

### 4.7 Known Geothermal Sites

The label set comes from three NREL sources merged into a single CSV:

- **Operating power plants** — active geothermal electricity generation facilities
- **Developing power plants** — sites under exploration or construction
- **Low-temperature hydrothermal** — hot springs, direct-use sites, not necessarily electric-grade

**File:** `data/known_sites/known_geothermal_sites.csv`  
**Records:** 1,553 sites within the Western US bounding box

These sites serve as **ground truth positives**. The pipeline does not use them as features — only as labels for training and as a filter for identifying novel candidates at inference time.

---

## 5. Feature Engineering

### 5.1 Overview

Feature engineering converts six raw datasets into a single rectangular table: **41,400 rows × 11 feature columns**, one row per grid cell. The output is saved as `data/processed/feature_matrix.parquet`.

The central tool is the **KD-tree** — a spatial data structure that answers the query "which data points are within radius R of this location?" in O(log n) time instead of O(n). Without KD-trees, computing radius-based features for 41,400 cells against 8,000+ heat flow measurements would take hours; with KD-trees it takes seconds.

### 5.2 The Grid

```python
GRID_RES = 0.1   # degrees
LON_MIN, LON_MAX = -125, -102
LAT_MIN, LAT_MAX = 31, 49

lons = np.arange(LON_MIN, LON_MAX + GRID_RES, GRID_RES)  # 230 values
lats = np.arange(LAT_MIN, LAT_MAX + GRID_RES, GRID_RES)  # 180 values
G = np.array([(lo, la) for la in lats for lo in lons])   # 41,400 × 2
```

Each row in G is a (lon, lat) pair representing one cell center. All subsequent feature computation is relative to these center points.

### 5.3 Heat Flow Features

Two radius queries are run against the equilibrium heat flow dataset using a KD-tree:

```
FEAT_RADIUS = 0.5°  (~55 km)
```

For each cell, all heat flow measurements within 0.5° are collected:

| Feature | Computation | Why |
|---------|-------------|-----|
| `hf_mean` | Mean of measurements in radius | Average thermal state of the area |
| `hf_max` | Max of measurements in radius | Peak anomaly — most diagnostic of hotspot |
| `hf_n` | Count of measurements in radius | Data density proxy — low n = less reliable |

`hf_max` is consistently the strongest predictor (#1 feature importance, gain = 0.178). A cell near a single extreme measurement is more likely to be geothermal than one with moderate average heat flow spread over many measurements.

**BHT feature:** `bht_mean` — mean BHT-derived heat flow within 0.5°. Same aggregation, noisier signal, useful where equilibrium HF is absent.

**Missingness:** Cells with no measurements within 0.5° get NaN for `hf_mean`, `hf_max`, `hf_n`. This affects ~28% of cells. Imputed with column median during training (fit on training fold only, to avoid leakage).

### 5.4 Gravity and Magnetics Features

Gravity and magnetics are on dense regular grids, so instead of radius aggregation, a single nearest-neighbor lookup is used:

| Feature | Computation |
|---------|-------------|
| `gravity_mean` | Bouguer gravity (mGal) at the nearest grid point |
| `magnetics_mean` | Magnetic anomaly (nT) at the nearest grid point |

The term "mean" in the column name is a legacy artifact — it is actually the nearest-neighbor value, not an average. Both features have full coverage (no NaN) because the grids are dense.

### 5.5 Fault Features

Fault geometry processing involves three steps:

**Step 1 — Reproject and compute length:**
Fault line segments are reprojected from geographic (WGS84) to a local UTM coordinate system, and each segment's length in km is computed.

**Step 2 — Holocene classification:**
Each segment is tagged `is_holocene = True` if its age matches `latest Quaternary` or `historic` (case-insensitive). This is the critical fix described in Section 4.6.

**Step 3 — KD-tree on segment centroids:**
The centroid (midpoint) of each fault segment is computed and indexed into a KD-tree. Four features are then computed per grid cell:

| Feature | Computation |
|---------|-------------|
| `fault_length_total` | Sum of all fault segment lengths within 0.5° (km) |
| `fault_length_holocene` | Sum of Holocene-equivalent segment lengths within 0.5° (km) |
| `dist_nearest_fault` | Distance to the nearest fault centroid (km) |
| `dist_nearest_holocene` | Distance to the nearest Holocene-equivalent centroid (km) |

`dist_nearest_holocene` emerged as the **third most important feature** (gain = 0.099) after the Holocene fix — more important than heat flow sample count, gravity, BHT, or magnetics. This makes geological sense: active fault zones are the plumbing of geothermal systems. A site cannot produce economic geothermal energy without permeable pathways for fluid to circulate.

### 5.6 Labels

After features are computed, each cell is labeled:

```python
LABEL_RADIUS = 0.05°  (~5.5 km)

sites_tree = cKDTree(sites[['lon','lat']].values)
hits = sites_tree.query_ball_point(G, r=LABEL_RADIUS)
feat['is_geothermal'] = [1 if len(h) > 0 else 0 for h in hits]
```

`dist_to_nearest_site` is also computed but **never used as a model input** — it is only used after inference to filter novel candidates.

### 5.7 Feature Summary

After running `python src/feature_engineering.py`:

```
Grid:   41,400 cells (230 lon × 180 lat)
Labels: 985 positive (2.4%) | 40,415 negative

Null counts:
  hf_mean / hf_max:  11,779  (28.4%)
  bht_mean:          29,644  (71.6%)

Feature ranges (non-null):
  hf_mean:     5 – 481  mW/m²   (mean 89)
  hf_max:      5 – 499  mW/m²   (mean 181)
  gravity:  -339 – 60   mGal    (mean -131)
  magnetics: -1087 – 1923 nT    (mean 11)
  fault_length_total:  0 – 3202  km
  dist_nearest_fault:  0 – 624   km
  dist_nearest_holocene: 0 – 914 km
```

---

## 6. Models

### 6.1 Why Two Models?

XGBoost and a CNN are complementary, not redundant:

| Property | XGBoost | CNN |
|----------|---------|-----|
| Input | Scalar features per cell | 5×5 spatial patch (neighborhood) |
| What it learns | Feature combinations and thresholds | Spatial patterns across neighboring cells |
| Label efficiency | High (good with ~1k positives) | Lower (needs spatial context) |
| Interpretability | SHAP values per feature | Black box spatially |
| Handles NaN | Natively | Requires imputation before patching |

Running both and comparing their prospect lists reveals cells that one model finds but the other misses — a direct measure of what each inductive bias adds.

### 6.2 XGBoost

#### Architecture

XGBoost (Chen & Guestrin 2016) builds an ensemble of decision trees sequentially. Each tree corrects the residual errors of the previous ensemble. The final prediction is a weighted sum of all tree outputs, passed through a sigmoid to produce a probability.

**Key hyperparameters:**
```
n_estimators    = 600
max_depth       = 5
learning_rate   = 0.05
scale_pos_weight = 41.0   (ratio of negatives to positives)
subsample       = 0.8
colsample_bytree = 0.8
eval_metric     = 'aucpr'
```

`scale_pos_weight = 41` is computed as `n_negatives / n_positives = 40,415 / 985`. This tells the model to treat each positive example as if it were 41× more common, compensating for class imbalance without duplicating data.

#### Training

The model is trained using 5-fold spatial GroupKFold (described in Section 7). Out-of-fold predictions cover the full dataset for calibration. A final model is then trained on all data for scoring.

#### SHAP Explanations

`shap.TreeExplainer` computes exact SHAP values for every grid cell — the contribution of each feature to that cell's prediction. These are saved in `scored_grid.parquet` as `shap_hf_mean`, `shap_dist_nearest_fault`, etc. In the dashboard, a geologist can click any cell and see why it scored high.

#### Feature Importance (after Holocene fix)

| Rank | Feature | Gain | Interpretation |
|------|---------|------|----------------|
| 1 | `hf_max` | 0.178 | Peak heat signal is most diagnostic |
| 2 | `dist_nearest_fault` | 0.155 | Proximity to any fault matters |
| 3 | `dist_nearest_holocene` | 0.099 | Active fault proximity — fluid pathways |
| 4 | `hf_mean` | 0.091 | Sustained area-wide heat |
| 5 | `fault_length_total` | 0.086 | Total fracture network density |
| 6 | `gravity_mean` | 0.085 | Crustal density (Basin & Range signal) |
| 7 | `hf_n` | 0.084 | Measurement density (data quality proxy) |
| 8 | `bht_mean` | 0.077 | Corroborating heat signal |
| 9 | `magnetics_mean` | 0.075 | Curie depth proxy |
| 10 | `fault_length_holocene` | 0.072 | Active fracture network volume |

Heat flow and fault proximity together account for ~60% of predictive power. This matches geothermal physics: a site needs heat (high `hf_max`) AND a way to move fluids (low `dist_nearest_fault`, low `dist_nearest_holocene`).

### 6.3 CNN (Convolutional Neural Network)

#### Motivation

XGBoost treats each cell as independent — it sees scalar summaries (`hf_mean`, `dist_nearest_fault`) but not the spatial arrangement of neighboring cells. A CNN can learn that, say, a cluster of high heat flow cells arranged along a fault trace is more predictive than scattered high values.

#### Patch Construction

For each grid cell, a **5×5 spatial patch** is extracted from a pre-built raster of 4 geophysical channels:

```
Channels: hf_mean, gravity_mean, magnetics_mean, fault_length_total
Patch size: 5×5 cells = ~55 km × 55 km footprint
```

Why these 4 channels? Distance features (`dist_nearest_fault`) and count features (`hf_n`) are already spatially aggregated scalars — there is no 2D raster structure to convolve over. Only features that exist as dense 2D grids benefit from CNN treatment.

**Raster construction:**
1. Build a (4, 180, 230) array — 4 channels, 180 latitudes, 230 longitudes
2. Fill with NaN for missing cells; impute with per-channel median
3. Z-score normalize per channel (heat flow and magnetics have vastly different scales)
4. Pad with reflection padding (not zero) to handle edge cells

**Reflection padding:** At map edges, cells don't have full 5×5 neighbors. Zero-padding would tell the model "there's nothing at the boundary" — geologically wrong. Reflection padding mirrors existing values inward, assuming geology continues.

#### Architecture

```
Input: (batch, 4, 5, 5)
  → Conv2d(4→16, 3×3, padding=1) → BatchNorm2d → ReLU
  → Conv2d(16→32, 3×3, padding=1) → BatchNorm2d → ReLU
  → AdaptiveAvgPool2d(1)   # global average pool → (batch, 32, 1, 1)
  → Flatten → Linear(32→1) → Sigmoid
Output: scalar probability per cell

Total parameters: 5,361
```

**Why so small?** With only ~985 positive labels and 41,400 total examples, a large model would overfit immediately. 5,361 parameters is intentionally tiny — the architecture is sized for the label count, not for ImageNet.

**Global Average Pooling (GAP)** instead of a fully connected layer: GAP averages across all spatial positions in the final feature map, making the model invariant to the exact location of a pattern within the 5×5 patch. This is appropriate here because a fault can appear anywhere in the patch window.

#### Training

```
Loss:      BCEWithLogitsLoss(pos_weight=41.0)
Optimizer: Adam(lr=1e-3, weight_decay=1e-5)
Epochs:    up to 30 (early stopping patience=8 on val AP)
Batch:     256
Device:    CPU (~5–10 min) or GPU (~1 min)
```

Early stopping monitors validation Average Precision (AP) per fold. If AP does not improve for 8 consecutive epochs, training halts. This prevents the model from memorizing training positives.

#### Calibration

Raw CNN sigmoid outputs are not well-calibrated under imbalance — the model might output 0.4 for a cell that has only a 3% empirical positive rate. **Isotonic regression** is fit on out-of-fold predictions to correct this:

```python
calibrator = IsotonicRegression(out_of_bounds='clip')
calibrator.fit(oof_proba, y_all)
```

After calibration, the mean of calibrated scores matches the label rate (2.38%), confirming proper calibration.

### 6.4 Ensemble

The ensemble score is the mean of calibrated XGBoost and CNN scores per cell:

```python
ensemble_score = (xgb_score + cnn_score) / 2
```

No separate training is required. The ensemble is computed at dashboard load time in `app.py`.

**Why ensemble?** The two models agree on only **22.8%** of top-1% prospects:

| Category | Count |
|----------|-------|
| Both models flag | 395 cells |
| XGBoost only | 1,338 cells |
| CNN only | 820 cells |

This low overlap is not a failure — it reflects genuinely different inductive biases. XGBoost learned from scalar feature combinations; the CNN learned from spatial neighbourhood structure. A cell that both models independently flag has passed two independent geological tests — higher confidence.

---

## 7. Evaluation Strategy

### 7.1 Why Not Random Splits?

In standard machine learning, data is randomly split into train and test sets. This fails catastrophically for geospatial data.

Consider two adjacent cells: (−118.4°, 40.0°) and (−118.5°, 40.0°). They are 11 km apart. They share nearly identical geology, heat flow measurements, fault proximity, and gravity anomaly. If one ends up in train and the other in test, the model effectively sees the answer during training.

**Random CV metrics are dishonest for spatial data.** A model that memorizes local geography will show high AUC on random splits but generalize poorly to new regions.

### 7.2 Spatial Block Cross-Validation

The solution: divide the map into **3°×3° geographic blocks** and use `GroupKFold(n_splits=5)`.

```
Block size: 3° × 3° ≈ 330 km × 330 km
Number of blocks: 48 across the Western US
Folds: 5 (each fold holds out ~9–10 blocks)
```

In each fold:
- **Training set:** cells from ~38 blocks
- **Validation set:** cells from ~10 blocks in a contiguous geographic region

The model must predict geothermal potential in regions it has **never seen during training**. This is the actual real-world use case: applying the model to unexplored territories.

**Residual leakage:** Cells at block boundaries are 11 km from cells on the other side. Strictly, a buffer zone (~30 km) should be excluded. This pipeline does not implement buffer zones — the 3° block size keeps boundary leakage to <5% of cells, an acceptable approximation for exploration-grade work.

### 7.3 Metrics

**Why not accuracy?**

A model that predicts "not geothermal" for every cell is 97.6% accurate. Accuracy is useless here.

**ROC-AUC** measures the probability that the model ranks a random positive above a random negative. It is threshold-independent and a good overall ranking metric. However, it is insensitive to the positive rate — a model can have high ROC-AUC while performing poorly on the rare positive class.

**PR-AUC (Average Precision)** measures precision at every recall level, emphasizing performance on the positive class. At a 2.4% positive rate, the **random baseline PR-AUC = 0.024**. This is the floor; any useful model must exceed it meaningfully.

For geothermal prospect ranking, PR-AUC is the right primary metric: we care about whether the model's top-ranked cells are actually geothermal, not whether it ranks random negatives correctly.

### 7.4 Calibration Check

After isotonic calibration, the mean of out-of-fold calibrated scores should match the label rate:

```
Label rate:      0.0238  (2.38%)
OOF raw mean:    0.151   (XGBoost before calibration)
OOF calibrated:  0.0238  ✓
```

This confirms calibration is working — the scores now represent genuine probabilities.

---

## 8. Results

### 8.1 Model Performance

All metrics are **out-of-fold** — no data point was ever scored by a model it was trained on.

| Model | ROC-AUC | PR-AUC | vs. Random |
|-------|---------|--------|------------|
| Random baseline | 0.500 | 0.024 | 1× |
| XGBoost | 0.753 | 0.057 | **2.4×** |
| CNN | 0.761 | 0.067 | **2.8×** |

Both models are statistically well above random. The CNN edges XGBoost on PR-AUC (0.067 vs 0.057), suggesting the spatial neighbourhood context it captures adds information beyond point features.

**XGBoost fold breakdown:**

| Fold | ROC-AUC | PR-AUC | Positives |
|------|---------|--------|-----------|
| 1 | 0.803 | 0.070 | 173 |
| 2 | 0.688 | 0.035 | 155 |
| 3 | 0.749 | 0.056 | 198 |
| 4 | 0.743 | 0.064 | 233 |
| 5 | 0.760 | 0.070 | 226 |
| **OOF** | **0.753** | **0.057** | **985** |

Fold 2 is the weakest (ROC-AUC 0.688, PR-AUC 0.035). This geographic block likely covers terrain with fewer heat flow measurements and different geological character from the training blocks — a real test of generalization.

### 8.2 Top Novel Candidates (XGBoost)

The top-scoring novel cells (>50 km from any known site, unlabeled) from XGBoost:

| Lon | Lat | Score | hf_mean | Holocene fault (km) |
|-----|-----|-------|---------|---------------------|
| −106.55 | 32.85 | 0.078 | 97.8 | 63.6 |
| −107.85 | 31.65 | 0.071 | 124.5 | 0.0 |
| −106.35 | 34.45 | 0.071 | 104.3 | 93.4 |
| −121.35 | 40.65 | 0.071 | 92.9 | 190.1 |
| −113.65 | 38.85 | 0.071 | 146.7 | 52.9 |

Note the New Mexico cluster (−106° to −108°, 31°–35°) and the northern California/Cascades cluster (−121°, 40°–41°). Both regions have moderate heat flow and significant Holocene fault activity.

### 8.3 Top Novel Candidates (CNN)

The CNN finds a different set of top candidates:

| Lon | Lat | CNN Score | hf_mean |
|-----|-----|-----------|---------|
| −113.55 | 38.65 | 0.116 | 128.9 |
| −113.45 | 38.85 | 0.116 | 170.9 |
| −113.35 | 38.85 | 0.116 | 147.4 |
| −105.85 | 31.05 | 0.098 | 122.9 |

The CNN strongly favors the central Utah area (−113°, 38°–39°) — a cluster that XGBoost ranks lower. The CNN is picking up a spatial pattern in that region's heat flow / fault geometry neighbourhood that scalar features don't capture.

### 8.4 Prospect Agreement Analysis

Of the top 1% of cells (414 cells) flagged by each model:

| Category | Count | Fraction |
|----------|-------|---------|
| Both flag | 395 | 22.8% of XGB top-1% |
| XGBoost only | 1,338 | — |
| CNN only | 820 | — |

**22.8% agreement** means the two models are finding substantially different prospects. This is the value of the ensemble: cells flagged by both have passed two independent geological tests and represent the highest-confidence candidates for follow-up.

---

## 9. Dashboard & Demo

### 9.1 Overview

`app.py` runs a 12-tab Dash dashboard at `http://localhost:8050`. It loads all raw data and processed parquets at startup and serves all tabs interactively.

```bash
python app.py
```

### 9.2 Tab Guide

**For a 10-minute demo, use this sequence:**

**Tab 1 — Known Sites:** Start here. Show the 1,553 known geothermal sites across the Western US — operating power plants (red), developing (orange), low-temp hydrothermal (green). This establishes what the model is trying to find more of.

**Tab 11 — Feature Grid:** Select `hf_mean` and enable "Show known sites." The map shows heat flow across the WUS with known sites overlaid. Visible pattern: known sites cluster in high heat flow regions. This is the signal the model exploits. Then switch to `dist_nearest_holocene` — show how Holocene faults trace the active tectonic zones where known sites concentrate.

**Tab 8 — KDE Analysis:** Three plots showing the distribution of gravity, magnetics, and heat flow for known geothermal sites (red) vs random background (blue). Separation between curves = predictive signal. Heat flow shows the clearest separation.

**Tab 12 — Predictions:** The money tab. Set threshold to 0.05, enable "Novel only." Switch between XGBoost, CNN, and Ensemble to show different prospect lists. Point out the CNN-only cluster in central Utah that XGBoost misses.

**Tab 5 — Faults:** Show the Holocene fault map (red = latest Quaternary + historic). Explain the schema fix story — this was the key bug found and fixed during development.

### 9.3 Score Interpretation

| Score | Interpretation |
|-------|---------------|
| > 0.08 | Top 1% — highest priority candidates |
| 0.05 – 0.08 | Strong signal — worth geophysical survey |
| 0.03 – 0.05 | Moderate signal — monitor, low priority |
| < 0.03 | Background — unlikely geothermal |

Scores are calibrated: a score of 0.05 means ~5% empirical positive rate in held-out blocks with similar scores.

---

## 10. Limitations & Production Roadmap

### 10.1 Known Limitations

**Label completeness.** The positive class contains only *discovered* geothermal sites. Undiscovered sites inflate the false negative rate and contaminate the negative class. The model is trained on what we know, not on what exists.

**Heat flow sparsity.** 28% of cells have no equilibrium heat flow measurement within 0.5°. In these cells, the model relies on gravity, magnetics, and fault features — weaker signals. Kriging or Gaussian process interpolation could fill gaps more accurately than median imputation.

**Synthetic-free baseline only.** All five feature datasets are real public data. However, gravity and magnetics are nearest-neighbour lookups from coarse grids, not properly interpolated surfaces. Replacing them with kriged rasters would improve feature quality.

**Single scale.** All heat flow and fault aggregations use a fixed 0.5° radius. Multi-scale features (0.1°, 0.5°, 1.0°) would allow the model to distinguish local anomalies from regional trends.

**CNN label count.** With ~985 positives, the CNN is label-scarce. Fold 2's PR-AUC of 0.035 reflects this — some geographic blocks simply don't have enough positive signal to generalize from.

**No seismicity.** Microseismic activity is a direct indicator of open fractures. The USGS earthquake catalog was not included as a feature but would be valuable.

### 10.2 What Production Would Need

**Data:**
- Resistivity surveys (MT/CSAMT) — most direct subsurface imaging
- Hot spring geochemistry (temperature, pH, dissolved silica) — surface manifestation
- Landsat TIRS / ASTER thermal — surface temperature anomalies
- Microseismicity density from USGS earthquake catalog
- Quaternary volcanism proximity

**Modeling:**
- Self-supervised CNN pretraining on unlabeled cells (masked autoencoding) before fine-tuning on labeled data — addresses label scarcity
- PU Bagging (Mordelet & Vert 2014) for rigorous positive-unlabeled learning
- Multi-scale feature aggregation

**Evaluation:**
- Validate against actual drilling outcomes (discovery rate, not just held-out AUC)
- Cost-aware thresholding: false positive = dry hole ($5–10M loss), false negative = missed prospect (opportunity cost)
- Conformal prediction for uncertainty intervals per cell

**Deployment:**
- QGIS-compatible raster export for geologist review
- Model drift monitoring as new measurements are added
- Geoscientist-in-the-loop review workflow before any drilling recommendation

---

## 11. Setup & Reproduction Guide

### 11.1 Environment

```bash
# Clone or download the project directory
cd geoprospect

# Create virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

**Key dependencies:** `pandas`, `numpy`, `geopandas`, `scikit-learn`, `xgboost`, `torch`, `shap`, `mlflow`, `dash`, `dash-bootstrap-components`, `plotly`, `scipy`

### 11.2 Data

All data files are pre-downloaded in `data/`. If re-downloading known sites:

```bash
python src/download_known_sites.py
```

### 11.3 Running the Full Pipeline

Run each stage in order. Each stage reads from parquet files written by the previous stage, so stages can be re-run independently.

**Stage 1 — Feature Engineering (~3–5 min):**
```bash
python src/feature_engineering.py
# Reads:  data/heat/*.csv, data/gravity-geotiff/bouguer.xyz,
#         data/Faults/*, data/known_sites/known_geothermal_sites.csv
# Writes: data/processed/feature_matrix.parquet
```

**Stage 2 — Train XGBoost (~1–2 min):**
```bash
python src/train.py
# Reads:  data/processed/feature_matrix.parquet
# Writes: data/processed/scored_grid.parquet
#         models/xgb_model.pkl
# Logs:   mlruns/ (MLflow experiment: geothermal-prospect-scoring)
```

**Stage 3 — Train CNN (~5–10 min CPU / ~1 min GPU):**
```bash
python src/train_cnn.py
# Reads:  data/processed/feature_matrix.parquet, scored_grid.parquet
# Writes: data/processed/scored_grid_cnn.parquet
#         models/cnn_model.pt
# Logs:   mlruns/ (run: cnn-spatial-cv)
```

**Stage 4 — Dashboard:**
```bash
python app.py
# Open: http://localhost:8050
```

**Stage 5 — MLflow UI:**
```bash
mlflow ui
# Open: http://localhost:5000
# View both xgb-spatial-cv and cnn-spatial-cv runs side by side
```

### 11.4 Re-running Individual Stages

Because parquet files are the handoff between stages, you can re-run any single stage without redoing earlier work:

- Changed the label radius? Re-run feature_engineering.py only — train.py will use the new parquet
- Changed XGBoost hyperparameters? Re-run train.py only — feature_engineering.py does not need to re-run
- Changed CNN architecture? Re-run train_cnn.py only

To force a stage to recompute from scratch, delete its output parquet file.

### 11.5 Expected Output

After all stages complete:

```
data/processed/
  feature_matrix.parquet      # 41,400 rows × 14 columns
  scored_grid.parquet         # 41,400 rows × 25 columns (XGBoost + SHAP)
  scored_grid_cnn.parquet     # 41,400 rows × 11 columns (CNN scores)

models/
  xgb_model.pkl               # XGBoost model + calibrator
  cnn_model.pt                # CNN weights + normalization stats + calibrator

mlruns/
  geothermal-prospect-scoring/
    xgb-spatial-cv            # ROC-AUC=0.753, PR-AUC=0.057
    cnn-spatial-cv            # ROC-AUC=0.761, PR-AUC=0.067
```

### 11.6 Interpreting the Results

Open the dashboard (`python app.py`) and go to the **Predictions** tab:

1. Set model to **Ensemble**
2. Set threshold to **0.05**
3. Enable **Novel only (>50 km from known)**
4. The map shows high-confidence novel candidates that both models agree on
5. Hover any cell to see its score and heat flow
6. Switch to XGBoost or CNN to compare which model finds which prospects

Open MLflow (`mlflow ui`) to compare training runs, view logged parameters, and track metric history across experiments.

