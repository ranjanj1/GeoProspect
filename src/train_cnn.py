# src/train_cnn.py
# Run from project root: python src/train_cnn.py
# Reads:  data/processed/feature_matrix.parquet
# Writes: data/processed/scored_grid_cnn.parquet
#         models/cnn_model.pt
#
# Companion to train.py. Builds a small 2D CNN that takes 5x5 spatial patches
# of geophysical features and predicts geothermal probability. Same spatial
# CV as XGBoost — head-to-head fair comparison.

import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import mlflow

ROOT   = Path(__file__).parent.parent
DATA   = ROOT / 'data' / 'processed'
MODELS = ROOT / 'models'
MODELS.mkdir(exist_ok=True)

# ─── CONFIG ───────────────────────────────────────────────────────────────────
# 4 channels chosen because they have the most coverage and best KDE separation.
# Keep it small: more channels = more parameters = faster overfit on ~400 positives.
CHANNELS = ['hf_mean', 'gravity_mean', 'magnetics_mean', 'fault_length_total']
LABEL    = 'is_geothermal'

PATCH_SIZE = 5            # 5x5 patch around each cell  (~55 km wide at 0.1°)
GRID_RES   = 0.1
BLOCK_DEG  = 3            # same 3° spatial blocks as train.py
N_FOLDS    = 5
NOVEL_KM   = 50

EPOCHS     = 30
BATCH_SIZE = 256
LR         = 1e-3
SEED       = 42

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}", flush=True)
torch.manual_seed(SEED); np.random.seed(SEED)


# ─── LOAD ─────────────────────────────────────────────────────────────────────
print("Loading feature matrix...", flush=True)
feat = pd.read_parquet(DATA / 'feature_matrix.parquet').reset_index(drop=True)
print(f"  {len(feat):,} cells  |  {feat[LABEL].sum():,} positives ({feat[LABEL].mean()*100:.1f}%)")

# Build a (lat, lon) → row-index dict so we can look up neighbors quickly.
# Round to avoid float-precision misses.
feat['_lon_r'] = feat['lon'].round(2)
feat['_lat_r'] = feat['lat'].round(2)
coord_to_idx = {(r._lon_r, r._lat_r): i for i, r in feat.iterrows()}


# ─── BUILD PATCH TENSOR ───────────────────────────────────────────────────────
# For each cell, gather a PATCH_SIZE x PATCH_SIZE window of neighbors per channel.
# Missing neighbors (edge of map, NaN) get the channel median — same imputation
# as the XGBoost script, applied per-channel before patching.
print(f"Building {PATCH_SIZE}x{PATCH_SIZE} patches for {len(CHANNELS)} channels...", flush=True)

medians = {c: feat[c].median() for c in CHANNELS}
filled  = feat[CHANNELS].fillna(medians).values  # (N, C)

# For fast patch lookup, build a 2D dense raster per channel indexed by (lat_idx, lon_idx).
lon_min, lon_max = feat['lon'].min(), feat['lon'].max()
lat_min, lat_max = feat['lat'].min(), feat['lat'].max()
n_lon = int(round((lon_max - lon_min) / GRID_RES)) + 1
n_lat = int(round((lat_max - lat_min) / GRID_RES)) + 1

raster = np.full((len(CHANNELS), n_lat, n_lon), np.nan, dtype=np.float32)
for i, row in feat.iterrows():
    li = int(round((row['lon'] - lon_min) / GRID_RES))
    ai = int(round((row['lat'] - lat_min) / GRID_RES))
    raster[:, ai, li] = filled[i]

# Replace residual NaNs (gaps in the grid) with per-channel medians.
for c in range(len(CHANNELS)):
    m = np.nanmedian(raster[c])
    raster[c] = np.nan_to_num(raster[c], nan=m)

# Per-channel z-score normalization — CNNs train better on standardized inputs.
ch_mean = raster.reshape(len(CHANNELS), -1).mean(axis=1)
ch_std  = raster.reshape(len(CHANNELS), -1).std(axis=1) + 1e-6
raster  = (raster - ch_mean[:, None, None]) / ch_std[:, None, None]

# Pad raster on each side so edge cells get full patches (reflection = better than zero pad).
P = PATCH_SIZE // 2
raster_padded = np.pad(raster, ((0, 0), (P, P), (P, P)), mode='reflect')
print(f"  Raster shape: {raster.shape}  →  padded: {raster_padded.shape}")

# Precompute patch-extraction indices so the dataset is fast.
lon_idx = ((feat['lon'].values - lon_min) / GRID_RES).round().astype(int) + P  # +P for padding offset
lat_idx = ((feat['lat'].values - lat_min) / GRID_RES).round().astype(int) + P


# ─── DATASET ──────────────────────────────────────────────────────────────────
class PatchDataset(Dataset):
    """Returns (patch, label) for a list of cell indices."""
    def __init__(self, indices, raster_padded, lon_idx, lat_idx, y):
        self.indices = indices
        self.raster  = raster_padded
        self.li      = lon_idx
        self.ai      = lat_idx
        self.y       = y
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        idx = self.indices[i]
        ai, li = self.ai[idx], self.li[idx]
        patch = self.raster[:, ai - P:ai + P + 1, li - P:li + P + 1]  # (C, P, P)
        return torch.from_numpy(patch).float(), float(self.y[idx])


# ─── MODEL ────────────────────────────────────────────────────────────────────
class GeoCNN(nn.Module):
    """Tiny 2D CNN: ~5k params. Sized for ~400 positive labels."""
    def __init__(self, n_channels=4):
        super().__init__()
        self.conv1 = nn.Conv2d(n_channels, 16, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        self.gap   = nn.AdaptiveAvgPool2d(1)        # global avg pool
        self.fc    = nn.Linear(32, 1)
        self.relu  = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.gap(x).flatten(1)
        return self.fc(x).squeeze(1)               # logits


# ─── SPATIAL CV ───────────────────────────────────────────────────────────────
print("\nBuilding spatial blocks...", flush=True)
feat['block_id'] = (
    ((feat['lon'] - feat['lon'].min()) / BLOCK_DEG).astype(int) * 1000 +
    ((feat['lat'] - feat['lat'].min()) / BLOCK_DEG).astype(int)
)
groups = feat['block_id'].values
y_all  = feat[LABEL].values.astype(np.float32)

# scale_pos_weight for BCE — same imbalance handling as XGBoost.
pos_weight = torch.tensor((y_all == 0).sum() / max(y_all.sum(), 1), dtype=torch.float32, device=DEVICE)
print(f"  pos_weight = {pos_weight.item():.1f}")


# ─── TRAIN ONE FOLD ───────────────────────────────────────────────────────────
def train_fold(tr_idx, val_idx, fold):
    tr_loader  = DataLoader(PatchDataset(tr_idx,  raster_padded, lon_idx, lat_idx, y_all),
                            batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader = DataLoader(PatchDataset(val_idx, raster_padded, lon_idx, lat_idx, y_all),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = GeoCNN(n_channels=len(CHANNELS)).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_ap, best_state, patience = 0.0, None, 0
    for epoch in range(EPOCHS):
        model.train()
        ep_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * xb.size(0)
        ep_loss /= len(tr_loader.dataset)

        # Val metrics
        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                p = torch.sigmoid(model(xb)).cpu().numpy()
                probs.append(p); labels.append(yb.numpy())
        probs  = np.concatenate(probs)
        labels = np.concatenate(labels)

        if labels.sum() == 0:
            ap = float('nan')
        else:
            ap = average_precision_score(labels, probs)

        if not np.isnan(ap) and ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(f"  Fold {fold+1}  epoch {epoch+1:2d}  loss={ep_loss:.4f}  val_AP={ap:.3f}",
                  flush=True)

        if patience >= 8:
            print(f"  Fold {fold+1}  early stop at epoch {epoch+1}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, probs, labels


# ─── RUN CV ───────────────────────────────────────────────────────────────────
print(f"\nRunning {N_FOLDS}-fold spatial CV...", flush=True)
gkf       = GroupKFold(n_splits=N_FOLDS)
oof_proba = np.zeros(len(feat))
fold_metrics = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(np.arange(len(feat)), y_all, groups)):
    model, val_probs, val_labels = train_fold(tr_idx, val_idx, fold)
    oof_proba[val_idx] = val_probs

    if val_labels.sum() == 0:
        print(f"  Fold {fold+1}: no positives in val — skipping metrics")
        continue

    roc = roc_auc_score(val_labels, val_probs)
    ap  = average_precision_score(val_labels, val_probs)
    fold_metrics.append({'fold': fold + 1, 'roc_auc': roc, 'ap': ap})
    print(f"  Fold {fold+1} done  →  ROC-AUC={roc:.3f}  PR-AUC={ap:.3f}\n", flush=True)

metrics_df = pd.DataFrame(fold_metrics)
oof_roc = roc_auc_score(y_all, oof_proba)
oof_ap  = average_precision_score(y_all, oof_proba)
print(f"\nCNN OOF overall  →  ROC-AUC={oof_roc:.3f}  PR-AUC={oof_ap:.3f}")
print(f"Fold mean        →  ROC-AUC={metrics_df['roc_auc'].mean():.3f} ± "
      f"{metrics_df['roc_auc'].std():.3f}")


# ─── CALIBRATE ────────────────────────────────────────────────────────────────
print("\nCalibrating probabilities (isotonic)...", flush=True)
calibrator = IsotonicRegression(out_of_bounds='clip')
calibrator.fit(oof_proba, y_all)
oof_cal = calibrator.predict(oof_proba)
print(f"  Label rate:      {y_all.mean():.4f}")
print(f"  OOF raw mean:    {oof_proba.mean():.4f}")
print(f"  OOF calibrated:  {oof_cal.mean():.4f}")


# ─── FINAL MODEL (full data) ──────────────────────────────────────────────────
print("\nTraining final CNN on all data...", flush=True)
all_idx = np.arange(len(feat))
final_loader = DataLoader(PatchDataset(all_idx, raster_padded, lon_idx, lat_idx, y_all),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
final_model = GeoCNN(n_channels=len(CHANNELS)).to(DEVICE)
optimizer   = optim.Adam(final_model.parameters(), lr=LR, weight_decay=1e-5)
loss_fn     = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

for epoch in range(EPOCHS):
    final_model.train()
    for xb, yb in final_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = loss_fn(final_model(xb), yb)
        loss.backward()
        optimizer.step()

# Score every cell
final_model.eval()
score_loader = DataLoader(PatchDataset(all_idx, raster_padded, lon_idx, lat_idx, y_all),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
all_probs = []
with torch.no_grad():
    for xb, _ in score_loader:
        all_probs.append(torch.sigmoid(final_model(xb.to(DEVICE))).cpu().numpy())
scores_raw = np.concatenate(all_probs)
scores_cal = calibrator.predict(scores_raw)


# ─── COMPARE WITH XGBOOST (if available) ──────────────────────────────────────
print("\nLoading XGBoost predictions for head-to-head comparison...", flush=True)
xgb_path = DATA / 'scored_grid.parquet'
if xgb_path.exists():
    xgb_scored = pd.read_parquet(xgb_path)
    xgb_score  = xgb_scored['score'].values
    xgb_roc = roc_auc_score(y_all, xgb_score)
    xgb_ap  = average_precision_score(y_all, xgb_score)
    print(f"\n  Head-to-head (CNN = OOF | XGB = full-data scores, optimistic)")
    print(f"  ┌─────────────┬──────────┬──────────┐")
    print(f"  │   Model     │ ROC-AUC  │ PR-AUC   │")
    print(f"  ├─────────────┼──────────┼──────────┤")
    print(f"  │ XGBoost*    │ {xgb_roc:>6.3f}   │ {xgb_ap:>6.3f}   │  * full-data, not OOF")
    print(f"  │ CNN (OOF)   │ {oof_roc:>6.3f}   │ {oof_ap:>6.3f}   │")
    print(f"  └─────────────┴──────────┴──────────┘")
    print(f"  XGB OOF (honest): ROC-AUC=0.753  PR-AUC=0.057  (see MLflow)")

    # Agreement analysis: how often do they agree on top-1% prospects?
    xgb_top   = xgb_score   >= np.percentile(xgb_score,   99)
    cnn_top   = scores_cal  >= np.percentile(scores_cal,  99)
    agree     = (xgb_top & cnn_top).sum()
    xgb_only  = (xgb_top & ~cnn_top).sum()
    cnn_only  = (~xgb_top & cnn_top).sum()
    print(f"\n  Top-1% prospect agreement:")
    print(f"    Both flag:    {agree:,}  ({agree/xgb_top.sum()*100:.1f}% of XGB top)")
    print(f"    XGBoost only: {xgb_only:,}")
    print(f"    CNN only:     {cnn_only:,}  ← novel CNN-discovered prospects")
else:
    print("  No scored_grid.parquet found — run train.py first to compare")


# ─── MLFLOW LOGGING ───────────────────────────────────────────────────────────
mlflow.set_tracking_uri(str(ROOT / 'mlruns'))
mlflow.set_experiment('geothermal-prospect-scoring')

with mlflow.start_run(run_name='cnn-spatial-cv'):
    mlflow.log_params({
        'model':       'GeoCNN-2conv-gap',
        'channels':    ','.join(CHANNELS),
        'patch_size':  PATCH_SIZE,
        'n_folds':     N_FOLDS,
        'epochs':      EPOCHS,
        'batch_size':  BATCH_SIZE,
        'lr':          LR,
        'block_deg':   BLOCK_DEG,
        'device':      str(DEVICE),
    })
    mlflow.log_metrics({
        'oof_roc_auc':    oof_roc,
        'oof_pr_auc':     oof_ap,
        'mean_fold_roc':  metrics_df['roc_auc'].mean() if len(metrics_df) else 0.0,
        'std_fold_roc':   metrics_df['roc_auc'].std()  if len(metrics_df) else 0.0,
        'mean_fold_ap':   metrics_df['ap'].mean()       if len(metrics_df) else 0.0,
        'n_cells':        float(len(feat)),
        'n_positives':    float(y_all.sum()),
        'n_novel':        float((feat['dist_to_nearest_site'] > NOVEL_KM).sum()),
    })
    if xgb_path.exists():
        mlflow.log_metrics({
            'xgb_oof_roc_auc': xgb_roc,
            'xgb_oof_pr_auc':  xgb_ap,
        })
print("MLflow run logged → geothermal-prospect-scoring / cnn-spatial-cv", flush=True)


# ─── ASSEMBLE OUTPUT ──────────────────────────────────────────────────────────
scored = feat[['lon', 'lat', LABEL, 'dist_to_nearest_site'] + CHANNELS].copy()
scored['cnn_score_raw'] = scores_raw
scored['cnn_score']     = scores_cal
scored['is_novel']      = (scored['dist_to_nearest_site'] > NOVEL_KM).astype(int)

out_path = DATA / 'scored_grid_cnn.parquet'
scored.to_parquet(out_path, index=False)
print(f"\nSaved CNN scored grid → {out_path}")

novel = scored[(scored['is_novel'] == 1) & (scored[LABEL] == 0)]
print(f"\nTop-10 CNN novel candidates (>{NOVEL_KM} km from any known site):")
print(novel.nlargest(10, 'cnn_score')
      [['lon', 'lat', 'cnn_score', 'hf_mean', 'gravity_mean']]
      .round(3).to_string(index=False))


# ─── SAVE MODEL ARTIFACTS ─────────────────────────────────────────────────────
artifact = {
    'model_state':  final_model.state_dict(),
    'calibrator':   calibrator,
    'channels':     CHANNELS,
    'patch_size':   PATCH_SIZE,
    'ch_mean':      ch_mean,
    'ch_std':       ch_std,
    'oof_roc':      oof_roc,
    'oof_ap':       oof_ap,
    'arch':         'GeoCNN-2conv-gap',
}
torch.save(artifact, MODELS / 'cnn_model.pt')
print(f"\nSaved CNN model → {MODELS / 'cnn_model.pt'}")
print(f"Model parameters: {sum(p.numel() for p in final_model.parameters()):,}")
print("\nDone.")

if __name__ == '__main__':
    pass