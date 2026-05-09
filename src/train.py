# src/train.py
# Run from project root: python src/train.py
# Reads:  data/processed/feature_matrix.parquet
# Writes: data/processed/scored_grid.parquet
#         models/xgb_model.pkl

import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
import mlflow
import mlflow.sklearn
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

ROOT   = Path(__file__).parent.parent
DATA   = ROOT / 'data' / 'processed'
MODELS = ROOT / 'models'
MODELS.mkdir(exist_ok=True)

FEATURES = [
    'hf_mean', 'hf_max', 'hf_n',
    'bht_mean',
    'gravity_mean',
    'magnetics_mean',
    'fault_length_total',
    'fault_length_holocene',
    'dist_nearest_fault',
    'dist_nearest_holocene',
]
LABEL      = 'is_geothermal'
BLOCK_DEG  = 3      # spatial CV block size in degrees
N_FOLDS    = 5
NOVEL_KM   = 50     # a site is "novel" if > this km from any known site

# ─── LOAD ─────────────────────────────────────────────────────────────────────
print("Loading feature matrix...", flush=True)
feat = pd.read_parquet(DATA / 'feature_matrix.parquet')

# Drop any all-NaN feature columns before modelling (keeps FEATURES aligned)
X_raw = feat[FEATURES].copy()
valid_features = [f for f in FEATURES if X_raw[f].notna().any()]
dropped = set(FEATURES) - set(valid_features)
if dropped:
    print(f"  Dropping all-NaN features: {dropped}")
X_raw = X_raw[valid_features]
FEATURES = valid_features          # keep names in sync with model

y = feat[LABEL].values
print(f"  {len(feat):,} rows  |  {y.sum():,} positives ({y.mean()*100:.1f}%)")
if y.mean() > 0.30:
    print("  ⚠  Label rate >30% — consider re-running feature_engineering.py "
          "with LABEL_RADIUS=0.15 for tighter labels.")

# ─── SPATIAL BLOCK IDs ────────────────────────────────────────────────────────
feat['block_id'] = (
    ((feat['lon'] - feat['lon'].min()) / BLOCK_DEG).astype(int) * 1000 +
    ((feat['lat'] - feat['lat'].min()) / BLOCK_DEG).astype(int)
)
groups = feat['block_id'].values
print(f"  {feat['block_id'].nunique()} spatial blocks → {N_FOLDS}-fold GroupKFold")

# ─── MODEL CONFIG ─────────────────────────────────────────────────────────────
scale_pos = (y == 0).sum() / y.sum()
print(f"  scale_pos_weight = {scale_pos:.1f}")

XGB_PARAMS = dict(
    n_estimators      = 600,
    max_depth         = 5,
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    min_child_weight  = 5,
    gamma             = 1,
    scale_pos_weight  = scale_pos,
    eval_metric       = 'logloss',
    random_state      = 42,
    n_jobs            = -1,
)

# ─── SPATIAL CROSS-VALIDATION ─────────────────────────────────────────────────
print(f"\nRunning {N_FOLDS}-fold spatial CV...", flush=True)

gkf         = GroupKFold(n_splits=N_FOLDS)
oof_proba   = np.zeros(len(feat))
fold_metrics = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_raw, y, groups)):
    X_tr,  X_val  = X_raw.iloc[tr_idx],  X_raw.iloc[val_idx]
    y_tr,  y_val  = y[tr_idx],           y[val_idx]

    imp = SimpleImputer(strategy='median')
    X_tr_i  = imp.fit_transform(X_tr)
    X_val_i = imp.transform(X_val)

    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_tr_i, y_tr, verbose=False)

    proba = model.predict_proba(X_val_i)[:, 1]
    oof_proba[val_idx] = proba

    if y_val.sum() == 0:
        print(f"  Fold {fold+1}: no positives in val — skipping metrics")
        continue

    roc = roc_auc_score(y_val, proba)
    ap  = average_precision_score(y_val, proba)
    fold_metrics.append({'fold': fold+1, 'roc_auc': roc, 'ap': ap, 'n_val': len(val_idx)})
    print(f"  Fold {fold+1}: ROC-AUC={roc:.3f}  PR-AUC={ap:.3f}  "
          f"(pos={y_val.sum()}, neg={(y_val==0).sum()})")

metrics_df = pd.DataFrame(fold_metrics)
oof_roc = roc_auc_score(y, oof_proba)
oof_ap  = average_precision_score(y, oof_proba)
print(f"\nOOF overall  →  ROC-AUC={oof_roc:.3f}  PR-AUC={oof_ap:.3f}")
print(f"Fold mean    →  ROC-AUC={metrics_df['roc_auc'].mean():.3f} ± "
      f"{metrics_df['roc_auc'].std():.3f}")

# ─── CALIBRATE OOF PROBABILITIES ──────────────────────────────────────────────
print("\nCalibrating probabilities (isotonic regression)...", flush=True)
calibrator = IsotonicRegression(out_of_bounds='clip')
calibrator.fit(oof_proba, y)
oof_cal = calibrator.predict(oof_proba)

# Sanity check: calibrated positive rate should match label rate
print(f"  Label rate:      {y.mean():.4f}")
print(f"  OOF raw mean:    {oof_proba.mean():.4f}")
print(f"  OOF calibrated:  {oof_cal.mean():.4f}")

# ─── FINAL MODEL (full data) ──────────────────────────────────────────────────
print("\nTraining final model on all data...", flush=True)
imputer_final = SimpleImputer(strategy='median')
X_all = imputer_final.fit_transform(X_raw)

final_model = xgb.XGBClassifier(**XGB_PARAMS)
final_model.fit(X_all, y, verbose=False)

# Score every cell
scores_raw = final_model.predict_proba(X_all)[:, 1]
scores_cal = calibrator.predict(scores_raw)

print(f"  Score range: [{scores_cal.min():.4f}, {scores_cal.max():.4f}]")
print(f"  Top-1% threshold: {np.percentile(scores_cal, 99):.4f}")

# ─── FEATURE IMPORTANCE ───────────────────────────────────────────────────────
fi = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature importance (gain):")
for name, val in fi.items():
    bar = '█' * int(val * 40)
    print(f"  {name:<30} {bar} {val:.4f}")

# ─── SHAP VALUES ──────────────────────────────────────────────────────────────
print("\nComputing SHAP values...", flush=True)
explainer = shap.TreeExplainer(final_model)
shap_vals  = explainer.shap_values(X_all)   # shape: (n_cells, n_features)

shap_df = pd.DataFrame(shap_vals, columns=[f'shap_{f}' for f in FEATURES],
                        index=feat.index)

# ─── ASSEMBLE SCORED GRID ─────────────────────────────────────────────────────
scored = feat[['lon', 'lat', LABEL, 'dist_to_nearest_site'] + FEATURES].copy()
scored['score_raw'] = scores_raw
scored['score']     = scores_cal
scored['is_novel']  = (scored['dist_to_nearest_site'] > NOVEL_KM).astype(int)
scored = pd.concat([scored, shap_df], axis=1)

out_path = DATA / 'scored_grid.parquet'
scored.to_parquet(out_path, index=False)
print(f"\nSaved scored grid → {out_path}")

novel_candidates = scored[(scored['is_novel'] == 1) & (scored['is_geothermal'] == 0)]
print(f"Novel candidates (unlabeled, >{NOVEL_KM}km from known): {len(novel_candidates):,}")
print(f"Top-10 novel sites:")
top10 = (novel_candidates.nlargest(10, 'score')
         [['lon','lat','score','hf_mean','gravity_mean','fault_length_holocene']])
print(top10.round(3).to_string(index=False))

# ─── SAVE MODEL ARTIFACTS ─────────────────────────────────────────────────────
artifact = {
    'model':      final_model,
    'imputer':    imputer_final,
    'calibrator': calibrator,
    'features':   FEATURES,
    'oof_roc':    oof_roc,
    'oof_ap':     oof_ap,
}
joblib.dump(artifact, MODELS / 'xgb_model.pkl')
print(f"Saved model → {MODELS / 'xgb_model.pkl'}")

# ─── MLFLOW LOGGING ───────────────────────────────────────────────────────────
try:
    mlflow.set_experiment("geothermal-prospect-scoring")
    with mlflow.start_run(run_name="xgb-spatial-cv"):
        mlflow.log_params({**XGB_PARAMS,
                           'block_deg': BLOCK_DEG,
                           'n_folds':   N_FOLDS,
                           'novel_km':  NOVEL_KM,
                           'n_features': len(FEATURES)})
        mlflow.log_metrics({'oof_roc_auc':   oof_roc,
                            'oof_pr_auc':    oof_ap,
                            'mean_fold_roc': metrics_df['roc_auc'].mean(),
                            'std_fold_roc':  metrics_df['roc_auc'].std(),
                            'n_positives':   int(y.sum()),
                            'n_cells':       len(feat),
                            'n_novel':       len(novel_candidates)})
        mlflow.log_dict(fi.to_dict(), 'feature_importance.json')
        mlflow.sklearn.log_model(final_model, 'model')
    print("Logged to MLflow  (mlflow ui → http://localhost:5000)")
except Exception as e:
    print(f"MLflow logging skipped: {e}")

print("\nDone.")

if __name__ == '__main__':
    pass
