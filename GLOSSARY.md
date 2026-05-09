# GeoProspect — Term Sheet

A plain-English reference for every technical term used in this project.

---

## Machine Learning

**XGBoost (Extreme Gradient Boosting)**
A tree-based ML model. Builds many small decision trees one after another, where each new tree corrects the mistakes of the previous ones. Excellent for tabular (spreadsheet-style) data with missing values and class imbalance. This is the primary model in the project.

**CNN (Convolutional Neural Network)**
A type of deep learning model originally designed for images. Instead of looking at individual numbers in a row, it scans a small window (patch) across a 2D grid and learns local spatial patterns. Used here to detect spatial patterns in geophysical maps that hand-crafted features might miss.

**Ensemble**
Combining predictions from multiple models to get a final answer. Here: take the XGBoost score and CNN score for each cell, average them. Cells both models agree on get a higher ensemble score — lower chance of false positives.

**Feature**
A single input variable fed to a model. Examples: `hf_mean`, `dist_nearest_fault`. The model learns which features matter most and how to combine them to predict the output.

**Feature Matrix**
The full table of features — one row per grid cell, one column per feature. The input to model training.

**Label / Target**
The answer the model is trying to predict. Here: `is_geothermal` (1 = known geothermal site nearby, 0 = not known).

**Class Imbalance**
When one class is much rarer than the other. Here ~985 positive cells vs ~40,000 negative cells (ratio ~1:41). A model that just predicts "not geothermal" for everything would be 97.6% accurate but completely useless.

**scale_pos_weight**
An XGBoost parameter that tells the model "treat each positive example as if it appeared 41× more often." Compensates for class imbalance without duplicating data.

**pos_weight (CNN)**
Same idea as `scale_pos_weight` but for the CNN's loss function — positive examples are up-weighted during training.

**Calibration (Isotonic Regression)**
Raw model scores are not true probabilities. A model might output 0.8 but only 40% of those cases are actually positive. Calibration fits a correction curve (isotonic regression) so the scores match real-world rates. After calibration, a score of 0.05 means roughly 5% chance of being geothermal.

**Out-of-Fold (OOF) Predictions**
In k-fold cross-validation, each fold's validation predictions are combined to cover the full dataset — without any data point ever being scored by a model it was trained on. This gives honest, leak-free performance estimates.

**Spatial Block Cross-Validation (GroupKFold)**
Standard random train/test splits leak in geospatial data because neighboring cells share geology. Instead, the map is divided into 3°×3° geographic blocks and each fold holds out an entire block. This tests whether the model generalizes to *new geographies*, not just new cells near ones it already saw.

**ROC-AUC (Receiver Operating Characteristic — Area Under Curve)**
Measures how well a model separates positives from negatives regardless of threshold. 0.5 = random, 1.0 = perfect. For this project: XGBoost 0.753, CNN 0.761.

**PR-AUC (Precision-Recall — Area Under Curve)**
The better metric for imbalanced problems. Measures how many of the model's top-ranked predictions are actually positive (precision) vs how many real positives it catches (recall). Random baseline = label rate = 0.024. XGBoost: 0.057, CNN: 0.067 — both ~2.5× better than random.

**SHAP (SHapley Additive exPlanations)**
A method to explain *why* a model made a specific prediction. For each cell, SHAP assigns a value to each feature showing how much it pushed the score up or down. Example: "this cell scored high mainly because `hf_max` was 240 mW/m² and it was only 8 km from a Holocene fault."

**Sigmoid**
A math function that converts any number to a value between 0 and 1. Used at the CNN output to turn a raw score (logit) into a probability.

**BCEWithLogitsLoss**
The CNN's loss function. BCE = Binary Cross-Entropy — measures how wrong the model's probability prediction is for each cell. "WithLogits" means it applies sigmoid internally for numerical stability.

**Early Stopping**
Training is halted when the model stops improving on the validation set, preventing overfitting. Here: if validation AP doesn't improve for 8 consecutive epochs, training stops.

**Epoch**
One complete pass through the entire training dataset. The CNN trains for up to 30 epochs per fold.

**Patch (5×5)**
For the CNN, instead of feeding one cell's features, a 5×5 window of neighboring cells is extracted (~55 km × 55 km). This gives the model spatial context — not just "what is the heat flow here" but "what does the surrounding geology look like."

**Global Average Pooling (GAP)**
A layer in the CNN that collapses a spatial map into a single vector by averaging. Reduces the 5×5 feature map to one number per channel before the final prediction layer.

**Reflection Padding**
At the edges of the map, cells don't have full 5×5 neighbors. Reflection padding mirrors the existing values inward instead of filling with zeros. Zeros would imply "no geology here" which is geologically wrong at map borders.

**Positive-Unlabeled (PU) Learning**
A framing of this problem: the "negative" class is not truly negative — it contains real geothermal sites that simply haven't been discovered or mapped yet. The model uses `scale_pos_weight` to partially compensate, but a rigorous PU approach (like PU Bagging) would be more correct.

**MLflow**
An experiment tracking tool. Every training run logs metrics (ROC-AUC, PR-AUC), parameters (learning rate, number of folds), and model artifacts. Run `mlflow ui` to browse all experiments in a web interface.

---

## Geoscience

**Heat Flow (mW/m²)**
The rate at which heat from Earth's interior flows up through the crust, measured in milliwatts per square meter. High heat flow means the crust is hot — directly relevant to geothermal energy. Background continental average is ~60–80 mW/m²; geothermal regions often exceed 120–150+.

**Equilibrium Heat Flow**
Heat flow measured from boreholes after the well has had time to equilibrate thermally. Considered the most accurate measurement type. Data from the SMU (Southern Methodist University) geothermal database.

**BHT (Bottom-Hole Temperature)**
Temperature recorded at the bottom of an oil/gas well during drilling. Less precise than equilibrium measurements but far more abundant (wells drilled everywhere for hydrocarbons). Converted to approximate heat flow estimates.

**Bouguer Gravity Anomaly (mGal)**
The difference between observed gravity and the theoretical gravity for that location, after correcting for elevation and terrain. Negative values = rock is less dense than average = often hot, expanded, or thinned crust. Strong negative gravity anomaly is a geothermal indicator in extended terrains like Basin & Range.

**Magnetic Anomaly (nT)**
Deviation from Earth's background magnetic field, measured in nanoTesla. Rocks lose their magnetism above the Curie temperature (~580°C for magnetite). A deep Curie depth = thick hot crust = weaker magnetic signal. Low/negative magnetic anomaly can indicate hot subsurface.

**Curie Depth**
The depth at which crustal rocks are too hot to remain magnetized. Shallower Curie depth = hotter crust near the surface = geothermal potential.

**Quaternary Faults**
Faults (fractures in the Earth's crust) that have been active within the last ~2.6 million years (the Quaternary period). Active faults create permeable pathways that allow hydrothermal fluids to circulate — a key requirement for geothermal energy.

**Holocene Faults (latest Quaternary + historic)**
Faults active within roughly the last 15,000 years (`latest Quaternary`) or within recorded human history (`historic`). These are considered seismically active and most likely to host open fracture networks. The USGS Quaternary fault database does not use the word "Holocene" — these two age classes are the equivalent. Third most important feature in the model (SHAP gain = 0.099).

**Hydrothermal System**
A geothermal system driven by hot water — heat source (magma or hot rock) + fluid (water) + permeability (fractures or porous rock). Most known geothermal power plants exploit hydrothermal systems.

**Basin & Range Province**
A geologic region covering Nevada, western Utah, Arizona, and parts of adjacent states. Characterized by parallel mountain ranges and valleys caused by crustal stretching. Has simultaneously high heat flow, negative gravity, low magnetics, and dense active faulting — making it the highest-scoring region in this model.

**Cascades / Yellowstone**
Volcanic systems in the Pacific Northwest and Wyoming with exceptionally high heat flow. Known geothermal sites cluster here. Serve as anchor points that help the model learn what extreme geothermal signal looks like.

---

## Data & Pipeline

**Parquet**
A columnar file format for storing tabular data efficiently. Much faster to read than CSV for large datasets. Used as the handoff format between pipeline stages — `feature_matrix.parquet` and `scored_grid.parquet`.

**KD-Tree**
A spatial data structure that organizes points so you can quickly find all points within a given radius. Used in feature engineering to answer "which heat flow measurements are within 0.5° of this cell?" in milliseconds instead of checking every measurement.

**KDE (Kernel Density Estimation)**
A smooth estimate of a probability distribution. The KDE Analysis tab shows the distribution of heat flow/gravity/magnetics for known geothermal sites (red) vs random background locations (blue). Separation between the curves = the feature has predictive signal.

**0.1° Grid Cell**
The spatial resolution of the feature matrix. One degree of latitude ≈ 111 km, so 0.1° ≈ 11 km. The entire Western US is divided into a 230 × 180 grid of these cells (~41,400 total).

**0.5° Radius Aggregation**
For each grid cell, all data points within 0.5° (~55 km) are collected and summarized (mean, max, count). This radius was chosen to ensure enough heat flow measurements are captured per cell given the sparse measurement network.

**Novel Candidate**
A grid cell that scores high AND is far (>50 km) from any already-known geothermal site AND is not labeled positive. These are the actionable predictions — locations worth investigating that haven't been mapped yet.

**LABEL_RADIUS (0.05°)**
A cell is labeled `is_geothermal = 1` if a known site exists within 0.05° (~5.5 km) of its center. Tight radius to reflect the actual discovery problem. A wider radius (e.g. 0.15°) inflates the positive class to ~15% and makes the problem artificially easy.

**Dash**
A Python framework for building interactive web dashboards. `app.py` runs a Dash app on `localhost:8050` with 12 tabs, callbacks, and interactive maps — no frontend code required.

**Scattergeo**
A Plotly trace type for plotting points on a geographic map. Used for all map visualizations in the dashboard.

**Imputation**
Filling in missing values. Some cells have no nearby heat flow measurements → `hf_mean` is NaN. Before training, NaNs are filled with the column median so the model can still use the row.
