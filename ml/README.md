# AgriAstra — Crop Recommendation ML Pipeline (Phase 3)

This folder holds the dataset, training script, saved model artifacts, and reusable prediction helper for the **Crop Recommendation** feature. Machine learning logic is kept separate from Django views.

## 1. Dataset Details

- **Name:** Crop Recommendation Dataset (originally published by Atharva Ingle on Kaggle)
- **Source URL:** https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
- **Download Mirror Used:** https://raw.githubusercontent.com/PAIshanMadusha/crop-recommendation-model/main/dataset/Crop_recommendation.csv
- **License:** Apache 2.0
- **Local File:** `ml/data/Crop_recommendation.csv` (147,833 bytes)
- **SHA-256:** `808e1d84a544647f1ab2fdae04f434b1842692d6be09eee18a5c2d43eb78d77c`
- **Rows / Columns:** 2,200 rows × 8 columns (0 missing values, 0 exact duplicates, 0 feature-only duplicates)
- **Classes:** 22 balanced crops (100 samples each):
  `apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`, `grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`, `mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`, `rice`, `watermelon`

### Input Features & Observed Dataset Ranges

| Column | Description | Min | Max | Mean |
|---|---|---|---|---|
| `N` | Nitrogen content ratio in soil | 0.00 | 140.00 | 50.55 |
| `P` | Phosphorus content ratio in soil | 5.00 | 145.00 | 53.36 |
| `K` | Potassium content ratio in soil | 5.00 | 205.00 | 48.15 |
| `temperature` | Average temperature (°C) | 8.83 | 43.68 | 25.62 |
| `humidity` | Relative humidity (%) | 14.26 | 99.98 | 71.48 |
| `ph` | Soil pH value | 3.50 | 9.94 | 6.47 |
| `rainfall` | Rainfall (mm) | 20.21 | 298.56 | 103.46 |

## 2. Preprocessing & Leakage Prevention

- Verified all required columns, stripped/lowercased labels, checked missing values and duplicates (none found), and cast features to numeric types.
- Performed a **stratified 80/20 train/test split** (`1,760` train rows / `440` test rows, `random_state=42`).
- Fitted `LabelEncoder` strictly on `y_train` and transformed `y_test`.
- No feature scaling is applied because both candidate algorithms (Random Forest and XGBoost) are tree-based and scale-invariant.
- Ran **5-fold Stratified Cross-Validation** exclusively on the training set before fitting the final models on `X_train` and evaluating on the held-out test set.

## 3. Model Comparison & Actual Results

Selection criterion: **highest held-out test Macro F1-score** (tie-break: 5-fold CV Macro F1 mean, then test Accuracy).

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 |
|---|---|---|---|---|---|---|
| **Random Forest** (`n_estimators=200`) | **0.9943 ± 0.0048** | **0.9943 ± 0.0048** | **0.9955** | **0.9957** | **0.9955** | **0.9955** |
| XGBoost (`n_estimators=200, max_depth=6, lr=0.1`) | 0.9932 ± 0.0034 | 0.9932 ± 0.0034 | 0.9886 | 0.9896 | 0.9886 | 0.9885 |

**Selected model:** **Random Forest** (438 / 440 held-out test predictions correct).

> **Important limitation:** This public benchmark dataset has tightly clustered, well-separated crop distributions, which explains the ~99.5% test accuracy. Real-world farm data with sensor noise, regional varieties, and overlapping climates will generally achieve lower accuracy.

## 4. Saved Artifacts (`ml/models/`)

- `crop_model.joblib` — Serialized Random Forest classifier (`~7.1 MB`)
- `crop_label_encoder.joblib` — Fitted `LabelEncoder` mapping integer indices to crop names
- `crop_model_metadata.json` — Full dataset stats, SHA-256, feature order, class names, CV/test metrics, confusion matrices, and library versions

To retrain:

```powershell
.\venv\Scripts\python.exe ml\train_crop_model.py
```

## 5. How Django Integrates with the ML Model

1. Farmer submits the 7 inputs at `/crops/`.
2. `CropRecommendationForm` (`crop_recommendation/forms.py`) validates types and agronomic bounds on the server side.
3. `recommend_crop` view (`crop_recommendation/views.py`) calls `predict_crop(...)` from `ml/crop_predictor.py`.
4. `ml/crop_predictor.py` loads and caches the saved `.joblib` artifacts **once per process** (thread-safe, never retraining per request) and builds a named `pandas.DataFrame` matching the training feature order.
5. If model files are missing or unreadable, `ModelNotAvailableError` is raised and handled gracefully with a user-friendly Django error message.
6. The prediction and input values are saved to MySQL in the `CropRecommendation` model linked to `request.user`.
7. Using the Post/Redirect/Get pattern, the farmer is redirected to `/crops/result/<pk>/`, which verifies ownership (`farmer=request.user`) and displays the recommended crop, crop photo, real `predict_proba` probability breakdown (when present in session), and submitted inputs.
8. Previous predictions are listed privately at `/crops/history/`.
