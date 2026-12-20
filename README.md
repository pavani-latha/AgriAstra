# AgriAstra

**AgriAstra** is an AI-powered smart agriculture web application built with **Django**, **MySQL**, **Bootstrap 5**, **scikit-learn / XGBoost**, **ONNX Runtime (ResNet50)**, the **Google Gemini REST API**, and **Open-Meteo**. It unifies soil-based crop and fertilizer recommendations, leaf-image plant disease detection, an agriculture-focused AI chatbot (**AgriBot**), a farmer community feed, and localized weather forecasts into a single responsive web workspace.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Proposed Solution](#proposed-solution)
- [System Workflow](#system-workflow)
- [Architecture Diagram](#architecture-diagram)
- [Implemented Modules (9 Modules)](#implemented-modules-9-modules)
- [Technologies Used](#technologies-used)
- [Dataset Details, Sources, Licenses & Citations](#dataset-details-sources-licenses--citations)
- [Machine Learning Models & Working](#machine-learning-models--working)
- [Model Evaluation Metrics](#model-evaluation-metrics)
- [ONNX Model Integration](#onnx-model-integration)
- [Gemini API Chatbot Integration](#gemini-api-chatbot-integration)
- [MySQL Database Details](#mysql-database-details)
- [Project Folder Structure](#project-folder-structure)
- [Installation & Setup](#installation--setup)
- [Environment Variable Configuration](#environment-variable-configuration)
- [Running the Application](#running-the-application)
- [Application Screenshots](#application-screenshots)
- [Testing Results](#testing-results)
- [Security Considerations](#security-considerations)
- [Future Enhancements](#future-enhancements)
- [Contributors & Acknowledgements](#contributors--acknowledgements)

---

## Problem Statement

Smallholder and regional farmers often rely on fragmented tools or guesswork when making critical decisions about crop selection, fertilizer application, plant disease diagnosis, and weather-aware planning. Laboratory soil testing and in-person agronomy support are not always immediately accessible, while generic online information lacks context for local soil nutrients, crop types, and recent weather conditions.

## Project Objectives

- Provide an accessible, unified web platform where farmers can manage their farm profile and access AI-assisted tools in one place.
- Recommend suitable crops from soil NPK values, pH, temperature, humidity, and rainfall.
- Recommend appropriate fertilizers from soil type, crop type, soil nutrients, moisture, and weather inputs.
- Classify crop leaf diseases from uploaded images using an efficient CPU-compatible ONNX ResNet50 model with actionable Integrated Pest Management (IPM) guidance.
- Deliver an agriculture-scoped conversational assistant (**AgriBot**) with persistent conversation history.
- Foster peer knowledge sharing through a farmer community feed and provide 7-day localized weather forecasts.

## Proposed Solution

AgriAstra integrates three trained machine learning pipelines (Random Forest for crop recommendation, Random Forest for fertilizer recommendation, and ResNet50 exported to ONNX for plant disease detection), external REST services (Google Gemini API and Open-Meteo), and persistent MySQL storage behind a Django web interface with server-side validation, per-user history tracking, and role/ownership checks.

## System Workflow

1. **Authentication & Profile Setup**: A farmer registers or logs in via `/accounts/` and optionally records farm details in `FarmerProfile`.
2. **Dashboard Navigation**: After login, `/ ` (`dashboard/`) presents all modules in a responsive workspace.
3. **ML Predictions (`/crops/`, `/fertilizer/`, `/disease/`)**:
   - Farmer submits soil/weather parameters or uploads a crop leaf image.
   - Django forms validate inputs server-side and call decoupled prediction helpers in `ml/`.
   - Cached `.joblib` or `.onnx` models return predictions and probabilities, which are saved to MySQL and shown via Post/Redirect/Get on user-owned result and history pages.
4. **AgriBot Chat (`/chatbot/`)**: Farmer messages are validated, combined with recent conversation turns and an agriculture-scoped system instruction, sent to the Google Gemini REST API, and persisted in MySQL.
5. **Community & Weather (`/community/`, `/weather/`)**: Farmers share posts/comments/likes and query Open-Meteo for current conditions and 7-day forecasts (cached for 15 minutes).

## Architecture Diagram

```mermaid
flowchart TD
    User["Farmer Browser (HTML / CSS / JS / Bootstrap 5)"] --> Django["Django 6.1.3 Application (agriastra/)"]

    subgraph Apps["9 URL-Mapped Modules"]
        Auth["accounts/ (/accounts/)"]
        Dash["dashboard/ (/)"]
        Crop["crop_recommendation/ (/crops/)"]
        Fert["fertilizer_recommendation/ (/fertilizer/)"]
        Dis["disease_detection/ (/disease/)"]
        Chat["chatbot/ (/chatbot/)"]
        Comm["community/ (/community/)"]
        Wea["weather/ (/weather/)"]
        Adm["Django Admin (/admin/)"]
    end

    Django --> Apps
    Apps --> DB["MySQL Database (agriastra, utf8mb4 via PyMySQL)"]
    Crop --> CropML["ml/crop_predictor.py (Random Forest .joblib)"]
    Fert --> FertML["ml/fertilizer_predictor.py (Random Forest .joblib)"]
    Dis --> OnnxML["ml/disease_predictor.py (ONNX Runtime ResNet50 .onnx)"]
    Chat --> Gemini["Google Gemini REST API"]
    Wea --> OpenMeteo["Open-Meteo Geocoding & Forecast APIs"]
```

## Implemented Modules (9 Modules)

| # | Module | URL | Description |
|---|---|---|---|
| 1 | **User Authentication & Farmer Profile** (`accounts/`) | `/accounts/` | Registration, login/logout, personal and farm details (`FarmerProfile`), and profile picture upload/preview. |
| 2 | **Farmer Dashboard** (`dashboard/`) | `/` | Central responsive workspace linking all agricultural tools and recent activity. |
| 3 | **Crop Recommendation** (`crop_recommendation/`) | `/crops/` | ML crop prediction across 22 crops from `N`, `P`, `K`, temperature, humidity, pH, and rainfall, with saved per-farmer history. |
| 4 | **Fertilizer Recommendation** (`fertilizer_recommendation/`) | `/fertilizer/` | ML fertilizer prediction across 7 fertilizers from soil type, crop type, `N`, `P`, `K`, temperature, humidity, and moisture, with saved history. |
| 5 | **Plant Disease Detection** (`disease_detection/`) | `/disease/` | Leaf-image classification across 38 PlantVillage classes using ResNet50 via ONNX Runtime, with IPM guidance and scan history. |
**Evaluation note:** The reported 99.53% accuracy was measured on the held-out PlantVillage test dataset. Performance on real-world farm images may differ because of variations in lighting, backgrounds, image quality, and unseen disease conditions.
| 6 | **Farmer Chatbot / AgriBot** (`chatbot/`) | `/chatbot/` | Natural-language farming assistant powered by the Google Gemini API with MySQL conversation history. |
| 7 | **Farmer Community** (`community/`) | `/community/` | Paginated farmer feed supporting text/image posts, likes, comments, post/comment editing, and read-only public farmer profiles. |
| 8 | **Weather Information** (`weather/`) | `/weather/` | Location search and saved-farm weather lookup using Open-Meteo (current conditions, 7-day forecast, `LocMemCache` caching, and general farming suggestions). |
| 9 | **Django Admin** (`django.contrib.admin`) | `/admin/` | Administrative interface for managing users, farmer profiles, ML history records, community posts, and chatbot logs. |

## Technologies Used

| Category | Technology | Purpose |
|---|---|---|
| **Backend** | Python, Django `6.1.3` | Web framework, ORM, forms, authentication, CSRF/security middleware, and URL routing |
| **Database** | MySQL (`PyMySQL 1.2.4`) | Primary relational database (`agriastra`, `utf8mb4` charset); SQLite supported via `DB_ENGINE` |
| **Frontend** | HTML, CSS, JavaScript, Bootstrap 5 | Responsive UI, templates, forms, and interactive community/chat views |
| **Tabular ML** | `scikit-learn 1.9.1`, `xgboost 3.4.1`, `pandas 3.1.1`, `joblib 1.6.0` | Training, 5-fold stratified CV, evaluation, and serialization of crop and fertilizer models |
| **Deep Learning / Inference** | `onnxruntime 1.32.0`, `numpy 2.5.5`, `pillow 13.0.0` | CPU-only ResNet50 ONNX inference and image preprocessing without runtime TensorFlow |
| **Conversational AI** | Google Gemini REST API (`requests 2.34.2`) | AgriBot natural-language farming assistant |
| **Weather Data** | Open-Meteo Geocoding & Forecast APIs | Free weather lookup and 7-day forecasts (no API key required) |
| **Large File Storage** | Git LFS | Versioning and hosting `ml/models/disease_resnet50.onnx` (~94 MB) |

## Dataset Details, Sources, Licenses & Citations

### 1. Crop Recommendation Dataset
- **Source**: [Crop Recommendation Dataset (Atharva Ingle, Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) ([mirror](https://raw.githubusercontent.com/PAIshanMadusha/crop-recommendation-model/main/dataset/Crop_recommendation.csv))
- **License**: Apache 2.0
- **Local File**: `ml/data/Crop_recommendation.csv` (147,833 bytes)
- **Details**: 2,200 rows × 8 columns (0 missing values, 0 duplicates); 22 balanced crop classes (100 samples each); 7 numeric features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`).

### 2. Fertilizer Prediction Dataset
- **Source**: [Fertilizer Prediction Dataset (G D Abhishek, Kaggle)](https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction) / [Hugging Face mirror (`kaifahmad/Fertilizer-Prediction`)](https://huggingface.co/datasets/kaifahmad/Fertilizer-Prediction/resolve/main/Fertilizer%20Prediction.csv)
- **License**: Apache 2.0 on Hugging Face mirror (`Unknown` on original Kaggle card)
- **Local File**: `ml/data/Fertilizer_Prediction.csv`
- **Details**: 99 rows (0 missing values, 0 duplicates); 7 fertilizer classes (`10-26-26`, `14-35-14`, `17-17-17`, `20-20`, `28-28`, `DAP`, `Urea`), 5 soil types (`Black`, `Clayey`, `Loamy`, `Red`, `Sandy`), and 11 crop types (`Barley`, `Cotton`, `Ground Nuts`, `Maize`, `Millets`, `Oil seeds`, `Paddy`, `Pulses`, `Sugarcane`, `Tobacco`, `Wheat`).

### 3. PlantVillage Dataset (Plant Disease Detection)
- **Source**: [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) / [Hugging Face (`mohanty/PlantVillage`)](https://huggingface.co/datasets/mohanty/PlantVillage)
- **License**: Creative Commons Attribution-ShareAlike 3.0 Unported (**CC BY-SA 3.0**) — see [`ml/models/ATTRIBUTION_AND_LICENSE.txt`](ml/models/ATTRIBUTION_AND_LICENSE.txt)
- **Citation**:
  > Mohanty, S. P., Hughes, D. P., & Salathe, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
- **Details**: 54,284 usable unique color images across 38 crop/disease classes (20,015 unique leaf groups; 21 duplicate MD5 images removed).

## Machine Learning Models & Working

All ML inference code is decoupled from Django views inside `ml/`, loading serialized artifacts **once per process** with thread-safe locking (`threading.Lock`) and raising explicit availability errors if artifacts are missing.

1. **Crop Recommendation (`ml/train_crop_model.py`, `ml/crop_predictor.py`)**:
   - Stratified 80/20 split (1,760 train / 440 test, `random_state=42`), `LabelEncoder` fit on `y_train` only.
   - Compares Random Forest (`n_estimators=200`) vs. XGBoost (`n_estimators=200, max_depth=6, lr=0.1`) using 5-fold Stratified Cross-Validation.
   - Saves `crop_model.joblib` (Random Forest) and `crop_label_encoder.joblib`.
2. **Fertilizer Recommendation (`ml/train_fertilizer_model.py`, `ml/fertilizer_predictor.py`)**:
   - Stratified 80/20 split (79 train / 20 test, `random_state=42`).
   - Compares Random Forest, XGBoost, and Logistic Regression using 5-fold Stratified CV Macro F1-score.
   - Saves `fertilizer_model.joblib` (Random Forest) and `fertilizer_label_encoder.joblib`.
   - *Limitation*: Small 99-row benchmark dataset where N/P/K values correlate with nutrient-matched fertilizers; always validate dosages with a local soil test.
3. **Plant Disease Detection (`ml/notebooks/train_disease_resnet50_colab.ipynb`, `ml/disease_predictor.py`)**:
   - Transfer learning on `torchvision.models.resnet50` (`ResNet50_Weights.IMAGENET1K_V2`) trained on a Tesla T4 GPU (3 head epochs + 6 fine-tuning epochs, `48.19` minutes).
   - `StratifiedGroupKFold(n_splits=20)` grouped by `leaf_id` (37,999 train / 8,142 val / 8,143 test; 0 leaf overlap, 0 MD5 overlap).
   - *Limitation*: PlantVillage images have uniform laboratory backgrounds; cluttered field photos or diseases outside the 38 classes may yield lower accuracy.

## Model Evaluation Metrics

### Crop Recommendation (`ml/models/crop_model_metadata.json`)
| Model | 5-Fold CV Accuracy | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|
| **Random Forest (Selected)** | **0.9943 ± 0.0048** | **0.9943 ± 0.0048** | **0.9955** (438/440) | **0.9955** |
| XGBoost | 0.9932 ± 0.0034 | 0.9932 ± 0.0034 | 0.9886 | 0.9885 |

### Fertilizer Recommendation (`ml/models/fertilizer_model_metadata.json`)
| Model | 5-Fold CV Accuracy | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|
| **Random Forest (Selected)** | **0.9617 ± 0.0504** | **0.9448 ± 0.0709** | **1.0000** (20/20) | **1.0000** |
| XGBoost | 0.9483 ± 0.0495 | 0.8943 ± 0.0984 | 1.0000 | 1.0000 |
| Logistic Regression | 0.9367 ± 0.0559 | 0.8714 ± 0.1061 | 1.0000 | 1.0000 |

### Plant Disease Detection (`ml/models/metadata.json`)
| Model | Best Val Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Mean Top-1 Confidence |
|---|---|---|---|---|---|---|
| **ResNet50 (ONNX)** | **0.9930** | **0.9953** | **0.9939** | **0.9925** | **0.9931** | **0.9451** |

## ONNX Model Integration

- The trained PyTorch ResNet50 model is exported to **ONNX (opset 17)** as `ml/models/disease_resnet50.onnx` (tracked via Git LFS; `.pt` weights are excluded via `.gitignore`).
- `ml/disease_predictor.py` initializes `onnxruntime.InferenceSession` with `CPUExecutionProvider`, eliminating TensorFlow/PyTorch runtime dependencies during Django inference.
- Uploaded images are safely decoded with Pillow (`InvalidImageError` on corrupt files), EXIF-oriented, converted to RGB, resized to `224 × 224` (direct bilinear), rescaled by `1/255.0`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, and transposed to NCHW `float32`.
- Raw logits (`logits` output tensor) are converted to probabilities via softmax, with a `60.0%` low-confidence warning threshold.

## Gemini API Chatbot Integration

- Implemented in `chatbot/services.py` using the Google Gemini REST endpoint (`https://generativelanguage.googleapis.com/v1beta/models`), defaulting to `gemini-3.5-flash-lite` (configurable via `GEMINI_MODEL`).
- Enforces an agriculture-scoped `SYSTEM_INSTRUCTION` for **AgriBot** (crop selection, fertilizers, plant diseases/IPM, irrigation/soil management, and polite refusal of non-agricultural topics).
- Supports up to `8` recent conversation turns (`MAX_HISTORY_TURNS`), a `2000`-character message limit (`MAX_MESSAGE_LENGTH`), `1536` max output tokens, `10s` connect / `60s` read timeout (configurable), 1 transient retry, and automatic API key redaction in logs.

## MySQL Database Details

- Configured in `agriastra/settings.py` using `PyMySQL` (`django.db.backends.mysql`) with `utf8mb4` charset on `localhost:3306` and database name `agriastra` by default.
- Credentials (`DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `DB_NAME`) are loaded from `.env` via `agriastra/env.py` and are never hardcoded.
- Setting `DB_ENGINE=django.db.backends.sqlite3` switches to a local SQLite database if needed.

## Project Folder Structure

```text
AgriAstra/
├── accounts/                   # Auth, registration, FarmerProfile
├── agriastra/                  # Project settings, custom .env loader, root URLs
├── chatbot/                    # AgriBot Gemini REST service & chat history
├── community/                  # Farmer feed, likes, comments, public profiles
├── crop_recommendation/        # Crop recommendation views, forms, models
├── dashboard/                  # Central farmer dashboard
├── disease_detection/          # ONNX disease detection views, IPM info, history
├── fertilizer_recommendation/  # Fertilizer recommendation views, forms, models
├── weather/                    # Open-Meteo geocoding, 7-day forecast, caching
├── ml/
│   ├── data/                   # Crop_recommendation.csv, Fertilizer_Prediction.csv
│   ├── models/                 # .onnx (LFS), .joblib, metadata JSONs, plots, license
│   ├── notebooks/              # Colab training notebook for ResNet50
│   ├── crop_predictor.py       # Cached crop inference helper
│   ├── fertilizer_predictor.py # Cached fertilizer inference helper
│   ├── disease_predictor.py    # Cached ONNX ResNet50 inference helper
│   ├── train_crop_model.py     # Crop model training & evaluation script
│   ├── train_fertilizer_model.py # Fertilizer model training & evaluation script
│   └── README.md               # Detailed crop ML pipeline notes
├── static/                     # CSS and WebP static assets
├── templates/                  # Django HTML templates for all apps
├── .env.example                # Safe environment variable template
├── .gitattributes              # Git LFS tracking rule (*.onnx)
├── .gitignore                  # Excludes .env, *.sql, db.sqlite3, venv/, media/, *.pt
├── manage.py
├── README.md
└── requirements.txt
```

## Installation & Setup

1. **Prerequisites**: Python 3.12+, MySQL Server, Git, and [Git LFS](https://git-lfs.com/).
2. **Clone the repository (with LFS assets)**:
   ```powershell
   git lfs install
   git clone https://github.com/pavani-latha/AgriAstra.git
   cd AgriAstra
   ```
3. **Create and activate a virtual environment, then install dependencies**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. **Create the MySQL database**:
   ```sql
   CREATE DATABASE agriastra CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   ```

## Environment Variable Configuration

Copy `.env.example` to `.env` (never commit `.env`) and fill in your private values:

| Variable | Description | Example / Default |
|---|---|---|
| `SECRET_KEY` | Required Django secret key (`ImproperlyConfigured` if empty) | `replace-with-a-long-random-string` |
| `DEBUG` | Enable debug mode (`True` for local dev, `False` for production) | `True` |
| `ALLOWED_HOSTS` | Comma-separated allowed hostnames | *(empty in local dev)* |
| `DB_ENGINE` | Django database backend | `django.db.backends.mysql` |
| `DB_NAME` | Database name | `agriastra` |
| `DB_USER` | MySQL username | `root` |
| `DB_PASSWORD` | MySQL password (keep private in `.env`) | `replace-with-your-mysql-password` |
| `DB_HOST` | MySQL host | `localhost` |
| `DB_PORT` | MySQL port | `3306` |
| `GEMINI_API_KEY` | Google AI Studio API key for AgriBot | `replace-with-your-gemini-api-key` |
| `GEMINI_MODEL` | Gemini model ID | `gemini-3.5-flash-lite` |
| `GEMINI_TIMEOUT_SECONDS` | Request timeout in seconds | `60` |
| `GEMINI_THINKING_LEVEL` | Optional (`low`, `medium`, `high`) | *(empty)* |

## Running the Application

```powershell
.\venv\Scripts\python.exe manage.py check
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py runserver
```

Optional: create an admin user with `.\venv\Scripts\python.exe manage.py createsuperuser`, then visit `http://127.0.0.1:8000/`.

## Application Screenshots & ML Plots

> ## Application Screenshots

### Authentication & Dashboard
![Login](screenshots/01-login.png)
![Home Dashboard](screenshots/02-home-top.png)
![Dashboard Features](screenshots/03-home-features.png)
![Farmer Profile](screenshots/04-profile.png)

### Crop Recommendation
![Crop Form](screenshots/05-crop-form.png)
![Crop Result](screenshots/06-crop-result.png)
![Crop History](screenshots/07-crop-history.png)

### Fertilizer Recommendation
![Fertilizer Form](screenshots/08-fertilizer-form.png)
![Fertilizer Result](screenshots/09-fertilizer-result.png)
![Fertilizer History](screenshots/10-fertilizer-history.png)

### Plant Disease Detection
![Disease Upload](screenshots/11-disease-upload.png)
![Disease Result](screenshots/12-disease-result.png)
![Disease History](screenshots/13-disease-history.png)

### AgriBot Chatbot
![AgriBot Chatbot](screenshots/14-chatbot.png)

### Farmer Community
![Community Feed](screenshots/15-community-feed.png)

### Weather
![Weather Information](screenshots/16-weather.png)

### ML Evaluation Plots
![Training and Validation Curves](ml/models/training_curves.png)
![Confusion Matrix](ml/models/confusion_matrix.png)
![Class Distribution](ml/models/class_distribution.png)

## Testing Results

- **Automated Test Suite**: **127/127** Django tests passing across the 8 application modules (`accounts`, `dashboard`, `crop_recommendation`, `fertilizer_recommendation`, `disease_detection`, `chatbot`, `community`, `weather`).
  ```powershell
  .\venv\Scripts\python.exe manage.py test
  ```
- **Browser Testing**: Verified end-to-end across dashboard navigation, authentication, ML prediction forms/history, AgriBot chat, community interactions, and weather lookup.

## Security Considerations

- **Secret Management**: `SECRET_KEY` is mandatory (`ImproperlyConfigured` if unset); `.env`, `*.sql`, `db.sqlite3`, `media/`, `.venv/`, `venv/`, and `ml/models/disease_resnet50.pt` are excluded via `.gitignore`.
- **Production Hardening**: When `DEBUG=False`, `agriastra/settings.py` automatically enables `SECURE_SSL_REDIRECT`, `SESSION_COOKIE_SECURE`, `CSRF_COOKIE_SECURE`, `SECURE_HSTS_SECONDS=31536000`, and `SECURE_HSTS_INCLUDE_SUBDOMAINS`.
- **HTTP & Frame Protections**: `SECURE_CONTENT_TYPE_NOSNIFF = True`, `X_FRAME_OPTIONS = "DENY"`, Django CSRF middleware, and built-in password validators.
- **Data Isolation & Log Safety**: Prediction/scan histories and chat logs are scoped to `request.user`; Gemini error logs redact `GEMINI_API_KEY`.

## Future Enhancements

- Add web application UI screenshots to `docs/` and embed them in `README.md`.
- Expand plant disease coverage beyond the 38 PlantVillage classes with field-background leaf images.
- Support regional/multilingual UI and AgriBot responses.
- Add automated CI/CD checks (linting and Django test runs on pull requests).

## Contributors & Acknowledgements

- **Project Author**: [pavani-latha](https://github.com/pavani-latha)
- **Datasets & Open-Source Tools**:
  - [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (Mohanty et al., 2016, CC BY-SA 3.0)
  - [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) (Atharva Ingle, Apache 2.0)
  - [Fertilizer Prediction Dataset](https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction) (G D Abhishek / Hugging Face mirror)
  - Django, PyMySQL, Bootstrap 5, scikit-learn, XGBoost, ONNX Runtime, Google Gemini API, and Open-Meteo
