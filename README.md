# AgriAstra

AgriAstra is an AI-powered agriculture assistance web application for farmers, built with Django, MySQL, Bootstrap 5, scikit-learn / XGBoost, ONNX Runtime (ResNet50), Google Gemini API, and Open-Meteo.

## Implemented Modules

- **User Authentication & Farmer Profile (`accounts/`)**: Registration, login/logout, personal and farm details (`FarmerProfile`), and profile picture upload/preview.
- **Farmer Dashboard (`dashboard/`)**: Central responsive workspace linking all modules.
- **Crop Recommendation (`crop_recommendation/`)**: ML crop prediction from N, P, K, temperature, humidity, pH, and rainfall, with saved per-farmer history.
- **Fertilizer Recommendation (`fertilizer_recommendation/`)**: ML fertilizer prediction from soil type, crop type, nutrients, and weather, with saved per-farmer history.
- **Plant Disease Detection (`disease_detection/`)**: Leaf-image disease classification across 38 PlantVillage classes using ResNet50 via ONNX Runtime, with IPM guidance and scan history.
- **Farmer Chatbot / AgriBot (`chatbot/`)**: Natural-language farming assistant powered by the Google Gemini API with MySQL conversation history.
- **Farmer Community (`community/`)**: Paginated farmer feed with text/image posts, likes, comments, and safe read-only public farmer profiles.
- **Weather Information (`weather/`)**: Location search and saved-farm weather lookup using Open-Meteo (current conditions, 7-day forecast, caching, and general farming suggestions).

## Stack

- **Backend**: Python, Django 6.1
- **Database**: MySQL (`agriastra` on `localhost:3306` via `PyMySQL`)
- **Frontend**: HTML, CSS, JavaScript, Bootstrap 5
- **ML / AI**: scikit-learn, XGBoost, ONNX Runtime (`ml/`), Google Gemini REST API
- **Weather**: Open-Meteo Geocoding & Forecast APIs

## Project Layout

| Path | Purpose |
|---|---|
| `agriastra/` | Django project settings, environment loader, and root URLs |
| `accounts/` | Registration, login, logout, and Farmer Profile management |
| `dashboard/` | Farmer home dashboard |
| `crop_recommendation/` | Crop recommendation forms, results, and history |
| `fertilizer_recommendation/` | Fertilizer recommendation forms, results, and history |
| `disease_detection/` | Leaf-image upload, ONNX disease detection, and history |
| `chatbot/` | AgriBot Gemini chatbot and conversation history |
| `community/` | Farmer community feed, likes, comments, and public profiles |
| `weather/` | Open-Meteo weather search, 7-day forecast, and suggestions |
| `ml/` | Datasets, training scripts, saved models, and prediction modules |
| `templates/` | HTML templates |
| `static/` | CSS and static images |
| `media/` | User-uploaded images (git-ignored) |

## Run Locally

The project packages are installed in `venv`.

```powershell
# 1. Copy .env.example to .env and configure SECRET_KEY, MySQL, and GEMINI_API_KEY
.\venv\Scripts\python.exe manage.py check
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py runserver
```

## Run Tests

```powershell
.\venv\Scripts\python.exe manage.py test
```

## URL Map

| URL | App |
|---|---|
| `/admin/` | Django admin |
| `/` | Dashboard |
| `/accounts/` | Authentication & Farmer Profile |
| `/crops/` | Crop recommendation |
| `/fertilizer/` | Fertilizer recommendation |
| `/disease/` | Plant disease detection |
| `/chatbot/` | AgriBot farmer chatbot |
| `/community/` | Farmer community |
| `/weather/` | Weather information |
