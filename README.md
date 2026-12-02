# ShiftShield AI

**Intelligent Heat-Risk Prediction, Explainable AI, and Workload Scheduling for Outdoor Workforces**

ShiftShield AI is a full-stack Python, Flask, and Scikit-learn web application designed to help site supervisors monitor environmental heat stress, predict hourly heat-risk categories, understand model decisions through Explainable AI, and schedule physically demanding outdoor tasks into cooler shift windows.

---

## 1. Project Overview

Outdoor workers in solar construction, highway maintenance, and port logistics face rapidly changing heat stress driven by air temperature, humidity, wind speed, solar radiation, physical workload, clothing/PPE, and acclimatisation status. ShiftShield AI combines:
- **Live weather retrieval** via the Open-Meteo Geocoding and Forecast APIs (with clear offline fallback handling)
- **Machine-learning heat-risk classification** (`LogisticRegression` vs. `RandomForestClassifier` trained in Scikit-learn)
- **Model-based Explainable AI (XAI)** distinguishing global feature importance from per-prediction feature attributions
- **Rule-based intelligent workload scheduling** with non-blocking background execution, conflict detection, and configurable supervisor rest policies

---

## 2. Problem Statement

Supervisors managing outdoor crews often rely on static daily temperature forecasts that ignore:
- The combined effect of **humidity, wind cooling, solar radiation, PPE, and physical exertion**
- **Peak heat windows** where heavy tasks (e.g., trenching, post driving, asphalt patching) should be shifted to cooler morning hours
- **Crew-specific constraints** such as unacclimatised workers, crew size availability, and mandatory recovery breaks
- **Transparency**, making it difficult for workers and supervisors to understand *why* a task was flagged or rescheduled

---

## 3. Key Features

- **Main Dashboard**: Real-time KPI summary cards, hourly temperature & AI heat-risk SVG curve, site weather snapshot with live Open-Meteo city search, last-updated timestamp, and supervisor alerts.
- **Heat Risk Monitoring & What-If Simulator**: Interactive sliders for temperature, humidity, wind speed, and physical workload connected to the trained Scikit-learn model via `POST /api/risk-prediction`.
- **Worker & Task Management**: Filterable crew roster (acclimatisation, sensitivity tier, field/shade status toggle) and outdoor task queue with safety flags (`Safe Window` vs. `Reschedule Needed`).
- **Smart Work Scheduler & Background Runner**:
  - Compares **Original Plan** vs. **AI Optimized** shift timelines.
  - Moves strenuous `Heavy` tasks to cooler periods, schedules `Light` tasks into permitted higher-risk windows with mandatory recovery breaks, and flags worker-availability or heat-policy conflicts.
  - Non-blocking background job execution (`POST /api/scheduler/run`, `GET /api/scheduler/status`) with reloader-safe singleton locking and structured logging.
- **Explainable AI (XAI) Inspector**:
  - **Global Feature Importance** extracted directly from the trained model's coefficients.
  - **Individual Prediction Explanation** showing top risk-raising and risk-lowering drivers in plain English, class probability distribution, and test-set evaluation metrics (confusion matrix + per-class Precision/Recall/F1).

---

## 4. Technologies Used

| Layer | Technologies |
|---|---|
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (ES6+), inline SVG charts |
| **Backend** | Python 3, Flask (`>=3.0.0`) |
| **Data Processing** | Pandas (`>=2.0.0`), NumPy (`>=1.26.0`) |
| **Machine Learning** | Scikit-learn (`>=1.4.0`), Joblib (`>=1.3.0`) |
| **Weather Integration** | Open-Meteo Geocoding API & Forecast API (via Python `urllib`) |
| **Background Scheduling** | Python `threading`, `logging`, and rule-based scheduling engine |
| **Testing** | Python `unittest` (29 automated tests across API, ML, XAI, weather, scheduler, and security) |

---

## 5. System Architecture

```mermaid
flowchart LR
    UI["Frontend Dashboard\n(HTML / CSS / Vanilla JS)"] -->|Fetch JSON| API["Flask Backend\n(app.py + validators.py)"]
    API -->|/api/weather| WX["Open-Meteo Service\n(open_meteo_service.py)"]
    WX -->|HTTP GET| OM["Open-Meteo Geocoding\n& Forecast APIs"]
    API -->|/api/risk-prediction| PR["Predictor Service\n(predictor_service.py)"]
    PR -->|Loads at startup| PKL["Trained Model Bundle\n(models/heat_risk_model.pkl)"]
    PR --> XAI["Explainable AI Service\n(explain_service.py)"]
    API -->|/api/schedule & /api/scheduler/*| BG["Background Scheduler\n(background_scheduler.py)"]
    BG --> SCH["Workload Scheduler\n(scheduler_service.py)"]
```

### Project Structure

```text
ShiftShield-AI/
├── app.py                              # Flask app factory, routes, security headers & error handlers
├── config.py                           # Environment-backed configuration & validation constants
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template (no secrets)
├── data/
│   ├── raw/worker_heat_raw.csv         # 1,200-row synthetic development dataset
│   └── processed/heat_training_ready.csv
├── ml/
│   ├── generate_synthetic_dataset.py   # Synthetic dataset generator
│   ├── preprocess.py                   # Cleaning, bounds checking, Heat Index & feature engineering
│   ├── train_model.py                  # Stratified split, class balancing, evaluation & model export
│   └── predict.py                      # Standalone model inference helper
├── models/
│   ├── heat_risk_model.pkl             # Serialized Scikit-learn pipeline + metadata
│   └── model_metrics.json              # Held-out test-set metrics & confusion matrix
├── services/
│   ├── open_meteo_service.py           # Open-Meteo geocoding & forecast client
│   ├── weather_service.py              # Live city weather + sample site fallback
│   ├── predictor_service.py            # Startup model loader & prediction gateway
│   ├── explain_service.py              # Global & per-prediction model-based XAI
│   ├── scheduler_service.py            # Rule-based workload scheduling & conflict detection
│   ├── background_scheduler.py         # Non-blocking daemon runner & job status tracker
│   ├── validators.py                   # Strict backend input validation
│   └── sample_data.py                  # Pre-loaded demo sites (Phoenix, Austin, Tampa)
├── static/
│   ├── css/style.css
│   └── js/main.js
├── templates/
│   └── index.html
└── tests/
    ├── test_api.py
    ├── test_background_scheduler.py
    ├── test_explain.py
    ├── test_ml_pipeline.py
    ├── test_scheduler.py
    ├── test_security.py
    └── test_weather.py
```

---

## 6. Machine Learning Workflow

1. **Preprocessing (`ml/preprocess.py`)**:
   - Removes duplicates, missing values, and physically invalid entries (e.g., humidity outside `0–100%`, wind outside `0–150 km/h`, solar outside `0–1400 W/m²`).
   - Computes deterministic per-row features: `heat_index_c` (NOAA/NWS Steadman/Rothfusz equation), `temp_humidity_interaction`, `estimated_metabolic_w`, and `clothing_caf_c`.
2. **Leakage-Free Training (`ml/train_model.py`)**:
   - Uses a stratified **80/20 train-test split** (`960` train rows / `240` test rows, `random_state=42`).
   - Fits `StandardScaler` (numeric features) and `OneHotEncoder(handle_unknown="ignore")` (categorical features) **inside** the Scikit-learn `Pipeline` on `x_train` only.
   - Addresses class imbalance (`Low` = 9.25%, `Moderate` = 25.50%, `High` = 31.67%, `Extreme` = 33.58%) using `class_weight="balanced"`.
3. **Model Comparison & Evaluation (`models/model_metrics.json`)**:
   - **LogisticRegression** *(selected by Macro F1)*: Test Accuracy = **94.58%**, Macro Precision = **0.9378**, Macro Recall = **0.9393**, Macro F1 = **0.9385**, Weighted F1 = **0.9459**.
   - **RandomForest**: Test Accuracy = **91.67%**, Macro Precision = **0.9020**, Macro Recall = **0.9203**, Macro F1 = **0.9101**.

---

## 7. Dataset Information and Limitations

- **Dataset**: `data/raw/worker_heat_raw.csv` contains **1,200 rows** across 3 synthetic climate profiles (`Arid_Desert`, `Humid_Subtropical`, `Temperate_Summer`) with 13 model input features and 4 target classes (`Low`, `Moderate`, `High`, `Extreme`).
- **Important Limitations**:
  - **Synthetic Development Data Only (`SYNTHETIC_DEV_ONLY`)**: Labels are operational proxies inspired by NOAA/NWS Heat Index and NIOSH concepts, **not** medically validated clinical thresholds.
  - **No Persistent Database**: Site workers and tasks are stored in memory (`services/sample_data.py`) and reset when the server restarts.
  - **Work Duration Scope**: The ML classifier predicts per-hour heat risk; multi-hour `workDuration` is handled by the scheduling engine rather than as an ML input column.

---

## 8. Explainable AI Implementation

Implemented in `services/explain_service.py`:
- **Global Feature Importance**: Computed directly from the trained `LogisticRegression` pipeline (`np.mean(np.abs(clf.coef_), axis=0)`), grouped back to the original human-readable input concepts and normalized to `100%`. (Also supports `RandomForestClassifier.feature_importances_` if a tree model is selected.)
- **Individual Prediction Explanation**: For each prediction, computes exact linear log-odds contributions (`clf.coef_[class_idx] * x_scaled`) and directional heat-risk severity push, translating the top drivers into plain-English explanations (e.g., *▲ Raises Risk* vs. *▼ Lowers Risk*) alongside predicted class probabilities.

---

## 9. Installation Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/ShiftShield-AI.git
   cd ShiftShield-AI
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables (optional)**
   ```bash
   cp .env.example .env
   ```

5. **(Optional) Retrain the ML model and inspect evaluation metrics**
   ```bash
   python -m ml.train_model
   ```

---

## 10. How to Run the Flask Application

```bash
python app.py
```

Then open your browser at `http://127.0.0.1:5000`.

To run the full automated test suite (29 tests):
```bash
python -m unittest discover -s tests -v
```

---

## 11. API Functionality

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend health check and ML model load status |
| `GET` | `/api/model-info` | Trained model metadata, global feature importance, test metrics, and confusion matrix |
| `GET` | `/api/dashboard?site=phoenix` | Combined weather, crew, tasks, schedule, and scheduler status |
| `GET` | `/api/weather?city=Phoenix` | Live Open-Meteo weather + ML hourly risk (or `?site=phoenix` sample fallback) |
| `POST` | `/api/risk-prediction` | Predict heat risk, class probabilities, and individual XAI drivers |
| `GET` | `/api/workers` / `POST` / `PATCH` | List, add, and toggle worker field/shade status |
| `GET` | `/api/tasks` / `POST` / `DELETE` | List, add, and remove outdoor tasks |
| `GET` | `/api/schedule?site=phoenix&mode=ai` | Generate AI-optimized or baseline schedule with rationale and conflicts |
| `POST` | `/api/scheduler/run` | Queue non-blocking background schedule recalculation (`202 Accepted`) |
| `GET` | `/api/scheduler/status` | Poll background runner state, latest job status, and scheduled alerts |

---

## 12. Screenshots

> Add screenshots of your running local dashboard to a `docs/screenshots/` folder and link them here:

| View | Preview |
|---|---|
| **Main Dashboard & Live Weather** | `docs/screenshots/dashboard.png` *(add screenshot)* |
| **Heat Risk Monitoring & Simulator** | `docs/screenshots/monitoring.png` *(add screenshot)* |
| **Smart Work Scheduler Timeline** | `docs/screenshots/scheduler.png` *(add screenshot)* |
| **Explainable AI & Confusion Matrix** | `docs/screenshots/explainable-ai.png` *(add screenshot)* |

---

## 13. Future Improvements

- Persist workers, tasks, and historical weather logs in **SQLite** or **PostgreSQL**.
- Retrain the classifier on **real field sensor and occupational heat-illness datasets** instead of synthetic proxy data.
- Add **user authentication, role-based access control, and per-IP rate limiting** for multi-site production deployments.
- Support custom supervisor policy editing directly from the UI.
