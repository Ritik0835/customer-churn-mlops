# Customer Churn MLOps

[![CI/CD](https://github.com/Ritik0835/customer-churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Ritik0835/customer-churn-mlops/actions/workflows/ci.yml)

An end-to-end **Machine Learning Engineering and MLOps project** for predicting telecom customer churn and taking the model from data validation and training to a tested, containerized, authenticated, monitored, and publicly deployed REST API.

The project focuses on practical **ML Engineering / MLOps**, rather than only model experimentation.

---

## 🚀 Live Resources

| Resource | Link |
|---|---|
| 🌐 Production API | https://customer-churn-api-latest.onrender.com/docs |
| 📚 Swagger UI | https://customer-churn-api-latest.onrender.com/docs |
| ❤️ Health Check | https://customer-churn-api-latest.onrender.com/health |
| 🐳 Docker Hub | https://hub.docker.com/r/captainlevi441/customer-churn-api |
| 💻 GitHub | https://github.com/Ritik0835/customer-churn-mlops |

> [Local load test and performance targets](docs/load-testing.md) · [Automated deployment setup](#render-setup)

---

## 📌 Project Overview

Customer churn prediction is a binary classification problem: given a customer's service and account information, predict whether the customer is likely to leave the telecom provider.

This project implements the complete lifecycle:

```text
Dataset
   ↓
Data Validation
   ↓
EDA + Feature Preparation
   ↓
Model Comparison
   ↓
Hyperparameter Tuning
   ↓
Threshold Tuning
   ↓
Model Evaluation
   ↓
MLflow experiment tracking
   ↓
Quality Gate
   ↓
FastAPI
   ↓
Authentication + Rate Limiting
   ↓
Request IDs + Prediction Logging
   ↓
Monitoring / Drift Detection
   ↓
Docker
   ↓
GitHub Actions CI/CD
   ↓
Docker Hub
   ↓
Render Production API
```

The project deliberately keeps the commonly used Telco Customer Churn dataset and adds engineering depth around it rather than relying on dataset novelty.

---

## 🏗️ Architecture

```text
┌─────────────────────────┐
│   Telco Churn Dataset   │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Data Validation       │
│   src/validate_data.py  │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Training Pipeline     │
│   preprocessing         │
│   model comparison      │
│   GridSearchCV          │
│   threshold tuning      │
└────────────┬────────────┘
             │
       ┌─────┴─────┐
       ▼           ▼
   MLflow       Quality Gate
       │           │
       └─────┬─────┘
             ▼
┌─────────────────────────┐
│       FastAPI           │
│  /health   /predict     │
│  API key + rate limit   │
│  request IDs + logging  │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│         Docker          │
│       non-root user     │
│       healthcheck       │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│     GitHub Actions      │
│ tests → validation      │
│ → training → gate       │
│ → Docker/API tests      │
│ → image push on main    │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│       Docker Hub        │
│ customer-churn-api      │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│        Render           │
│    Production API       │
└─────────────────────────┘
```

---

## 📊 Dataset

**Dataset:** Telco Customer Churn

- **Rows:** 7,043
- **Columns:** 21
- **Target:** `Churn`
- `No`: approximately 73.46%
- `Yes`: approximately 26.54%

### Data quality findings

- `TotalCharges` is initially stored as a string/object column.
- 11 invalid/missing values appear after numeric conversion.
- No other missing values were identified.
- Duplicate rows: 0.

The training pipeline converts `TotalCharges` to numeric and uses preprocessing pipelines for missing-value handling and feature transformation.

---

## 🤖 Machine Learning Pipeline

The training code is implemented in `src/train.py`.

### Models compared

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

### Preprocessing

- Numeric features → median imputation → standard scaling
- Categorical features → most-frequent imputation → one-hot encoding
- Unknown categorical values are ignored during inference

### Model selection

- Train/test split: **80/20**
- Stratified split on the churn target
- Cross-validation: **5-fold**
- Hyperparameter tuning: **GridSearchCV**
- Model-selection metric: **ROC-AUC**
- Random state: **42**

### Class imbalance

The project accounts for the imbalanced churn target. Logistic Regression and Random Forest use class weighting, while the final decision threshold is tuned specifically for F1.

### Threshold tuning

The selected model uses `TunedThresholdClassifierCV` with:

- 5-fold cross-validation
- Optimization metric: **F1**
- Final tuned threshold: **0.3096**

This allows the classification decision to prioritize the business-relevant trade-off between precision and recall instead of blindly using the default 0.5 threshold.

---

## 🏆 Final Model Performance

The selected model is **Gradient Boosting**.

| Metric | Test Score |
|---|---:|
| Accuracy | 0.7615 |
| Precision | 0.5360 |
| Recall | 0.7567 |
| F1 | **0.6275** |
| ROC-AUC | **0.8457** |

The model is evaluated on an untouched test set after training and threshold tuning.

---

## 🛡️ Data Validation & Model Quality Gate

The project does not allow model quality to be judged only by whether training completes successfully.

### Data validation

`src/validate_data.py` validates the expected dataset structure and data quality before training.

### Quality gate

`src/quality_gate.py` enforces minimum production-oriented model thresholds:

```text
Minimum F1      = 0.60
Minimum ROC-AUC = 0.80
```

Current model:

```text
F1      = 0.6275  → PASS
ROC-AUC = 0.8457  → PASS
```

A failing quality gate causes the CI pipeline to fail rather than allowing the model workflow to continue as if the model were acceptable.

---

## 🧪 Testing

The project includes automated tests for the main engineering components.

Run `python -m pytest -q` after training. CI runs the model-independent tests first and the API tests against the newly trained pipeline.

Coverage includes:

- API behavior
- Pydantic request validation (including numeric range checks)
- API-key authentication
- Rate limiting (including forged `X-Forwarded-For` and wrong-key guessing)
- Data validation
- Model quality gate
- Data drift monitoring (including values outside the reference range)
- Performance monitoring

The test suite is executed in GitHub Actions as part of every push and pull request targeting `main`.

---

## 🧪 MLflow Experiment Tracking

MLflow is used to track the model-development lifecycle.

The training pipeline records:

- Model names
- Hyperparameters
- Cross-validation ROC-AUC
- Test metrics
- Decision threshold
- Final trained model artifacts

Training writes `models/metadata.json` with the model and dataset SHA-256 digests, Git revision when available, UTC training time, MLflow run ID, metrics and threshold. The API reports the digest of the loaded joblib file as `model_version`. Existing model files work without a metadata file.

Model Registry registration and champion alias changes are optional manual steps. CI packages the trained joblib file directly. It does not promote a registry version or fetch a champion alias.

Local MLflow tracking uses SQLite and local artifact storage during development.

---

## 🌐 FastAPI

The model is served through FastAPI.

### Endpoints

| Method | Endpoint | Authentication | Purpose |
|---|---|---|---|
| `GET` | `/health` | Public | Health/model-version check |
| `POST` | `/predict` | API key required | Churn prediction |
| `GET` | `/docs` | Public | Swagger/OpenAPI documentation |

### Example prediction request

```bash
curl -X POST "https://customer-churn-api-latest.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.5,
    "TotalCharges": 846.0
  }'
```

Example response shape:

```json
{
  "prediction": 1,
  "churn_probability": 0.7008,
  "model_version": "<64-character model SHA-256>",
  "prediction_id": "<server-generated UUID>",
  "request_id": "..."
}
```

Both training and the API accept 0–72 months of tenure. Only customers with zero tenure can omit TotalCharges. Phone and internet add-ons must match the corresponding service. Each training customer ID must be unique, with a known churn label.

The API writes best-effort JSONL logs to `logs/predictions.jsonl` and rotates at 10 MiB with three backups for a single worker. Write failures are reported separately. Export records before rotation or redeployment if you need long-term monitoring.

---

## 🔐 API Security

The prediction endpoint is protected using an API key supplied through the `X-API-Key` header.

Behavior:

```text
/health without key          → 200
/predict without key         → 401
/predict with invalid key    → 401
/predict with valid key      → 200
```

Additional controls include:

- Constant-time API-key comparison
- Request IDs through `X-Request-ID`
- Model version included in prediction responses
- Controlled prediction logging
- Pydantic input validation
- Explicit OpenAPI documentation for `401` and `429` responses

**Secrets are never stored in this README.** Configure `API_KEY` through environment variables or the deployment platform's secret configuration.

---

## 🚦 Rate Limiting

The API includes in-memory rate limiting.

The limit is applied per client IP **before** API-key verification, so wrong-key guessing is limited too. The `X-Forwarded-For` header can be forged by any client, so it is ignored unless `TRUSTED_PROXY_COUNT` is set to the number of reverse proxies in front of the app (for example `1`); the address added by the last trusted proxy is then used as the client IP. Check your hosting platform's documentation for the correct number of hops. Without this setting, clients behind one proxy share a single bucket.

Default configuration:

```text
10 requests / 60 seconds
```

When the limit is exceeded, the API returns:

```text
HTTP 429 Too Many Requests
```

and includes a `Retry-After` header indicating when the client can retry.

The production deployment has been verified with requests 1–10 succeeding and request 11 returning `429` under the configured limit.

> This limiter is intentionally simple and in-memory. It is suitable for this portfolio deployment but is not a distributed rate-limiting solution for horizontally scaled production systems.

---

## 📈 Monitoring & Drift Detection

### Data / prediction monitoring

`src/monitoring.py` provides monitoring for:

- Numeric feature drift using Population Stability Index (PSI)
- Categorical feature drift using a PSI-style calculation
- Prediction rate
- Mean churn probability

Monitored numeric features:

```text
tenure
MonthlyCharges
TotalCharges
```

Monitored categorical features:

```text
Contract
InternetService
PaymentMethod
```

Monitoring configuration:

```text
Minimum monitoring rows = 50
PSI warning threshold  = 0.10
PSI alert threshold    = 0.20
```

If fewer than 50 predictions are available, monitoring reports `insufficient_data` instead of producing an unreliable drift result.

Each monitored feature needs at least 50 valid current values. Missing columns, any invalid numeric values, missing rates of at least 10% and unusable numeric reference distributions produce a feature-level `data_quality_alert` with null PSI. Constant current features are flagged separately. Review per-feature statuses even when the job completes.

### Ground-truth performance monitoring

Save the returned `prediction_id` with each customer outcome. The caller can reuse `request_id` for tracing. For evaluation, provide one JSONL prediction per label in the same observation window and a CSV with the following columns.

```csv
prediction_id,churn
a101,Yes
a102,No
```

Use real prediction IDs in place of the examples. Row order is irrelevant. IDs must be unique, nonblank and match exactly across both inputs. Include both classes for ROC-AUC. Older logs without prediction IDs require a verified mapping before use. Never infer identity from row position. The evaluator rejects mixed model versions and a baseline from another model.

```python
from pathlib import Path
from src.performance_monitoring import run_performance_monitoring

run_performance_monitoring(
    Path("logs/predictions.jsonl"),
    Path("labels.csv"),
    Path("logs/training_metrics.json"),
    Path("logs/performance_report.json"),
)
```

`src/performance_monitoring.py` evaluates production predictions against actual churn labels and calculates:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC

The current production metrics can be compared with the training baseline. A metric drop of **0.10 or more** is classified as degraded for:

```text
Precision
Recall
F1
ROC-AUC
```

This separates **input/prediction drift** from **actual model performance degradation** once ground-truth labels become available.

---

## 🐳 Docker

The FastAPI application is containerized with Docker.

The Docker image includes production-oriented hardening:

- Non-root `appuser`
- Healthcheck
- Minimal application files copied into the image
- `.dockerignore` for development-only files
- Runtime port support through the `PORT` environment variable

### Build locally

```bash
docker build -t customer-churn-api .
```

### Run locally

```bash
docker run -d \
  --name customer-churn-api \
  -p 8000:8000 \
  -e API_KEY=test-api-key \
  customer-churn-api
```

Then check:

```bash
curl http://localhost:8000/health
```

The production image is published as:

```text
captainlevi441/customer-churn-api:latest
```

---

## ⚙️ CI/CD with GitHub Actions

Workflow file:

```text
.github/workflows/ci.yml
```

The pipeline runs on:

- Pushes to `main`
- Pull requests targeting `main`

### Pipeline

```text
Checkout
   ↓
Python 3.13
   ↓
Install hash-locked dependencies
   ↓
Run model-independent tests
   ↓
Validate data
   ↓
Train model
   ↓
Run quality gate and test the fresh model
   ↓
Build Docker image
   ↓
Run Docker container
   ↓
Test /health
   ↓
Test unauthenticated /predict → 401
   ↓
Test authenticated /predict
   ↓
Docker Hub login (main only)
   ↓
Tag and push the tested Docker image (main only)
   ↓
Deploy by digest when configured and verify revision + model hash
```

The Docker Hub credentials are supplied through GitHub Actions configuration rather than being stored in source code.

The workflow badge links to the latest CI results.

---

## ☁️ Production Deployment

The production API is deployed on Render using the Docker image published to Docker Hub.

### Render setup

1. Use the image-backed Render service configured for `docker.io/captainlevi441/customer-churn-api:latest`. Check that the health URL in `scripts/deploy.py` matches the service.
2. In Render settings copy the Deploy Hook into a GitHub Actions repository secret named `RENDER_DEPLOY_HOOK_URL`. Never put the URL in a commit or log.
3. Merge a tested pull request. Pushes to main publish the tested image and use the hook to request that exact image digest. Pull requests never deploy. If the secret is absent, the workflow warns and skips deployment.
4. The job polls `/health` until both `revision` and `model_version` match the build. A timeout fails the workflow. Inspect Render events before retrying. To roll back, redeploy a known working digest in Render and verify both fields.

Production configuration includes:

```text
API_KEY
RATE_LIMIT_REQUESTS=10
RATE_LIMIT_WINDOW_SECONDS=60
```

Production verification performed:

- `/health` → `200`
- `/docs` → working
- `/predict` without API key → `401`
- `/predict` with valid API key → `200`
- Rate-limit overflow → `429`

### Production considerations

Render's filesystem is ephemeral. Local JSONL prediction logs should therefore be treated as application-local logs rather than durable production storage.

For a larger production system, logs and monitoring data should be moved to persistent storage or a managed observability system.

---

## 📁 Project Structure

```text
customer-churn-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   ├── config.py
│   ├── main.py
│   └── security.py
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_pipeline.joblib
│   └── metadata.json (generated)
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── monitoring.py
│   ├── performance_monitoring.py
│   ├── quality_gate.py
│   ├── train.py
│   └── validate_data.py
│
├── tests/
│   ├── test_api.py
│   ├── test_data_validation.py
│   ├── test_monitoring.py
│   ├── test_performance_monitoring.py
│   └── test_quality_gate.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── requirements-notebook.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| Data / ML | Pandas, scikit-learn |
| Experiment Tracking | MLflow |
| API | FastAPI, Pydantic |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Container Registry | Docker Hub |
| Deployment | Render |
| Version Control | Git / GitHub |

---

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Ritik0835/customer-churn-mlops.git
cd customer-churn-mlops
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --require-hashes -r requirements-dev.lock
python -m pip check
```

Use a fresh Linux x86-64 Python 3.13 environment. The Dockerfile uses `requirements.lock` and pins the base image by digest. Development includes training and tests. Locust has a separate lockfile.

To update dependencies, edit the input requirements, then use uv 0.13.15 with Python 3.13 installed. Run `sh scripts/lock.sh` to refresh or `sh scripts/lock.sh --upgrade` to resolve newer versions within the constraints. Review all three lockfiles, retrain and rerun CI. Review base-image digest updates separately when upgrading Python or applying security patches.

Optional, to run the notebooks:

```bash
pip install -r requirements-notebook.txt
```

### 4. Validate the dataset

```bash
python src/validate_data.py
```

### 5. Train the model

```bash
python src/train.py
```

### 6. Run the quality gate

```bash
python src/quality_gate.py
```

### 7. Run tests

```bash
python -m pytest -q
```

### 8. Start the API

```bash
export API_KEY="your-local-api-key"
uvicorn app.main:app --reload
```

Swagger UI will be available at:

```text
http://127.0.0.1:8000/docs
```

### 9. Run with Docker

```bash
docker build -t customer-churn-api .

docker run -d \
  --name customer-churn-api \
  -p 8000:8000 \
  -e API_KEY=test-api-key \
  customer-churn-api
```

---

## 🔑 Environment Variables

The API reads configuration from environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `API_KEY` | None | API authentication secret |
| `RATE_LIMIT_REQUESTS` | `10` | Requests allowed per rate-limit window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window in seconds |
| `TRUSTED_PROXY_COUNT` | `0` | Reverse proxies trusted for `X-Forwarded-For` (`0` ignores the header) |
| `MAX_TRACKED_CLIENTS` | `10000` | Cap on client addresses kept by the in-memory limiter |

For production, configure secrets through Render or GitHub Actions rather than committing them to the repository.

---

## ⚠️ Limitations

This project is intentionally portfolio-scale. Important limitations include:

1. **Common dataset** — the Telco Customer Churn dataset is widely used. The project compensates through engineering and MLOps depth rather than dataset novelty.
2. **In-memory rate limiting** — limits are local to one application process and are not distributed across replicas.
3. **Ephemeral production filesystem** — local prediction JSONL logs are not durable on Render.
4. **Performance monitoring requires labels** — precision, recall, F1, and ROC-AUC monitoring requires actual production churn outcomes.
5. **Local MLflow tracking** — the current MLflow setup is suitable for development/portfolio use rather than a highly available shared tracking server.
6. **Deployment configuration** — automatic Render deployment requires the repository hook secret. Rollback is manual.

---

## 🔮 Future Improvements

Possible production extensions include:

- Persistent prediction and monitoring storage
- Managed MLflow tracking server
- Scheduled monitoring jobs
- Automated alerts for drift/performance degradation
- Automated retraining pipelines
- Model approval and rollback workflows
- Distributed rate limiting using Redis or an equivalent service
- Structured centralized logging

These are future improvements, not currently implemented features.


## 👨‍💻 Author

**Ritik**

- GitHub: https://github.com/Ritik0835
- Project: https://github.com/Ritik0835/customer-churn-mlops

---

## ⭐ Project Goal

The goal of this project is to demonstrate the engineering discipline required to move a machine learning model from **data → training → validation → testing → packaging → deployment → monitoring**, with reproducible automation and production-oriented safeguards along the way.
