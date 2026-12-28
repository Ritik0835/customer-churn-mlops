import hashlib
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from io import BytesIO
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field, model_validator

from app.security import check_rate_limit, verify_api_key


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.joblib"
LOG_DIR = ROOT_DIR / "logs"
PREDICTION_LOG_PATH = LOG_DIR / "predictions.jsonl"


class PredictionLogHandler(RotatingFileHandler):
    def handleError(self, record):
        # Avoid writing the entire customer record to stderr on disk errors.
        logging.getLogger(__name__).error("Prediction log write failed", exc_info=True)


# Delay file creation until the first prediction so a read-only log
# directory cannot prevent startup.
prediction_writer = PredictionLogHandler(
    PREDICTION_LOG_PATH, maxBytes=10 * 1024 * 1024, backupCount=3,
    encoding="utf-8", delay=True,
)
prediction_logger = logging.getLogger("churn.predictions")
prediction_logger.setLevel(logging.INFO)
prediction_logger.propagate = False
prediction_logger.addHandler(prediction_writer)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Load model
# --------------------------------------------------

def load_model(path: Path):
    payload = path.read_bytes()
    return joblib.load(BytesIO(payload)), hashlib.sha256(payload).hexdigest()


model, MODEL_VERSION = load_model(MODEL_PATH)


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0",
)


# --------------------------------------------------
# Request ID middleware
# --------------------------------------------------

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id

    response = await call_next(request)

    response.headers["X-Request-ID"] = request_id
    return response


# --------------------------------------------------
# Input schema
# --------------------------------------------------

class CustomerData(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    # Months with the company. Bounds reject impossible values.
    tenure: int = Field(ge=0, le=72)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service",
    ]
    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No",
    ]
    OnlineSecurity: Literal[
        "Yes",
        "No",
        "No internet service",
    ]
    OnlineBackup: Literal[
        "Yes",
        "No",
        "No internet service",
    ]
    DeviceProtection: Literal[
        "Yes",
        "No",
        "No internet service",
    ]
    TechSupport: Literal[
        "Yes",
        "No",
        "No internet service",
    ]
    StreamingTV: Literal[
        "Yes",
        "No",
        "No internet service",
    ]
    StreamingMovies: Literal[
        "Yes",
        "No",
        "No internet service",
    ]
    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year",
    ]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=10_000, allow_inf_nan=False)
    # New customers (tenure 0) have no total charges yet; the model imputes it.
    TotalCharges: float | None = Field(
        default=None, ge=0, le=1_000_000, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def check_services(self):
        if self.tenure and self.TotalCharges is None:
            raise ValueError("TotalCharges is required when tenure is positive")
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("Inconsistent phone service")
        for service in (self.OnlineSecurity, self.OnlineBackup, self.DeviceProtection,
                        self.TechSupport, self.StreamingTV, self.StreamingMovies):
            if (self.InternetService == "No") != (service == "No internet service"):
                raise ValueError("Inconsistent internet service")
        return self


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "revision": os.getenv("RELEASE_SHA", "local"),
        "model_version": MODEL_VERSION,
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------


@app.post(
    "/predict",
    dependencies=[Depends(check_rate_limit)],
    responses={
        401: {
            "description": "Missing or invalid API key.",
        },
        429: {
            "description": "Rate limit exceeded.",
            "headers": {
                "Retry-After": {
                    "description": "Number of seconds to wait before retrying.",
                    "schema": {"type": "integer"},
                }
            },
        },
    },
)

def predict(
    customer: CustomerData,
    request: Request,
    _: str = Depends(verify_api_key),
):
    data = pd.DataFrame([customer.model_dump()])
    # None becomes NaN so the pipeline's imputer can handle it.
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    request_id = request.state.request_id

    result = {
        "prediction_id": str(uuid.uuid4()),
        "prediction": int(prediction),
        "churn_probability": round(float(probability), 4),
        "model_version": MODEL_VERSION,
        "request_id": request_id,
    }

    log_entry = {
        "prediction_id": result["prediction_id"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "prediction": result["prediction"],
        "churn_probability": result["churn_probability"],
        "tenure": customer.tenure,
        "MonthlyCharges": customer.MonthlyCharges,
        "TotalCharges": customer.TotalCharges,
        "Contract": customer.Contract,
        "InternetService": customer.InternetService,
        "PaymentMethod": customer.PaymentMethod,
    }

    try:
        LOG_DIR.mkdir(exist_ok=True)
        prediction_logger.info(json.dumps(log_entry))
    except OSError:
        logger.exception("Prediction logging failed for %s", result["prediction_id"])

    logger.info(
        "Prediction completed request_id=%s model_version=%s prediction=%s",
        request_id,
        MODEL_VERSION,
        result["prediction"],
    )

    return result
