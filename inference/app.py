
import json
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any

app = FastAPI(title="Telco Churn Prediction API")

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/ml/model")

model = None
preprocessor = None
feature_columns = None
prediction_threshold = 0.5


def load_model_artifacts():
    global model, preprocessor, feature_columns, prediction_threshold

    model_path = os.path.join(MODEL_DIR, "model.json")
    preprocessor_path = os.path.join(MODEL_DIR, "preprocessor.joblib")
    columns_path = os.path.join(MODEL_DIR, "feature_columns.json")
    metadata_path = os.path.join(MODEL_DIR, "training_metadata.json")

    required_files = [
        model_path,
        preprocessor_path,
        columns_path,
        metadata_path
    ]

    for path in required_files:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing model artifact: {path}")

    model = xgb.XGBClassifier()
    model.load_model(model_path)

    preprocessor = joblib.load(preprocessor_path)

    with open(columns_path, "r") as file:
        feature_columns = json.load(file)

    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    prediction_threshold = float(
        metadata.get("prediction_threshold", 0.5)
    )

    print("Model artifacts loaded successfully.")
    print("Expected features:", len(feature_columns))
    print("Prediction threshold:", prediction_threshold)


@app.on_event("startup")
def startup_event():
    load_model_artifacts()


class PredictionRequest(BaseModel):
    instances: list[dict[str, Any]]


@app.get("/ping")
def ping():
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {"status": "healthy"}


@app.get("/health")
def health():
    return ping()


@app.post("/invocations")
def predict(request: PredictionRequest):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not request.instances:
        raise HTTPException(status_code=400, detail="No instances provided")

    try:
        input_df = pd.DataFrame(request.instances)

        transformed = preprocessor.transform(input_df)

        transformed_df = pd.DataFrame(
            transformed,
            columns=feature_columns
        )

        probabilities = model.predict_proba(transformed_df)[:, 1]

        predictions = (
            probabilities >= prediction_threshold
        ).astype(int)

        results = [
            {
                "prediction": int(prediction),
                "churn_probability": float(probability),
                "result": (
                    "Likely to churn"
                    if prediction == 1
                    else "Not likely to churn"
                )
            }
            for prediction, probability in zip(
                predictions,
                probabilities
            )
        ]

        return {
            "predictions": results,
            "prediction_threshold": prediction_threshold
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
