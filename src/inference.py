from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "predictive_maintenance.joblib"
)


def load_model():
    """Load the trained model and its metadata."""

    return joblib.load(MODEL_PATH)


def predict_failure(telemetry, errors, artifact):
    """Predict failure risk from recent machine observations."""

    telemetry = telemetry.copy()
    errors = errors.copy()

    window = artifact["observation_window_hours"]

    # Preprocess timestamps
    telemetry["datetime"] = pd.to_datetime(telemetry["datetime"])
    errors["datetime"] = pd.to_datetime(errors["datetime"])

    telemetry = telemetry.sort_values(
        "datetime"
    ).reset_index(drop=True)

    # Validate machine and observation window
    if telemetry["machineID"].nunique() != 1:
        raise ValueError("Provide data for one machine only.")

    if len(telemetry) != window:
        raise ValueError(f"Exactly {window} observations are required.")

    if not telemetry["datetime"].diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError("Observations must be consecutive and hourly.")

    # Validate error records
    machine_id = telemetry["machineID"].iloc[-1]

    if not errors["machineID"].eq(machine_id).all():
        raise ValueError("Error records must belong to the same machine.")

    if not errors["errorID"].isin(artifact["error_columns"]).all():
        raise ValueError("Unknown error type.")

    if not errors["datetime"].isin(telemetry["datetime"]).all():
        raise ValueError("Errors must match observation timestamps.")

    # Generate features using the training transformation
    features = build_features(telemetry, errors, window)

    X = features[artifact["feature_columns"]].tail(1)

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Invalid feature values.")

    # Generate prediction
    model = artifact["model"]

    probability = float(model.predict_proba(X)[0, 1])
    prediction = int(model.predict(X)[0])

    return {
        "machine_id": int(machine_id),
        "failure_probability": probability,
        "failure_prediction": prediction,
        "prediction_horizon_hours": artifact["prediction_horizon_hours"],
        "model_version": artifact["model_version"]
    }
