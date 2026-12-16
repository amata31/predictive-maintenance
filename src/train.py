from pathlib import Path

import pandas as pd
import joblib
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.data import load_data, build_target
from src.features import (
    build_features,
    SENSOR_COLUMNS,
    ERROR_COLUMNS,
    KEY_COLUMNS
)


# Configuration
OBSERVATION_WINDOW_HOURS = 24
PREDICTION_HORIZON_HOURS = 24

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"



def prepare_dataset(telemetry, errors, failures):
    """Integrate predictive features and target labels."""

    labeled_data = build_target(
        telemetry,
        failures,
        PREDICTION_HORIZON_HOURS
    )

    features = build_features(
        telemetry,
        errors,
        OBSERVATION_WINDOW_HOURS
    )

    feature_columns = [
        col for col in features.columns
        if col not in KEY_COLUMNS
    ]

    model_data = labeled_data[KEY_COLUMNS + ["target"]].merge(
        features,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one"
    )

    model_data = model_data.dropna(
        subset=feature_columns
    ).reset_index(drop=True)

    return model_data, feature_columns


def temporal_split(model_data):
    """Split data chronologically with temporal gaps."""

    horizon = pd.Timedelta(
        hours=PREDICTION_HORIZON_HOURS
    )

    timestamps = model_data["datetime"].sort_values().unique()

    train_end = pd.Timestamp(
        timestamps[int(len(timestamps) * TRAIN_RATIO)]
    )

    validation_end = pd.Timestamp(
        timestamps[
            int(len(timestamps) * (TRAIN_RATIO + VALIDATION_RATIO))
        ]
    )

    train_data = model_data[
        model_data["datetime"] < train_end - horizon
    ].copy()

    validation_data = model_data[
        (model_data["datetime"] >= train_end) &
        (model_data["datetime"] < validation_end - horizon)
    ].copy()

    test_data = model_data[
        model_data["datetime"] >= validation_end
    ].copy()

    return train_data, validation_data, test_data


def train_model(X_train, y_train):
    """Train a Random Forest classifier."""

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model






def evaluate_model(model, X, y):
    """Evaluate model performance on a given dataset."""

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions),
        "Recall": recall_score(y, predictions),
        "F1-score": f1_score(y, predictions),
        "ROC-AUC": roc_auc_score(y, probabilities),
        "Average Precision": average_precision_score(y, probabilities)
    }


def save_model(model, feature_columns, test_metrics):
    """Save the trained model and inference metadata."""

    model_dir = Path(__file__).resolve().parents[1] / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "model_version": MODEL_VERSION,
        "feature_columns": feature_columns,
        "sensor_columns": SENSOR_COLUMNS,
        "error_columns": ERROR_COLUMNS,
        "observation_window_hours": OBSERVATION_WINDOW_HOURS,
        "prediction_horizon_hours": PREDICTION_HORIZON_HOURS,
        "classification_threshold": 0.5,
        "sklearn_version": sklearn.__version__,
        "test_metrics": test_metrics
    }

    model_path = model_dir / "predictive_maintenance.joblib"

    joblib.dump(artifact, model_path)

    print("Model saved to:", model_path)


def main():
    """Execute the end-to-end training pipeline."""

    print("Loading data...")
    telemetry, errors, failures = load_data()

    print("Preparing dataset...")
    model_data, feature_columns = prepare_dataset(
        telemetry, errors, failures
    )

    print("Splitting data...")
    train_data, validation_data, test_data = temporal_split(
        model_data
    )

    print("Training model...")
    model = train_model(
        train_data[feature_columns],
        train_data["target"]
    )

    print("Evaluating model...")

    validation_metrics = evaluate_model(
        model,
        validation_data[feature_columns],
        validation_data["target"]
    )

    test_metrics = evaluate_model(
        model,
        test_data[feature_columns],
        test_data["target"]
    )

    results = pd.DataFrame({
        "Validation": validation_metrics,
        "Test": test_metrics
    })

    print(results.round(4))

    save_model(model, feature_columns, test_metrics)

    print("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()















