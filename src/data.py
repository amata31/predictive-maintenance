from pathlib import Path

import kagglehub
import pandas as pd


DATASET_ID = "arnabbiswas1/microsoft-azure-predictive-maintenance"


def load_data(data_dir=None):
    """Load and preprocess the datasets required for training."""

    if data_dir is None:
        data_dir = kagglehub.dataset_download(DATASET_ID)

    data_dir = Path(data_dir)

    telemetry = pd.read_csv(data_dir / "PdM_telemetry.csv")
    errors = pd.read_csv(data_dir / "PdM_errors.csv")
    failures = pd.read_csv(data_dir / "PdM_failures.csv")

    for df in [telemetry, errors, failures]:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.sort_values(["machineID", "datetime"], inplace=True)
        df.reset_index(drop=True, inplace=True)

    return telemetry, errors, failures




def build_target(telemetry, failures, prediction_horizon_hours=24):
    """Label observations based on future machine failures."""

    horizon = pd.Timedelta(hours=prediction_horizon_hours)

    # Prepare failure events
    failure_events = (
        failures[["machineID", "datetime"]]
        .drop_duplicates()
        .rename(columns={"datetime": "next_failure"})
        .sort_values("next_failure")
    )

    # Find the next failure for each observation
    labeled_data = pd.merge_asof(
        telemetry.sort_values("datetime"),
        failure_events,
        left_on="datetime",
        right_on="next_failure",
        by="machineID",
        direction="forward",
        allow_exact_matches=False
    )

    # Construct binary target
    time_to_failure = (
        labeled_data["next_failure"] - labeled_data["datetime"]
    )

    labeled_data["target"] = (
        time_to_failure <= horizon
    ).astype(int)

    # Remove incomplete future observation windows
    end_time = labeled_data.groupby("machineID")["datetime"].transform("max")

    labeled_data = labeled_data[
        labeled_data["datetime"] <= end_time - horizon
    ].copy()

    # Remove future information
    labeled_data = labeled_data.drop(columns=["next_failure"])

    return labeled_data.sort_values(
        ["machineID", "datetime"]
    ).reset_index(drop=True)
