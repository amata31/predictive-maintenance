import pandas as pd


SENSOR_COLUMNS = ["volt", "rotate", "pressure", "vibration"]

ERROR_COLUMNS = ["error1", "error2", "error3", "error4", "error5"]

KEY_COLUMNS = ["machineID", "datetime"]


def build_features(telemetry, errors, observation_window_hours=24):
    """Construct telemetry and error-based rolling features."""

    features = telemetry.copy().reset_index(drop=True)

    # Telemetry features
    for sensor in SENSOR_COLUMNS:

        grouped = features.groupby("machineID")[sensor]

        features[f"{sensor}_mean"] = grouped.transform(
            lambda x: x.rolling(
                window=observation_window_hours,
                min_periods=observation_window_hours
            ).mean()
        )

        features[f"{sensor}_std"] = grouped.transform(
            lambda x: x.rolling(
                window=observation_window_hours,
                min_periods=observation_window_hours
            ).std()
        )

    # Count error occurrences
    error_counts = (
        errors.groupby(["machineID", "datetime", "errorID"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ERROR_COLUMNS, fill_value=0)
    )

    # Align errors with telemetry timestamps
    telemetry_index = pd.MultiIndex.from_frame(
        features[KEY_COLUMNS]
    )

    error_features = error_counts.reindex(
        telemetry_index,
        fill_value=0
    ).reset_index()

    # Rolling error counts
    for error in ERROR_COLUMNS:

        features[f"{error}_count"] = (
            error_features.groupby("machineID")[error]
            .transform(
                lambda x: x.rolling(
                    window=observation_window_hours,
                    min_periods=observation_window_hours
                ).sum()
            )
        )

    return features
