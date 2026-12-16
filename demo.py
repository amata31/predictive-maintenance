import json
from urllib.request import Request, urlopen

from src.data import load_data

telemetry, errors, _ = load_data()

# Select observations from the test period
sample = telemetry[
    (telemetry["machineID"] == 1) &
    (telemetry["datetime"] >= "2015-11-07")
].head(24)

sample_errors = errors[
    (errors["machineID"] == 1) &
    (errors["datetime"].isin(sample["datetime"]))
]

# Prepare the API request
payload = {
    "machine_id": 1,
    "telemetry": json.loads(
        sample.drop(columns="machineID").to_json(
            orient="records", date_format="iso"
        )
    ),
    "errors": json.loads(
        sample_errors.drop(columns="machineID").to_json(
            orient="records", date_format="iso"
        )
    )
}

# Send HTTP request
request = Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST"
)

with urlopen(request) as response:
    print("HTTP status:", response.status)
    print(json.dumps(json.load(response), indent=4))






