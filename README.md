# Predictive Maintenance — Machine Learning Engineering

An end-to-end machine learning solution for predicting
machine failures using telemetry and operational error logs.

The project emphasizes reproducibility, modular software
design, real-time inference, containerized deployment,
and operational monitoring.


## Repository Structure

```text
predictive_maintenance/
├── api/
│   └── main.py
├── src/
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   └── inference.py
├── models/
├── notebooks/
│   └── predictive_maintenance_analysis.ipynb
├── docs/
│   ├── technical_design.md
│   └── technical_report.md
├── tests/
│   └── test_inference.py
├── demo.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Dataset

Microsoft Azure Predictive Maintenance Dataset:

https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

The dataset is automatically downloaded using KaggleHub.
Manual data acquisition is not required.

## Installation

Python 3.12 is recommended.

Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Training Pipeline

To reproduce the training and evaluation process:

```bash
python -m src.train
```

The pipeline performs data acquisition, preprocessing,
target construction, feature engineering, temporal
splitting, model training, evaluation, and serialization.

The resulting model artifact is saved in:

```text
models/predictive_maintenance.joblib
```

> **Note:** Docker deployment is recommended for reproducibility
> and environment consistency. Local API deployment is provided
> for development and debugging purposes.


## Local API Deployment

Once the model artifact is available, start the API:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## Docker Deployment

Alternatively, build the Docker image:

```bash
docker build -t predictive-maintenance:1.0.0 .
```

Run the container:

```bash
docker run --rm --name maintenance-api -p 127.0.0.1:8000:8000 predictive-maintenance:1.0.0
```

Ensure that port 8000 is available before starting the
container.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service health and model version |
| POST | /predict | Machine failure prediction |
| GET | /metrics | Operational monitoring |
| GET | /docs | Interactive API documentation |

Interactive documentation:

http://localhost:8000/docs

## Inference Demonstration

With either the local API or the Docker container running,
open a separate terminal and execute:

```bash
python demo.py
```

The demonstration sends historical observations from
the test period to simulate a real-time prediction request.

Each request requires 24 consecutive hourly telemetry
measurements and the corresponding error records for
a single machine.

To generate predictions for a different machine, modify the
`MACHINE_ID` variable in `demo.py` (1–100). No model retraining
or service restart is required.

## Monitoring

Operational metrics are available at:

http://localhost:8000/metrics

The service monitors request counts, successful and
failed requests, average latency, and model version.

Metrics are stored in memory and reset upon restart.

## Automated Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover valid inference, insufficient observation
history, and unknown error types.

## Documentation

- [Technical Design](docs/technical_design.md): System architecture, data flow, and deployment design.
- [Technical Report](docs/technical_report.md): Model performance, experimental results, limitations, and future improvements.
- [Exploratory Analysis](notebooks/predictive_maintenance_analysis.ipynb): Data exploration, feature engineering, model development, and evaluation.

## Limitations and Future Work

The current implementation provides a functional deployment prototype.

Future deployment improvements include persistent monitoring, data drift detection, automated retraining, and CI/CD integration.

Further model development includes evaluating maintenance history and machine characteristics, exploring alternative features, probability calibration, and hyperparameter optimization.

The current dataset is synthetic and retrieved through KaggleHub without a fixed dataset version. Future work should address dataset versioning and validation using real industrial data.

Automated telemetry ingestion from multiple machines is planned as a future improvement.

## Author

Aurora Mata Sánchez
