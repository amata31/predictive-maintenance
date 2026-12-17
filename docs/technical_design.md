# Technical Design Document

## 1. System Overview

The system predicts machine failures within a configurable
24-hour horizon using telemetry and operational error logs.

The architecture prioritizes reproducibility, modularity,
maintainability, and on demand inference.

## 2. System Architecture

```mermaid
flowchart TD
    A[Historical Data] --> B[Data Preprocessing]
    B --> C[Target Construction]
    B --> D[Feature Engineering]
    C --> E[Temporal Data Splitting]
    D --> E
    E --> F[Random Forest Training]
    F --> G[Model Evaluation]
    G --> H[Serialized Model]

    I[New Machine Data] --> J[FastAPI]
    J --> K[Input Validation]
    K --> L[Shared Feature Engineering]
    L --> M[Model Inference]
    H --> M
    M --> N[Prediction Response]
    J --> O[Operational Monitoring]

classDef training fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
classDef artifact fill:#F3E8FF,stroke:#9333EA,color:#581C87
classDef inference fill:#DCFCE7,stroke:#16A34A,color:#14532D
classDef monitoring fill:#FEF3C7,stroke:#D97706,color:#78350F

class A,B,C,D,E,F,G training
class H artifact
class I,J,K,L,M,N inference
class O monitoring

```

## 3. System Components

| Component | Responsibility |
|---|---|
| data.py | Data acquisition, preprocessing and target construction |
| features.py | Reusable feature engineering |
| train.py | End-to-end training and evaluation |
| inference.py | Input validation and model inference |
| api/main.py | REST API and operational monitoring |
| Dockerfile | Reproducible deployment environment |
| demo.py | HTTP inference demonstration |
| tests/ | Automated inference tests |

## 4. Feature Engineering

The model uses 17 predictive features:

- Four current sensor measurements.
- Four rolling means.
- Four rolling standard deviations.
- Five rolling error counts.

Features are computed over a configurable observation
window of 24 consecutive hourly measurements.

Training and inference share the same feature engineering
function to reduce training-serving skew.

Maintenance history and machine characteristics were
excluded to reduce system complexity and data dependencies.

## 5. Model Training

A Random Forest classifier with balanced class weights
was selected to address class imbalance and capture
nonlinear relationships.

Data are split chronologically into training, validation,
and test sets. Temporal gaps are introduced to prevent
target labels from overlapping subsequent evaluation periods.

The trained model and its metadata are serialized using
Joblib.

## 6. Deployment Architecture

The inference service is deployed using FastAPI and Docker.

```mermaid
flowchart TD
    A[External Client] -->|HTTP Request| B

    subgraph Docker Container
        B[FastAPI]
        B --> C[Input Validation]
        C --> D[Feature Engineering]
        D --> E[Random Forest Model]
        B --> F[Monitoring and Logging]
    end

    E -->|JSON Response| G[Failure Risk Prediction]


 classDef client fill:#F1F5F9,stroke:#64748B,color:#334155
    classDef inference fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef model fill:#F3E8FF,stroke:#9333EA,color:#581C87
    classDef monitoring fill:#FEF3C7,stroke:#D97706,color:#78350F

    class A,G client
    class B,C,D inference
    class E model
    class F monitoring
```

The model is loaded once at application startup.
Each prediction request contains recent telemetry and
the corresponding operational error records.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service health and model version |
| POST | /predict | Real-time failure prediction |
| GET | /metrics | Operational monitoring metrics |
| GET | /docs | Automatically generated interactive API documentation |

## 7. Monitoring

The monitoring system tracks:

- Total, successful, and failed prediction requests.
- Average response latency.

HTTP status codes are recorded in the server logs, and the
deployed model version is retrieved from the model metadata.

Request counters and accumulated latency are stored in memory
and reset when the service restarts.

## 8. Maintainability and Reproducibility

The training pipeline can be executed independently
of the exploratory notebook.

Model metadata preserve the feature schema, observation
window, prediction horizon, and model version.

Python dependencies are version-pinned, and Docker provides
an isolated execution environment.

## 9. Limitations and Future Improvements

The current implementation is a functional deployment
prototype rather than a complete production system.

Future improvements include:

- Persistent monitoring and alerting.
- Data drift and model performance monitoring.
- Automated model retraining and version management.
- CI/CD integration.
- Persistent storage of incoming telemetry.
- Authentication and access control.
- Load and scalability testing.
- Validation using real industrial data.


