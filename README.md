# Property Valuation Engine

A production-style machine learning system for estimating residential property values using property attributes, engineered features, model tracking, API serving, monitoring, and CI/CD.

## Project Objective

The goal is to predict residential property sale prices and return:

- Estimated property value
- Lower and upper confidence estimates
- Model version
- Production-ready API response

## Tech Stack

- Python
- Pandas / NumPy
- Scikit-learn
- LightGBM
- MLflow
- FastAPI
- Docker
- Evidently AI
- SHAP
- Pytest
- Black / Ruff
- GitHub Actions

## Project Architecture

```text
Raw Data
   ↓
Data Ingestion
   ↓
Data Validation
   ↓
Feature Engineering
   ↓
Model Training
   ↓
MLflow Tracking + Registry
   ↓
FastAPI Prediction Service
   ↓
Monitoring + Explainability
   ↓
CI/CD
```

## Repository Structure
```
property-valuation-engine/
├── api/
├── configs/
├── data/
├── docs/
├── monitoring/
├── notebooks/
├── src/
│   ├── ingestion/
│   ├── validation/
│   ├── features/
│   ├── training/
│   ├── evaluation/
│   └── inference/
├── tests/
├── .github/workflows/
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── README.md
└── requirements.txt
```

## Setup
- git clone https://github.com/YOUR_USERNAME/property-valuation-engine.git
- cd property-valuation-engine

- python -m venv .venv
- source .venv/bin/activate   # macOS/Linux
- .venv\Scripts\activate    # Windows

- pip install -r requirements.txt

## Run Pipeline
1. Ingest Data
   python -m src.ingestion.load_data

2. Validate Data
   python -m src.validation.validate_data

3. Build Features
   python -m src.features.build_features

4. Train Model
   python -m src.training.train_model

5. Train Quantile Model
   python -m src.training.train_quantile_model

## MLFLOW Tracking
mlflow ui --backend-store-uri 
### Open
http://127.0.0.1:5000

## API Usage
uvicorn api.main:app --reload
### Open
http://127.0.0.1:8000/docs

## Example
### Request
```
{
  "Neighborhood": "CollgCr",
  "OverallQual": 7,
  "OverallCond": 5,
  "GrLivArea": 1710,
  "LotArea": 8450,
  "PropertyAge": 5,
  "RemodAge": 5,
  "TotalBathrooms": 3.5,
  "TotalPorchSF": 61,
  "TotalSF": 2566,
  "HasGarage": 1,
  "HasBasement": 1,
  "HasFireplace": 0,
  "HasPool": 0,
  "GarageCars": 2,
  "GarageArea": 548,
  "YearBuilt": 2003,
  "YrSold": 2008,
  "MoSold": 2
}
```
### Responce
```
{
  "estimated_price": 205000.0,
  "low_estimate": 170000.0,
  "high_estimate": 245000.0,
  "model": "property_valuation_model"
}
```

## Docker
- docker compose build
- docker compose up

- FastAPI: http://127.0.0.1:8000/docs
- MLflow:  http://127.0.0.1:5000

## Monitoring
python -m monitoring/generate_drift_report.py

## Explainability
python -m src.evaluation.explain_model

## Testing and Code Quality
make all-checks

## CI/CD
### GitHub Actions runs:
- Black formatting check
- Ruff linting
- Pytest unit tests
- Current Model

### The first production model uses:
- LightGBM Regressor
- Engineered property features
- Neighborhood categorical encoding
- MLflow tracking
- Quantile regression for confidence intervals

## Future Improvements
- Add PostgreSQL + PostGIS
- Add geospatial features
- Add OpenStreetMap enrichment
- Add transaction time-based split
- Add model monitoring dashboard
- Add batch prediction pipeline
- Add model deployment stage control
- Add feature store with Feast
- Add cloud deployment
