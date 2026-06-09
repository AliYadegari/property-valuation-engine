from fastapi import FastAPI

from api.schemas import PredictionResponse, PropertyInput
from src.inference.predict import predict_property


app = FastAPI(
    title="Property Valuation Engine",
    description="Production-style ML API for property price estimation.",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "message": "Property Valuation Engine API is running."
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(input_data: PropertyInput):
    result = predict_property(input_data.model_dump())
    return result