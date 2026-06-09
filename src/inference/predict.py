from pathlib import Path

import mlflow
import pandas as pd

from src.config import load_config


def load_model():
    config = load_config()
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    model_name = config["model"]["name"]
    model_uri = f"models:/{model_name}/latest"

    return mlflow.pyfunc.load_model(model_uri)


def predict_property(input_data: dict) -> dict:
    model = load_model()

    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]

    return {
        "estimated_price": round(float(prediction), 2),
        "model": "property_valuation_model",
    }


if __name__ == "__main__":
    sample_property = {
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
        "MoSold": 2,
    }

    result = predict_property(sample_property)
    print(result)