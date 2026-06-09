import mlflow
import pandas as pd

from src.config import load_config


def load_registered_model(model_name: str):
    model_uri = f"models:/{model_name}/latest"
    return mlflow.pyfunc.load_model(model_uri)


def predict_property(input_data: dict) -> dict:
    config = load_config()
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    base_model_name = config["model"]["name"]

    p10_model = load_registered_model(f"{base_model_name}_p10")
    p50_model = load_registered_model(f"{base_model_name}_p50")
    p90_model = load_registered_model(f"{base_model_name}_p90")

    df = pd.DataFrame([input_data])

    low_estimate = float(p10_model.predict(df)[0])
    estimated_price = float(p50_model.predict(df)[0])
    high_estimate = float(p90_model.predict(df)[0])

    return {
        "estimated_price": round(estimated_price, 2),
        "low_estimate": round(low_estimate, 2),
        "high_estimate": round(high_estimate, 2),
        "model": base_model_name,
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

    print(predict_property(sample_property))
