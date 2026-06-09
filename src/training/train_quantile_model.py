from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import load_config


FEATURES = [
    "Neighborhood",
    "OverallQual",
    "OverallCond",
    "GrLivArea",
    "LotArea",
    "PropertyAge",
    "RemodAge",
    "TotalBathrooms",
    "TotalPorchSF",
    "TotalSF",
    "HasGarage",
    "HasBasement",
    "HasFireplace",
    "HasPool",
    "GarageCars",
    "GarageArea",
    "YearBuilt",
    "YrSold",
    "MoSold",
]


def build_quantile_model(alpha: float, random_state: int) -> Pipeline:
    categorical_features = ["Neighborhood"]
    numeric_features = [col for col in FEATURES if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    regressor = LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def main() -> None:
    config = load_config()

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    feature_file = Path(config["data"]["features_path"]) / "house_prices_features.csv"
    df = pd.read_csv(feature_file)

    X = df[FEATURES]
    y = df[config["model"]["target"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"],
    )

    quantiles = {
        "p10": 0.10,
        "p50": 0.50,
        "p90": 0.90,
    }

    for name, alpha in quantiles.items():
        with mlflow.start_run(run_name=f"lightgbm_quantile_{name}"):
            model = build_quantile_model(
                alpha=alpha,
                random_state=config["model"]["random_state"],
            )

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mae = mean_absolute_error(y_test, predictions)

            mlflow.log_param("model_type", "LightGBMQuantileRegressor")
            mlflow.log_param("quantile", name)
            mlflow.log_param("alpha", alpha)
            mlflow.log_metric("mae", mae)

            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=f"{config['model']['name']}_{name}",
            )

            print(f"{name.upper()} model trained")
            print(f"MAE: {mae:,.2f}")


if __name__ == "__main__":
    main()