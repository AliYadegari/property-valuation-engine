from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import load_config


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def within_percentage(y_true, y_pred, percentage: float) -> float:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    errors = np.abs((y_true - y_pred) / y_true) * 100
    return np.mean(errors <= percentage) * 100


def main() -> None:
    config = load_config()

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    feature_file = Path(config["data"]["features_path"]) / "house_prices_features.csv"
    df = pd.read_csv(feature_file)

    target = config["model"]["target"]

    features = [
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

    X = df[features]
    y = df[target]

    categorical_features = ["Neighborhood"]
    numeric_features = [col for col in features if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    params = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "random_state": config["model"]["random_state"],
    }

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LGBMRegressor(**params)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"],
    )

    with mlflow.start_run(run_name="lightgbm_valuation_model"):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        mape = mean_absolute_percentage_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        within_10 = within_percentage(y_test, predictions, 10)
        within_15 = within_percentage(y_test, predictions, 15)

        mlflow.log_params(params)
        mlflow.log_param("model_type", "LightGBMRegressor")
        mlflow.log_param("features", features)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mape", mape)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("within_10_percent", within_10)
        mlflow.log_metric("within_15_percent", within_15)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=config["model"]["name"],
        )

        print("LightGBM Model Results")
        print(f"MAE:  {mae:,.2f}")
        print(f"RMSE: {rmse:,.2f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"R²:   {r2:.4f}")
        print(f"Within ±10%: {within_10:.2f}%")
        print(f"Within ±15%: {within_15:.2f}%")


if __name__ == "__main__":
    main()
