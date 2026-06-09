from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import load_config


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def main() -> None:
    config = load_config()

    feature_file = Path(config["data"]["features_path"]) / "house_prices_features.csv"
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(feature_file)

    target = config["model"]["target"]

    features = [
        "Neighborhood",
        "OverallQual",
        "OverallCond",
        "GrLivArea",
        "LotArea",
        "PropertyAge",
        "TotalBathrooms",
        "TotalSF",
        "HasGarage",
        "HasBasement",
        "HasFireplace",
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

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", DummyRegressor(strategy="median")),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"],
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    mape = mean_absolute_percentage_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("Baseline Model Results")
    print(f"MAE:  {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"R²:   {r2:.4f}")

    model_path = model_dir / "baseline_model.joblib"
    joblib.dump(model, model_path)

    print(f"Saved baseline model to: {model_path}")


if __name__ == "__main__":
    main()
