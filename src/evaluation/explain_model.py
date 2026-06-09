from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import shap

from src.config import load_config


def main() -> None:
    config = load_config()

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    model_name = config["model"]["name"]
    model_uri = f"models:/{model_name}/latest"

    model = mlflow.sklearn.load_model(model_uri)

    feature_file = Path(config["data"]["features_path"]) / "house_prices_features.csv"
    df = pd.read_csv(feature_file)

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

    X = df[features].copy()

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    X_transformed = preprocessor.transform(X)

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(regressor)
    shap_values = explainer.shap_values(X_transformed)

    output_dir = Path("docs/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        show=False,
    )

    output_path = output_dir / "shap_summary.png"
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    print(f"SHAP summary plot saved to: {output_path}")


if __name__ == "__main__":
    main()
