from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["PropertyAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]

    df["TotalBathrooms"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )

    df["TotalPorchSF"] = (
        df["OpenPorchSF"]
        + df["EnclosedPorch"]
        + df["3SsnPorch"]
        + df["ScreenPorch"]
    )

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)

    df["SalePriceLog"] = np.log1p(df["SalePrice"])

    return df


def save_features(df: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    config = load_config()

    processed_file = Path(config["data"]["processed_path"]) / "house_prices_processed.csv"
    feature_file = Path(config["data"]["features_path"]) / "house_prices_features.csv"

    df = pd.read_csv(processed_file)
    feature_df = create_features(df)

    save_features(feature_df, feature_file)

    print(f"Feature dataset created: {feature_df.shape}")
    print(f"Saved to: {feature_file}")


if __name__ == "__main__":
    main()