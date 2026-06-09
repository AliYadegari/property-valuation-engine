from pathlib import Path

import pandas as pd

from src.config import load_config

REQUIRED_COLUMNS = [
    "Id",
    "SalePrice",
    "GrLivArea",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "Neighborhood",
]


def validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_no_duplicate_ids(df: pd.DataFrame) -> None:
    if df["Id"].duplicated().any():
        duplicate_count = df["Id"].duplicated().sum()
        raise ValueError(f"Found duplicate property IDs: {duplicate_count}")


def validate_value_ranges(df: pd.DataFrame) -> None:
    checks = {
        "SalePrice": df["SalePrice"].gt(0),
        "GrLivArea": df["GrLivArea"].gt(0),
        "LotArea": df["LotArea"].gt(0),
        "OverallQual": df["OverallQual"].between(1, 10),
        "OverallCond": df["OverallCond"].between(1, 10),
        "YearBuilt": df["YearBuilt"].between(1800, 2026),
    }

    failed_checks = [name for name, result in checks.items() if not result.all()]

    if failed_checks:
        raise ValueError(f"Failed validation checks: {failed_checks}")


def validate_missing_target(df: pd.DataFrame) -> None:
    if df["SalePrice"].isna().any():
        missing_count = df["SalePrice"].isna().sum()
        raise ValueError(f"Missing SalePrice values: {missing_count}")


def validate_data(df: pd.DataFrame) -> None:
    validate_required_columns(df)
    validate_no_duplicate_ids(df)
    validate_value_ranges(df)
    validate_missing_target(df)


def main() -> None:
    config = load_config()
    processed_file = (
        Path(config["data"]["processed_path"]) / "house_prices_processed.csv"
    )

    df = pd.read_csv(processed_file)
    validate_data(df)

    print("Data validation passed.")


if __name__ == "__main__":
    main()
