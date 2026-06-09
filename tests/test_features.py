import pandas as pd

from src.features.build_features import create_features


def test_create_features_adds_expected_columns():
    df = pd.DataFrame(
        {
            "YrSold": [2008],
            "YearBuilt": [2003],
            "YearRemodAdd": [2003],
            "FullBath": [2],
            "HalfBath": [1],
            "BsmtFullBath": [1],
            "BsmtHalfBath": [0],
            "OpenPorchSF": [61],
            "EnclosedPorch": [0],
            "3SsnPorch": [0],
            "ScreenPorch": [0],
            "TotalBsmtSF": [856],
            "1stFlrSF": [856],
            "2ndFlrSF": [854],
            "GarageArea": [548],
            "Fireplaces": [0],
            "PoolArea": [0],
            "SalePrice": [208500],
        }
    )

    result = create_features(df)

    expected_columns = [
        "PropertyAge",
        "RemodAge",
        "TotalBathrooms",
        "TotalPorchSF",
        "TotalSF",
        "HasGarage",
        "HasBasement",
        "HasFireplace",
        "HasPool",
        "SalePriceLog",
    ]

    for column in expected_columns:
        assert column in result.columns
