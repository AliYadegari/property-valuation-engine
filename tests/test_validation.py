import pandas as pd

from src.validation.validate_data import validate_data


def test_validate_data_passes_valid_dataframe():
    df = pd.DataFrame(
        {
            "Id": [1],
            "SalePrice": [208500],
            "GrLivArea": [1710],
            "LotArea": [8450],
            "OverallQual": [7],
            "OverallCond": [5],
            "YearBuilt": [2003],
            "Neighborhood": ["CollgCr"],
        }
    )

    validate_data(df)
