from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import load_config


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = Report(
        [
            DataDriftPreset(),
        ]
    )

    evaluation = report.run(current_data=current_data, reference_data=reference_data)
    evaluation.save_html(output_path)


def main() -> None:
    config = load_config()

    feature_file = Path(config["data"]["features_path"]) / "house_prices_features.csv"
    report_path = Path("monitoring/reports/data_drift_report.html")

    df = pd.read_csv(feature_file)

    reference_data = df.iloc[:900].copy()
    current_data = df.iloc[900:].copy()

    columns_to_monitor = [
        "OverallQual",
        "OverallCond",
        "GrLivArea",
        "LotArea",
        "PropertyAge",
        "TotalBathrooms",
        "TotalSF",
        "GarageCars",
        "GarageArea",
        "Neighborhood",
        "SalePrice",
    ]

    reference_data = reference_data[columns_to_monitor]
    current_data = current_data[columns_to_monitor]

    generate_drift_report(reference_data, current_data, report_path)

    print(f"Drift report saved to: {report_path}")


if __name__ == "__main__":
    main()