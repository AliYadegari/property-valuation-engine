from pathlib import Path

import pandas as pd

from src.config import load_config


def load_raw_data(file_path: str | Path) -> pd.DataFrame:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {file_path}")

    if file_path.suffix == ".csv":
        return pd.read_csv(file_path)

    raise ValueError(f"Unsupported file format: {file_path.suffix}")


def save_processed_data(df: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    config = load_config()

    raw_file = Path(config["data"]["raw_path"]) / "house_prices.csv"
    processed_file = (
        Path(config["data"]["processed_path"]) / "house_prices_processed.csv"
    )

    df = load_raw_data(raw_file)

    print(f"Loaded raw data: {df.shape}")
    print(df.head())

    save_processed_data(df, processed_file)

    print(f"Saved processed data to: {processed_file}")


if __name__ == "__main__":
    main()
