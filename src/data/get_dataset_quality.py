import logging
from pathlib import Path
from typing import Dict

import pandas as pd
from src.data.load_card import load_card
from src.utils.paths import get_project_path

logging.basicConfig(level=logging.INFO)


def get_quality_dataset(
    path_card: Path,
    sheet: int,
    path_curves_csv: Path,
    path_curves_dir: Path,
    path_for_dataset: Path,
) -> bool:
    """
    Create 'quality' classification dataset by averaging taste scores and merging with curves data.

    Args:
        path_card: Path to tasting card (.ods or .xlsx)
        sheet: Sheet index or name to read from the card
        path_curves_csv: CSV file with all curves data
        path_curves_dir: Directory with curves CSVs by electrode
        path_for_dataset: Destination folder to save merged datasets
    """
    logging.info("Starting quality dataset build")
    logging.info("Card: %s | Sheet: %s", path_card, sheet)

    # Load tasting card
    df_card = load_card(path_card, sheet)
    logging.info("Loaded tasting card: %d rows, %d columns", *df_card.shape)

    # Filter by taster
    before = len(df_card)
    df_chosen = df_card[df_card["Дегустатор"] == "Леонова Т."].copy()
    logging.info("Filtered by taster: %d -> %d rows", before, len(df_chosen))

    # Ensure numeric taste scores
    score_cols = ["балл_сладость", "балл_горечь", "балл_кислотность"]
    for col in score_cols:
        df_chosen[col] = df_chosen[col].astype(float)

    # Compute average quality
    df_chosen["quality"] = df_chosen[score_cols].mean(axis=1).astype(float)

    # Binarize quality
    df_chosen.loc[df_chosen["quality"] <= 7.0, "quality"] = 1
    df_chosen.loc[df_chosen["quality"] > 7.0, "quality"] = 10
    df_chosen["quality"] = df_chosen["quality"].replace({1: "bad", 10: "good"})
    logging.info("Quality column created (bad/good classification)")

    # Load curves CSV for merging
    df_curves = pd.read_csv(path_curves_csv)
    merged_df = df_curves.merge(
        df_chosen[["number_of_sample", "quality"]],
        how="right",
        on="number_of_sample"
    )
    logging.info("Merged curves CSV with quality labels: %d rows", len(merged_df))

    # Concatenate curves with quality labels for all electrodes
    dictionary: Dict[str, pd.DataFrame] = concat.concat_card_curves(
        df_chosen[["number_of_sample", "quality"]],
        path_curves_dir
    )
    logging.info("Concatenated %d electrode datasets", len(dictionary))

    # Save datasets
    path_for_dataset.mkdir(parents=True, exist_ok=True)
    for electrode, df in dictionary.items():
        filename = f"{electrode}quality_classification.csv"
        out_path = path_for_dataset / filename
        df.to_csv(out_path, index=False)
        logging.info("Saved %s (%d rows)", out_path, len(df))

    logging.info("Quality dataset build completed successfully")
    return True


if __name__ == "__main__":
    base = Path(get_project_path())

    path_card = base / "data" / "clear_data" / "Новая дегустация_new.ods"
    path_curves_csv = base / "data" / "clear_data" / "all_data_with_numbers" / "all_data_au_with_numbers_of_sample.csv"
    path_curves_dir = base / "data" / "clear_data" / "all_data_with_numbers"
    path_for_dataset = base / "data" / "datasets_classification" / "dataset_quality"

    get_quality_dataset(
        path_card,
        2,
        path_curves_csv,
        path_curves_dir,
        path_for_dataset
    )
