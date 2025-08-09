import logging 
from pathlib import Path
from typing import List, Dict

import pandas as pd
from src.data.load_card import load_card
from src.utils.paths import get_project_path

logging.basicConfig(level=logging.INFO)

def normalize_label(value) -> str:
    """
    Map raw labels (strings or integers) to 'low' or 'high'.
    Handles Russian words and numeric scores (0–4).
    """
    mapping_str = {
        "низкая": "low",
        "низкая ": "low",
        "ниже среднего": "low",
        "средняя": "high",
        "средняя ": "high",
        "выше среднего": "high",
        "высокая": "high",
    }
    mapping_num = {
        0: "low",
        1: "low",
        2: "high",
        3: "high",
        4: "high",
    }

    if isinstance(value, str):
        return mapping_str.get(value.strip().lower(), value)
    if isinstance(value, (int, float)):
        return mapping_num.get(int(value), value)

    return value


def get_dataset_for_classification(
    path_card: Path,
    sheet: int,
    path_data: Path,
    target_columns: List[str],
    path_for_dataset: Path,
) -> bool:
    """
    Create classification datasets by merging tasting card labels with electrode measurement files.

    Args:
        path_card: Path to tasting card (.ods or .xlsx)
        sheet: Sheet index or name to read from the card
        path_data: Path to folder containing electrode CSVs
        target_columns: List of target columns for classification
        path_for_dataset: Destination folder to save merged datasets        
    """
    logging.info("Starting dataset build")
    logging.info("Card: %s | Sheet: %s | Data dir: %s | Output: %s",
                path_card, sheet, path_data, path_for_dataset)

    # Load tasting card
    tasting_card = load_card(path_card, sheet)
    logging.info("Loaded card: %s rows, %s columns", *tasting_card.shape)

    # Filter by taster
    before = len(tasting_card)
    tasting_card = tasting_card[tasting_card["Дегустатор"] == "Леонова Т."].copy()
    logging.info("Filtered by taster 'Леонова Т.': %d -> %d rows", before, len(tasting_card))

    # Validate required columns
    required = {"sample_id", *target_columns}
    missing = required.difference(tasting_card.columns)
    if missing:
        logging.error("Missing required columns in tasting card: %s", sorted(missing))
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    # Keep only sample_id and targets
    tasting_card = tasting_card[["sample_id", *target_columns]].copy()
    tasting_card["sample_id"] = tasting_card["sample_id"].astype(int).astype(str)
    logging.debug("Prepared tasting card columns: %s", list(tasting_card.columns))

    # Normalize labels
    for col in target_columns:
        tasting_card[col] = tasting_card[col].apply(normalize_label)
    logging.info("Normalized target columns: %s", target_columns)

    # Collect electrode data and merge
    dataset_map: Dict[str, pd.DataFrame] = {}
    files = list(path_data.rglob("*.csv"))
    logging.info("Found %d CSV files in %s", len(files), path_data)

    processed_files = 0
    total_rows_written = 0

    for file in files:
        try:
            electrode = file.stem.split("_")[0]
            logging.debug("Reading %s (electrode=%s)", file, electrode)

            curves = pd.read_csv(file, index_col="exp_id").drop(columns=["filename"], errors="ignore")
            curves["sample_id"] = curves["sample_id"].astype(str)

            merged_df = curves.merge(tasting_card, on="sample_id", how="inner")
            logging.debug("Merged %s: curves=%d rows -> merged=%d rows",
                         electrode, len(curves), len(merged_df))

            dataset_map[electrode] = merged_df
            processed_files += 1
        except Exception as exc:
            logging.exception("Failed to process file: %s (%s)", file, exc)

    # Save all datasets
    path_for_dataset.mkdir(parents=True, exist_ok=True)
    for electrode, df in dataset_map.items():
        out_path = path_for_dataset / f"{electrode}_taste_char.csv"
        df.to_csv(out_path, index=False)
        total_rows_written += len(df)
        logging.info("Saved %s (%d rows)", out_path, len(df))

    logging.info(
        "Done. Processed files: %d | Electrodes: %d | Total rows written: %d",
        processed_files, len(dataset_map), total_rows_written
    )


import os

if __name__ == "__main__":
    path_card = get_project_path() / "data" / "interm" / "coffee_tasting_list.ods"
    path_data = get_project_path() / "data" / "interm" / "datasets"
    target_columns = ["Интенсивность_кислотности", "Интенсивность_сладости", "Интенсивность_горечи"]
    path_for_dataset = get_project_path() / "data" / "processed" / "dataset_taste"

    get_dataset_for_classification(
        path_card,
        2,
        path_data,
        target_columns,
        path_for_dataset
    )

