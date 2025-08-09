import os
import logging
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from src.data.edf_to_dataframe import edf_to_dataframe
from src.utils.paths import get_project_path
from src.data.get_summary_table import get_summary_table

ELECTRODES = ["cu", "ni", "gc", "au"]
all_data = {el: [] for el in ELECTRODES}
all_names = {el: [] for el in ELECTRODES}
target_paths = {
    el: os.path.join(str(get_project_path()), "data", "interm", "electrodes", el)
    for el in ELECTRODES
}

path_raw_data = os.path.join(get_project_path(), "data", "raw")
exp_sample_mapping = os.path.join(get_project_path(), "data", "interm", "exp_id_2_sample_id.csv")

logging.info("Converting raw data to csv...")
for root, _, files in os.walk(path_raw_data):
    for filename in tqdm(files, desc="EDF files"):
        try:
            df = edf_to_dataframe(os.path.join(root, filename))
            parts = filename.replace(".edf", "").split("_")
            electrode = parts[1].lower() if len(parts) > 1 else "unknown"
            all_data[electrode].append(df)
            all_names[electrode].append(filename)
        except Exception as e:
            logging.error(f"Parsing error for file {filename}: {e}")
            
logging.info("Saving converted csv files to electrode-specific folders...")
for electrode, tables in all_data.items():
    filenames = []
    for idx, df in enumerate(tables):
        output_path = os.path.join(
            target_paths[electrode],
            all_names[electrode][idx].replace(".edf", ".csv")
        )
        filenames.append(output_path.split(os.sep)[-1])
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            df.to_csv(output_path, index=False)
        except Exception as e:
            logger.error(f"Error saving {output_path}: {e}")
    summary_table = get_summary_table(tables, filenames)
    mapping_df = pd.read_csv(exp_sample_mapping)
    summary_table = mapping_df.merge(summary_table, on='exp_id', how='inner')
    summary_table.to_csv(os.path.join(get_project_path(), 'data', 'interm', 'datasets', f'{electrode}_dataset.csv'), index=False)


