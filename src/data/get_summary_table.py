import os
import re
import logging
import pandas as pd
from typing import List

# Configure default logging (console output)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)


def get_summary_table(
    dfs: List[pd.DataFrame],
    filenames: List[str],
    expected_length: int = 5698,
    value_column: str = "Current",
) -> pd.DataFrame:
    """
    Combine multiple curve DataFrames into a single summary table.

    Each input df must contain `value_column` (e.g., "Current") with exactly `expected_length` points.
    The `filenames` list must be aligned with `dfs`. Sample id is parsed from filename prefix.

    Output schema:
      columns: [0..expected_length-1, "filename", "exp_id"]
      index: "exp_id" (sorted)
    """
    if len(dfs) != len(filenames):
        logging.error("Mismatch between number of DataFrames and filenames: %d vs %d", len(dfs), len(filenames))
        raise ValueError("`dfs` and `filenames` must have the same length.")

    rows = []
    processed_ids = []
    for i, (df, fname) in enumerate(zip(dfs, filenames), start=1):
        logging.info("Processing file %d/%d: %s", i, len(filenames), fname)

        if value_column not in df.columns:
            logging.error("Column '%s' not found in %s", value_column, fname)
            raise KeyError(f"Column '{value_column}' not found in {fname}")

        values = df[value_column].tolist()

        # enforce fixed length
        if len(values) < expected_length:
            logging.error("Not enough values in %s: %d < %d", fname, len(values), expected_length)
            raise ValueError(f"Not enough values in {fname}: {len(values)} < {expected_length}")
        if len(values) > expected_length:
            logging.warning("Truncating %s from %d to %d points", fname, len(values), expected_length)
            values = values[:expected_length]

        # extract numeric sample id from filename prefix
        prefix = os.path.splitext(fname)[0].split("_")[0]
        digits = re.findall(r"\d+", prefix)
        if not digits:
            logging.error("Cannot extract numeric id from filename: %s", fname)
            raise ValueError(f"Cannot extract numeric id from filename: {fname}")
        exp_id = int("".join(digits))
        processed_ids.append(exp_id)

        values.append(fname)   # filename
        values.append(exp_id)  # id
        rows.append(values)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(by=summary.columns[-1], ignore_index=True)
    summary.columns = [*range(expected_length), "filename", "exp_id"]
    summary.set_index("exp_id", inplace=True)

    logging.info("Summary table shape: %s", summary.shape)

    if summary.isna().any().any():
        logging.error("NaN values detected in the summary table.")
        raise ValueError("NaN values detected in the summary table.")

    return summary
