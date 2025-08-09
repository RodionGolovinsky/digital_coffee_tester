# edf_parser.py
from pathlib import Path
import pandas as pd


def edf_to_dataframe(file_path: str) -> pd.DataFrame:
    """
    Parse an .edf file and return its content as a pandas DataFrame.

    Expected EDF format:
        - Each valid data line has exactly 4 whitespace-separated values
        - Uses encoding 'latin-1'

    Columns returned:
        Time (float), Current (float), Voltage (float)

    :param file_path: path to EDF file
    :return: pd.DataFrame with columns ['Time', 'Current', 'Voltage']
    """
    file_path = Path(file_path)

    if file_path.suffix.lower() != ".edf":
        raise ValueError(f"File {file_path} is not an EDF file")

    with file_path.open("rt", encoding="latin-1") as f:
        times, currents, voltages = [], [], []
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                times.append(parts[1])
                voltages.append(parts[2])
                currents.append(parts[3])

    df = pd.DataFrame({"Time": times, "Current": currents, "Voltage": voltages})

    # Try to convert to numeric types where possible
    for col in ["Time", "Current", "Voltage"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df
