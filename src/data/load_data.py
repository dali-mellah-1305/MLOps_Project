# ============================================================
# NYC Taxi Trip Duration Prediction
# Data Loading Module
# ============================================================


# 1. IMPORT LIBRARIES

import pandas as pd
import logging

from pathlib import Path

from src.config import (
    RAW_DATA_PATH,
    ZONE_LOOKUP_PATH
)


# 2. CREATE LOGGER

logger = logging.getLogger(__name__)


# 3. LOAD DATA FUNCTION

def load_data(path: Path) -> pd.DataFrame:

    """
    Load a CSV file and return a Pandas DataFrame.

    Parameters
    ----------
    path : Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """

    # Check file existence

    if not path.is_file():

        logger.error(f"File not found: {path}")

        raise FileNotFoundError(
            f"File not found: {path}"
        )

    # Load dataset

    logger.info(f"Loading dataset: {path.name}")

    df = pd.read_csv(path)

    # Log dataset information

    logger.info(f"Rows: {df.shape[0]}")

    logger.info(f"Columns: {df.shape[1]}")

    logger.info("Dataset loaded successfully")

    return df


# 4. MAIN FUNCTION

def main():

    logger.info("Data loading started")

    # Load datasets

    trips = load_data(RAW_DATA_PATH)

    zones = load_data(ZONE_LOOKUP_PATH)

    # Display dataset information

    print("\n===== TAXI DATASET =====")

    print("Shape:", trips.shape)

    print(trips.head())

    print("\n===== ZONE DATASET =====")

    print("Shape:", zones.shape)

    print(zones.head())

    logger.info("Data loading completed")


# 5. ENTRY POINT

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )
    )

    main()