import pandas as pd
import pytest
import logging

from src.data.load_data import load_data


# ============================================================
# TEST 1 - LOAD VALID CSV
# ============================================================

def test_load_valid_csv(tmp_path):

    expected_df = pd.DataFrame({
        "PULocationID": [1, 2],
        "DOLocationID": [3, 4]
    })

    file_path = tmp_path / "test_taxi.csv"

    expected_df.to_csv(
        file_path,
        index=False
    )

    result = load_data(file_path)

    pd.testing.assert_frame_equal(
        result,
        expected_df
    )


# ============================================================
# TEST 2 - FILE NOT FOUND
# ============================================================

def test_file_not_found(tmp_path):

    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):

        load_data(file_path)


# ============================================================
# TEST 3 - LOGGING
# ============================================================

def test_load_data_logging(tmp_path, caplog):

    df = pd.DataFrame({
        "PULocationID": [1, 2]
    })

    file_path = tmp_path / "test_taxi.csv"

    df.to_csv(file_path, index=False)

    with caplog.at_level(logging.INFO):

        load_data(file_path)

    assert "Dataset loaded successfully" in caplog.text