from src.config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH
)

from src.features.feature_engineering import (
    get_preview_path
)


def test_processed_datasets_exist():

    paths = [
        get_preview_path(TRAIN_PATH),
        get_preview_path(VALIDATION_PATH),
        get_preview_path(TEST_PATH)
    ]

    for path in paths:

        assert path.is_file(), f"Missing dataset: {path}"

        assert path.stat().st_size > 0, (
            f"Empty dataset: {path}"
        )
