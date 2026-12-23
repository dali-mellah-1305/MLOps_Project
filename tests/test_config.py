from src.config import (
    TARGET,
    MODEL_FEATURES,
    MIN_TRIP_DURATION,
    MAX_TRIP_DURATION,
    TRAIN_PATH
)


def test_target():
    assert TARGET == "trip_duration_minutes"


def test_feature_count():
    assert len(MODEL_FEATURES) == 12


def test_no_target_leakage():
    assert TARGET not in MODEL_FEATURES


def test_duration_limits():
    assert 0 < MIN_TRIP_DURATION < MAX_TRIP_DURATION


def test_train_dataset_path_configuration():
    assert TRAIN_PATH.is_absolute()

    assert TRAIN_PATH.name == "train.csv"

    assert TRAIN_PATH.parent.name == "processed"

    assert TRAIN_PATH.parent.parent.name == "Data"
