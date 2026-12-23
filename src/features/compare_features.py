# ============================================================
# NYC Taxi Trip Duration Prediction
# Feature Engineering Regression Testing
# ============================================================


# 1. IMPORT LIBRARIES

import pandas as pd

from pathlib import Path

from src.config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    METADATA_COLUMNS,
    MODEL_FEATURES
)

from src.features.feature_engineering import (
    get_preview_path
)


# ============================================================
# 2. DATASET COMPARISON FUNCTION
# ============================================================

def compare_datasets(
    name: str,
    original_path: Path
) -> bool:

    """
    Compare original and refactored datasets.
    """

    print(f"\n===== {name} COMPARISON =====")

    # Get refactored dataset path

    refactored_path = get_preview_path(
        original_path
    )

    # Check file existence

    if not original_path.is_file():

        print(f"Missing file: {original_path}")

        return False

    if not refactored_path.is_file():

        print(f"Missing file: {refactored_path}")

        return False

    # Load datasets

    original = pd.read_csv(original_path)

    refactored = pd.read_csv(refactored_path)

    # Display shapes

    print("Original shape:", original.shape)

    print("Refactored shape:", refactored.shape)

    # Select columns used by the model

    columns = (
        METADATA_COLUMNS + MODEL_FEATURES
    )

    try:

        # Select and sort original dataset

        old_selected = (

            original[columns]

            .sort_values(columns)

            .reset_index(drop=True)

        )

        # Select and sort refactored dataset

        new_selected = (

            refactored[columns]

            .sort_values(columns)

            .reset_index(drop=True)

        )

        # Compare both datasets

        pd.testing.assert_frame_equal(

            old_selected,

            new_selected,

            check_dtype=False,

            check_exact=False,

            rtol=1e-9,

            atol=1e-9

        )

        print("Regression Test: PASSED")

        return True

    except (AssertionError, KeyError) as error:

        print("Regression Test: FAILED")

        print(str(error)[:1000])

        return False


# ============================================================
# 3. MAIN FUNCTION
# ============================================================

def main():

    print(
        "===== FEATURE ENGINEERING REGRESSION TESTING ====="
    )

    # Compare training datasets

    train_passed = compare_datasets(

        "TRAIN",

        TRAIN_PATH

    )

    # Compare validation datasets

    validation_passed = compare_datasets(

        "VALIDATION",

        VALIDATION_PATH

    )

    # Compare test datasets

    test_passed = compare_datasets(

        "TEST",

        TEST_PATH

    )

    # Collect results

    results = [

        train_passed,

        validation_passed,

        test_passed

    ]

    # Final summary

    print("\n===== FINAL RESULT =====")

    print(
        f"Datasets passed: {sum(results)}/3"
    )

    if all(results):

        print(
            "Feature Engineering Regression Testing: PASSED"
        )

    else:

        print(
            "Feature Engineering Regression Testing: FAILED"
        )

        raise SystemExit(1)


# ============================================================
# 4. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()