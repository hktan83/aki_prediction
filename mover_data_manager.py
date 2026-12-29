###############################################################################
# MOVER Data Manager
#
# Dataset splitting
# Feature preparation
# Missing data imputation
# Feature standardisation
###############################################################################

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (
    PARQUET_M_PREPROCESSED,
    CSV_M_SPLIT,
    PARQUET_M_TRAIN,
    PARQUET_M_VAL,
    PARQUET_M_TEST,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_STATE,
    TARGET_COLUMN,
    GROUP_COLUMN,
    ID_COLUMNS
)


###############################################################################
# Execution flags
###############################################################################

RUN_SPLIT = True
RUN_IMPUTATION = False
RUN_SCALING = False


###############################################################################
# Dataset splitting
###############################################################################

def split_mover_dataset():
    """
    Split the consolidated MOVER dataset into training,
    validation and test datasets at the patient level.

    Stratification is based on whether a patient experienced
    PO-AKI during at least one included surgery.
    """

    ################################
    # Load consolidated dataset
    ################################

    df_preprocessed = pd.read_parquet(PARQUET_M_PREPROCESSED)

    print("\nConsolidated MOVER dataset:")
    print(f"Shape: {df_preprocessed.shape}")

    print(
        f"Patients: "
        f"{df_preprocessed[GROUP_COLUMN].nunique():,}"
    )

    print(
        f"Surgeries: "
        f"{df_preprocessed['LOG_ID'].nunique():,}"
    )

    print(
        f"PO-AKI cases: "
        f"{df_preprocessed[TARGET_COLUMN].sum():,}"
    )

    ################################
    # Validate dataset
    ################################

    if not np.isclose(
        TRAIN_RATIO + VAL_RATIO + TEST_RATIO,
        1.0
    ):
        raise ValueError("Invalid split ratios")

    if df_preprocessed[ID_COLUMNS].isna().any().any():
        raise ValueError("Missing patient or surgery identifiers")

    if df_preprocessed["LOG_ID"].duplicated().any():
        raise ValueError("Duplicated LOG_IDs detected")

    if not df_preprocessed[TARGET_COLUMN].isin(
        [0, 1]
    ).all():
        raise ValueError("Invalid or missing outcome labels")

    ################################
    # Create patient-level DataFrame
    ################################

    df_patients = (
        df_preprocessed
        .groupby(GROUP_COLUMN, as_index=False)
        [TARGET_COLUMN]
        .max()
    )

    print("\nPatient-level DataFrame:")
    print(df_patients.head().to_string(index=False))

    print(f"Shape: {df_patients.shape}")

    ################################
    # Split patients
    ################################

    with tqdm(
        total=2,
        desc="Splitting patients",
        unit="step"
    ) as pbar:

        # Training: 80%
        # Remaining: 20%

        df_train_patients, df_remaining_patients = (
            train_test_split(
                df_patients,
                train_size=TRAIN_RATIO,
                stratify=df_patients[TARGET_COLUMN],
                random_state=RANDOM_STATE
            )
        )

        pbar.update(1)

        # Validation: 5%
        # Test: 15%

        df_val_patients, df_test_patients = (
            train_test_split(
                df_remaining_patients,
                test_size=(
                    TEST_RATIO
                    / (VAL_RATIO + TEST_RATIO)
                ),
                stratify=(
                    df_remaining_patients[TARGET_COLUMN]
                ),
                random_state=RANDOM_STATE
            )
        )

        pbar.update(1)

    ################################
    # Assign surgeries to datasets
    ################################

    df_train = df_preprocessed[
        df_preprocessed[GROUP_COLUMN].isin(
            df_train_patients[GROUP_COLUMN]
        )
    ].copy()

    df_val = df_preprocessed[
        df_preprocessed[GROUP_COLUMN].isin(
            df_val_patients[GROUP_COLUMN]
        )
    ].copy()

    df_test = df_preprocessed[
        df_preprocessed[GROUP_COLUMN].isin(
            df_test_patients[GROUP_COLUMN]
        )
    ].copy()

    ################################
    # Validate split integrity
    ################################

    train_ids = set(df_train[GROUP_COLUMN])
    val_ids = set(df_val[GROUP_COLUMN])
    test_ids = set(df_test[GROUP_COLUMN])

    if (
        train_ids & val_ids
        or train_ids & test_ids
        or val_ids & test_ids
    ):
        raise ValueError("Patient overlap detected between datasets")

    if (
        train_ids | val_ids | test_ids
        != set(df_preprocessed[GROUP_COLUMN])
    ):
        raise ValueError("Patient count mismatch")

    if (
        len(df_train) + len(df_val) + len(df_test)
        != len(df_preprocessed)
    ):
        raise ValueError("Surgery count mismatch")

    ################################
    # Create split assignment
    ################################

    datasets = {
        "train": df_train,
        "val": df_val,
        "test": df_test
    }

    df_split = pd.concat(
        [
            df[ID_COLUMNS].assign(split=name)
            for name, df in datasets.items()
        ],
        ignore_index=True
    )

    print("\nSplit assignment DataFrame:")
    print(df_split.head().to_string(index=False))

    print(f"Shape: {df_split.shape}")

    ################################
    # Dataset summary
    ################################

    summary = []

    for name, df in datasets.items():
        summary.append({
            "dataset": name,
            "patients": df[GROUP_COLUMN].nunique(),
            "patient_pct": (
                100 * df[GROUP_COLUMN].nunique()
                / len(df_patients)
            ),
            "surgeries": len(df),
            "surgery_pct": (
                100 * len(df)
                / len(df_preprocessed)
            ),
            "po_aki": int(df[TARGET_COLUMN].sum()) ,
            "po_aki_pct": (100 * df[TARGET_COLUMN].mean())
        })

    df_split_summary = pd.DataFrame(summary).round(2)

    ################################
    # Export datasets
    ################################

    outputs = [
        (df_split, CSV_M_SPLIT),
        (df_train, PARQUET_M_TRAIN),
        (df_val, PARQUET_M_VAL),
        (df_test, PARQUET_M_TEST)
    ]

    for df, path in tqdm(
        outputs,
        desc="Exporting datasets",
        unit="file"
    ):

        if str(path).endswith(".csv"):
            df.to_csv(path, index=False)

        else:
            df.to_parquet(path, index=False)

    ################################
    # Final summary
    ################################

    print("\n" + "=" * 70)
    print("MOVER DATASET SPLIT")
    print("=" * 70)

    print("\nDataset distribution:")
    print(df_split_summary.to_string(index=False))

    print("\nDataset shapes:")
    print(f"Training:   {df_train.shape}")
    print(f"Validation: {df_val.shape}")
    print(f"Test:       {df_test.shape}")

    print("\nPatient overlap:")

    print(
        f"Train / Validation: "
        f"{len(train_ids & val_ids)}"
    )

    print(
        f"Train / Test:       "
        f"{len(train_ids & test_ids)}"
    )

    print(
        f"Validation / Test:  "
        f"{len(val_ids & test_ids)}"
    )

    print("\nExported datasets:")

    for _, path in outputs:
        print(path)

    print("=" * 70)

    return df_train, df_val, df_test


###############################################################################
# Main execution
###############################################################################

if __name__ == "__main__":
    if RUN_SPLIT:
        df_train, df_val, df_test = (split_mover_dataset())