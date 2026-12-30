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
import joblib 

from sklearn.model_selection import train_test_split
from tqdm import tqdm
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from mover_lab import LABORATORY_CODES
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
    PRIMARY_ID,
    GROUP_COLUMN,
    ID_COLUMNS,
    PARQUET_M_TRAIN_IMPUTED,
    PARQUET_M_VAL_IMPUTED,
    PARQUET_M_TEST_IMPUTED,
    JOBLIB_M_IMPUTER,
    PARQUET_M_TRAIN_SCALED,
    PARQUET_M_VAL_SCALED,
    PARQUET_M_TEST_SCALED,
    JOBLIB_M_SCALER,
    OUTCOME_COLUMNS
)


###############################################################################
# Execution flags
###############################################################################

RUN_SPLIT = False
RUN_SELECT_PREDICTORS = False
RUN_IMPUTATION = False
RUN_SCALING = True


###############################################################################
# Dataset splitting
###############################################################################

def split_mover_dataset():
    """
    Stratified surgery-level splitting based on LOG_ID.

    Training:   80%
    Validation:  5%
    Test:       15%

    Stratification is based on the surgery-level PO-AKI
    outcome. Patients may occur in multiple datasets.
    """

    ################################
    # Load consolidated dataset
    ################################

    df_preprocessed = pd.read_parquet(
        PARQUET_M_PREPROCESSED
    )

    print("\nConsolidated MOVER dataset:")
    print(f"Shape: {df_preprocessed.shape}")

    print(
        f"Patients: "
        f"{df_preprocessed[GROUP_COLUMN].nunique():,}"
    )

    print(
        f"Surgeries: "
        f"{df_preprocessed[PRIMARY_ID].nunique():,}"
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
        raise ValueError("Missing identifiers")

    if df_preprocessed[PRIMARY_ID].duplicated().any():
        raise ValueError(f"Duplicated {PRIMARY_ID}s")

    if not df_preprocessed[TARGET_COLUMN].isin(
        [0, 1]
    ).all():
        raise ValueError("Invalid outcome labels")

    ################################
    # Sort surgical identifiers
    ################################

    df_preprocessed = (
        df_preprocessed
        .sort_values(PRIMARY_ID)
        .reset_index(drop=True)
    )

    ################################
    # Calculate target surgery counts
    ################################

    n_surgeries = len(df_preprocessed)

    n_train = round(n_surgeries * TRAIN_RATIO)
    n_val = round(n_surgeries * VAL_RATIO)

    ################################
    # Stratified surgery-level splitting
    ################################

    with tqdm(
        total=2,
        desc="Splitting surgical episodes",
        unit="step"
    ) as pbar:

        # Training: 80%
        # Remaining: 20%

        df_train, df_remaining = train_test_split(
            df_preprocessed,
            train_size=n_train,
            stratify=df_preprocessed[TARGET_COLUMN],
            random_state=RANDOM_STATE
        )

        pbar.update(1)

        # Validation: 5%
        # Test: 15%

        df_val, df_test = train_test_split(
            df_remaining,
            train_size=n_val,
            stratify=df_remaining[TARGET_COLUMN],
            random_state=RANDOM_STATE
        )

        pbar.update(1)

    ################################
    # Validate surgical isolation
    ################################

    train_ids = set(df_train[PRIMARY_ID])
    val_ids = set(df_val[PRIMARY_ID])
    test_ids = set(df_test[PRIMARY_ID])

    if (
        train_ids & val_ids
        or train_ids & test_ids
        or val_ids & test_ids
    ):
        raise ValueError("Surgery overlap detected")

    if (
        train_ids | val_ids | test_ids
        != set(df_preprocessed[PRIMARY_ID])
    ):
        raise ValueError("Surgery count mismatch")

    ################################
    # Inspect patient overlap
    ################################

    train_mrn = set(df_train[GROUP_COLUMN])
    val_mrn = set(df_val[GROUP_COLUMN])
    test_mrn = set(df_test[GROUP_COLUMN])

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
    # Verify existing split assignment
    ################################

    if Path(CSV_M_SPLIT).exists():

        df_previous_split = pd.read_csv(
            CSV_M_SPLIT,
            dtype=str
        )

        comparison_columns = ID_COLUMNS + ["split"]

        previous = (
            df_previous_split[comparison_columns]
            .astype(str)
            .sort_values(PRIMARY_ID)
            .reset_index(drop=True)
        )

        current = (
            df_split[comparison_columns]
            .astype(str)
            .sort_values(PRIMARY_ID)
            .reset_index(drop=True)
        )

        if not previous.equals(current):
            raise ValueError(
                "Split assignments have changed"
            )

        print("\nExisting split assignments verified.")

    ################################
    # Dataset summary
    ################################

    summary = []

    for name, df in datasets.items():

        summary.append({

            "dataset": name,

            "patients":
                df[GROUP_COLUMN].nunique(),

            "patient_pct": (
                100 * df[GROUP_COLUMN].nunique()
                / df_preprocessed[GROUP_COLUMN].nunique()
            ),

            "surgeries": len(df),

            "surgery_pct": (
                100 * len(df) / n_surgeries
            ),

            "po_aki": int(
                df[TARGET_COLUMN].sum()
            ),

            "po_aki_pct": (
                100 * df[TARGET_COLUMN].mean()
            )
        })

    df_split_summary = pd.DataFrame(
        summary
    ).round(2)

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
    print("MOVER SURGERY-LEVEL DATASET SPLIT")
    print("=" * 70)

    print("\nDataset distribution:")
    print(df_split_summary.to_string(index=False))

    print("\nDataset shapes:")
    print(f"Training:   {df_train.shape}")
    print(f"Validation: {df_val.shape}")
    print(f"Test:       {df_test.shape}")

    print("\nSurgery overlap:")

    print(
        f"Train / Validation: "
        f"{len(train_ids & val_ids)}"
    )

    print(
        f"Train / Test: "
        f"{len(train_ids & test_ids)}"
    )

    print(
        f"Validation / Test: "
        f"{len(val_ids & test_ids)}"
    )

    print("\nPatient overlap:")

    print(
        f"Train / Validation: "
        f"{len(train_mrn & val_mrn)}"
    )

    print(
        f"Train / Test: "
        f"{len(train_mrn & test_mrn)}"
    )

    print(
        f"Validation / Test: "
        f"{len(val_mrn & test_mrn)}"
    )

    if (
        train_mrn & val_mrn
        or train_mrn & test_mrn
        or val_mrn & test_mrn
    ):
        print(
            "\nWARNING: Patients overlap between datasets."
        )

    print("\nExported datasets:")

    for _, path in outputs:
        print(path)

    print("=" * 70)

    return df_train, df_val, df_test



###############################################################################
# Prediction-time feature selection
###############################################################################

def select_predictors(df):
    """
    Prepare candidate predictors for PO-AKI prediction
    at the end of surgery.

    Exclude identifiers, outcome labels and explicitly
    postoperative features.
    """

    ################################
    # Identify candidate predictors
    ################################

    excluded_columns = (
        ID_COLUMNS + OUTCOME_COLUMNS
    )

    feature_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    ################################
    # Exclude postoperative features
    ################################

    postop_features = [
        f"postop_{feature}"
        for feature in LABORATORY_CODES
        if f"postop_{feature}" in feature_columns
    ]

    predictor_columns = [
        col for col in feature_columns
        if col not in postop_features
    ]

    ################################
    # Create predictors and outcome
    ################################

    X = df[predictor_columns].copy()

    y = df[TARGET_COLUMN].copy()

    groups = df[GROUP_COLUMN].copy()

    ################################
    # Print excluded features
    ################################

    print("\nExcluded postoperative features:")

    for feature in postop_features:
        print(feature)

    ################################
    # Predictor summary
    ################################

    print("\nPredictor selection summary:")

    print(
        f"Consolidated features: "
        f"{len(feature_columns)}"
    )

    print(
        f"Excluded postoperative features: "
        f"{len(postop_features)}"
    )

    print(
        f"Candidate predictors: "
        f"{len(predictor_columns)}"
    )

    print(f"\nPredictor shape: {X.shape}")
    print(f"Outcome shape: {y.shape}")
    print(f"Group shape: {groups.shape}")

    return X, y, groups



###############################################################################
# Missing data imputation
###############################################################################

def fit_imputer(X_train, feature_groups=None):
    """Fit imputation parameters for the supplied dataset."""

    ################################
    # Validate feature availability
    ################################
    empty_features = X_train.columns[X_train.isna().all()].tolist()

    if empty_features:
        raise ValueError(f"Completely missing features: {empty_features}")

    ################################
    # Identify feature types
    ################################

    if feature_groups is None:
        numerical_columns = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical_columns = [col for col in X_train.columns if col not in numerical_columns]
        binary_columns = [
            col for col in numerical_columns
            if X_train[col].dropna().isin([0, 1]).all()
        ]

        continuous_columns = [col for col in numerical_columns if col not in binary_columns]

        feature_groups = {
            "continuous": (continuous_columns, "median"),
            "binary": (binary_columns, "most_frequent"),
            "categorical": (categorical_columns, "most_frequent")
        }

    ################################
    # Fit imputers
    ################################
    imputers = {}
    for name, (columns, strategy) in tqdm(feature_groups.items(), desc="Fitting imputers", unit="group"):
        if not columns:
            continue

        values = X_train[columns].copy()

        if name == "categorical":
            values = values.astype(object).where(values.notna(), np.nan)
        else:
            values = values.astype(float)

        if name == "binary" and (values.notna() & ~values.isin([0, 1])).any().any():
            raise ValueError("Invalid binary feature values")

        imputer = SimpleImputer(strategy=strategy)
        imputer.fit(values)

        imputers[name] = {
            "columns": columns,
            "strategy": strategy,
            "imputer": imputer
        }

    ################################
    # Summary
    ################################
    print("\nImputation feature groups:")

    for name, (columns, strategy) in feature_groups.items():
        print(f"{name.capitalize()}: {len(columns)} ({strategy})")

    return imputers


def transform_imputer(X, imputers):
    X_imputed = X.copy()
    for name, settings in imputers.items():

        columns = settings["columns"]
        imputer = settings["imputer"]
        values = X[columns].copy()

        if name == "categorical":
            values = (values.astype(object).where(values.notna(), np.nan))

        else:
            values = values.astype(float)

        X_imputed[columns] = (imputer.transform(values))

        if name == "binary":
            X_imputed[columns] = (X_imputed[columns].astype("Int8"))

    return X_imputed



###############################################################################
# Feature standardisation
###############################################################################

def fit_scaler(X, continuous_columns):
    """Fit Z-score standardisation parameters."""

    values = X[continuous_columns].astype(float)

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Invalid values before standardisation")

    scaler = StandardScaler()
    scaler.fit(values)

    return {
        "columns": continuous_columns,
        "scaler": scaler
    }


def transform_scaler(X, settings):
    """Apply standardisation to numerical features only."""

    X_scaled = X.copy()

    columns = settings["columns"]
    scaler = settings["scaler"]

    X_scaled[columns] = scaler.transform(X[columns].astype(float))

    return X_scaled



###############################################################################
# Main execution
###############################################################################

if __name__ == "__main__":
    if RUN_SPLIT:
        df_train, df_val, df_test = (split_mover_dataset())

    if RUN_SELECT_PREDICTORS:
        df_train = pd.read_parquet(PARQUET_M_TRAIN)
        X_train, y_train, groups_train = (select_predictors(df_train))

    if RUN_IMPUTATION:
        ################################
        # Define datasets
        ################################
        datasets = [
            ("train", PARQUET_M_TRAIN, PARQUET_M_TRAIN_IMPUTED),
            ("val", PARQUET_M_VAL, PARQUET_M_VAL_IMPUTED),
            ("test", PARQUET_M_TEST, PARQUET_M_TEST_IMPUTED)
        ]

        imputers = {}
        summary = []

        feature_groups = None
        predictor_columns = None

        ################################
        # Split-specific imputation
        ################################
        for name, input_path, output_path in tqdm(datasets, desc="Imputing datasets", unit="dataset"):

            print(f"\nImputing {name} dataset:")

            # Load dataset and select predictors
            df = pd.read_parquet(input_path)
            X, y, groups = select_predictors(df)

            # Verify consistency of predictor columns
            if predictor_columns is None:
                predictor_columns = X.columns.copy()

            elif not X.columns.equals(predictor_columns):
                raise ValueError(f"{name}: predictor columns do not match")

            missing_before = int(X.isna().sum().sum())

            # Fit split-specific imputer
            imputers[name] = fit_imputer(X, feature_groups=feature_groups)

            # Retain training-defined feature groups
            if feature_groups is None:

                feature_groups = {
                    group: (settings["columns"], settings["strategy"])
                    for group, settings in imputers[name].items()
                }

            # Apply imputation
            X_imputed = transform_imputer(X, imputers[name])

            missing_after = int(X_imputed.isna().sum().sum())

            ################################
            # Validate imputed features
            ################################
            if missing_after != 0:
                raise ValueError(f"{name}: missing values remain")

            if not X_imputed.index.equals(df.index):
                raise ValueError(f"{name}: row alignment has changed")

            binary_columns = feature_groups.get("binary", ([], None))[0]

            if not X_imputed[binary_columns].isin([0, 1]).all().all():
                raise ValueError(f"{name}: invalid binary values")

            ################################
            # Restore identifiers and outcomes
            ################################
            df_imputed = pd.concat(
                [df[ID_COLUMNS], X_imputed, df[OUTCOME_COLUMNS]], axis=1
            )

            ################################
            # Export imputed dataset
            ################################

            df_imputed.to_parquet(output_path, index=False)

            print(f"Exported: {output_path}")
            print(f"Shape: {df_imputed.shape}")

            summary.append({
                "dataset": name,
                "surgeries": len(df_imputed),
                "predictors": X_imputed.shape[1],
                "columns": df_imputed.shape[1],
                "missing_before": missing_before,
                "missing_after": missing_after
            })

        ################################
        # Save fitted imputers
        ################################
        joblib.dump(imputers, JOBLIB_M_IMPUTER)

        ################################
        # Final summary
        ################################
        df_imputation_summary = pd.DataFrame(summary)

        print("\n" + "=" * 70)
        print("MOVER SPLIT-SPECIFIC IMPUTATION SUMMARY")
        print("=" * 70)

        print(df_imputation_summary.to_string(index=False))

        print("\nImputation feature groups:")

        for name, (columns, strategy) in feature_groups.items():
            print(f"{name.capitalize()}: {len(columns)} ({strategy})")

        print(f"\nFitted imputers saved: {JOBLIB_M_IMPUTER}")

        print("=" * 70)


    if RUN_SCALING:

        ################################
        # Load imputation metadata
        ################################

        imputers = joblib.load(JOBLIB_M_IMPUTER)

        continuous_columns = imputers["train"]["continuous"]["columns"]
        binary_columns = imputers["train"]["binary"]["columns"]

        ################################
        # Define datasets
        ################################

        datasets = [
            ("train", PARQUET_M_TRAIN_IMPUTED, PARQUET_M_TRAIN_SCALED),
            ("val", PARQUET_M_VAL_IMPUTED, PARQUET_M_VAL_SCALED),
            ("test", PARQUET_M_TEST_IMPUTED, PARQUET_M_TEST_SCALED)
        ]

        scalers = {}
        summary = []

        ################################
        # Split-specific standardisation
        ################################

        for name, input_path, output_path in tqdm(
            datasets, desc="Standardising datasets", unit="dataset"
        ):

            print(f"\nStandardising {name} dataset:")

            df = pd.read_parquet(input_path)

            X = df.drop(columns=ID_COLUMNS + OUTCOME_COLUMNS)

            # Fit and transform independently for each split
            scalers[name] = fit_scaler(X, continuous_columns)
            X_scaled = transform_scaler(X, scalers[name])

            ################################
            # Validate standardisation
            ################################

            if X_scaled.isna().any().any():
                raise ValueError(f"{name}: missing values detected")

            if not X_scaled[binary_columns].equals(X[binary_columns]):
                raise ValueError(f"{name}: binary features have changed")

            means = X_scaled[continuous_columns].mean()
            stds = X_scaled[continuous_columns].std(ddof=0)

            scaler = scalers[name]["scaler"]
            constant_features = scaler.var_ == 0

            if not np.allclose(means, 0, atol=1e-8):
                raise ValueError(f"{name}: standardised means are not zero")

            expected_stds = np.sqrt(scaler.var_) / scaler.scale_

            if not np.allclose(stds, expected_stds, atol=1e-8):
                raise ValueError(f"{name}: unexpected standard deviations")

            ################################
            # Restore identifiers and outcomes
            ################################

            df_scaled = pd.concat(
                [df[ID_COLUMNS], X_scaled, df[OUTCOME_COLUMNS]], axis=1
            )

            ################################
            # Export standardised dataset
            ################################

            df_scaled.to_parquet(output_path, index=False)

            print(f"Exported: {output_path}")
            print(f"Shape: {df_scaled.shape}")

            summary.append({
                "dataset": name,
                "surgeries": len(df_scaled),
                "predictors": X_scaled.shape[1],
                "standardised": len(continuous_columns),
                "binary": len(binary_columns),
                "constant": int(constant_features.sum()),
                "missing": int(X_scaled.isna().sum().sum()),
                "max_abs_mean": means.abs().max()
            })

        ################################
        # Save fitted scalers
        ################################

        joblib.dump(scalers, JOBLIB_M_SCALER)

        ################################
        # Final summary
        ################################

        df_scaling_summary = pd.DataFrame(summary).round(8)

        print("\n" + "=" * 70)
        print("MOVER SPLIT-SPECIFIC STANDARDISATION SUMMARY")
        print("=" * 70)

        print(df_scaling_summary.to_string(index=False))

        print(f"\nFitted scalers saved: {JOBLIB_M_SCALER}")

        print("=" * 70)
