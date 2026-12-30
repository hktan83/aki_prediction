"""Consolidate MOVER predictor exports at the surgical (LOG_ID) level.

Prediction cutoff: OUT_OR_DTTM (end of surgery).
This module does not split, impute, scale, select features, or rerun extraction.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CACHE_PATH, PARQUET_M_COHORT, PARQUET_M_SURGERY,
    PARQUET_M_COMORBIDITIES, PARQUET_M_MEDICATIONS_FEATURES,
    PARQUET_M_LAB_COUNTS, PARQUET_M_PREPROCESSED, CSV_M_PREPROCESSED,
)
# Use the final V6 export, not the older waveform parquet.
from config import CSV_M_WAVEFORM_FEATURES
from mover_comorbidities import load_comorbidity_definitions
from mover_medications import load_medication_definitions

EXPECTED_PATIENTS = 19_016
EXPECTED_SURGERIES = 29_316

ID_COLUMNS = ["MRN", "LOG_ID"]
OUTCOME_COLUMNS = ["po_aki", "spo_aki", "po_akd", "denovo_akd"]

# Keep the cohort's original names for compatibility (BIRTH_DATE stores age).
COHORT_PREDICTORS = [
    "BIRTH_DATE", "SEX", "HEIGHT", "WEIGHT", "BMI",
    "ASA_RATING_C", "SURGERY_DURATION", "ANESTHESIA_DURATION",
]

# These columns are used for timing validation only, not as predictors.
COHORT_TIMING_COLUMNS = [
    "IN_OR_DTTM", "OUT_OR_DTTM", "AN_STOP_DATETIME",
    "baseline_time", "baseline_source", "baseline_creatinine",
]

WAVEFORM_FEATURES = [
    # ART -- V6
    "MAP_min", "MAP_p5", "MAP_CV", "AUT_65", "TWA_65",
    "hypo_dur_65", "hypo_fraction_65",
    "num_hypo_events_65", "len_hypo_event_avg_65",
    "AUT_55", "TWA_55", "hypo_dur_55", "hypo_fraction_55",
    "num_hypo_events_55", "len_hypo_event_avg_55",
    # ECG -- V6.1
    "tachy_dur", "brady_dur", "TWA_tachy", "TWA_brady",
    "SDNN", "RMSSD", "pNN50", "ectopic_density",
    # PPG -- V6 (PI predictors intentionally excluded)
    "PWAV",
]


COMORBIDITY_FEATURES = [
    definition["name"]
    for definition in load_comorbidity_definitions()["comorbidities"]
]

MEDICATION_FEATURES = [
    definition["name"]
    for definition in load_medication_definitions()
]


# The current exports are not time-restricted. Only enable after replacing
# them with temporally validated exports (diagnoses known and drugs
# administered/documented by the prediction cutoff).
INCLUDE_VERIFIED_COMORBIDITIES = False
INCLUDE_VERIFIED_MEDICATIONS = False


def require_columns(df, columns, name):
    """Fail if the expected schema is not present."""
    if not df.columns.is_unique:
        raise ValueError(f"{name}: duplicate column names")
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name}: missing columns: {missing}")


def validate_ids(df, name, keys):
    """Preserve identifiers as strings and reject missing/invalid keys."""
    require_columns(df, keys, name)
    df = df.copy()
    for col in keys:
        df[col] = df[col].astype("string")
        invalid = (
            df[col].isna()
            | df[col].str.strip().eq("")
            | df[col].ne(df[col].str.strip())
        )
        if invalid.any():
            raise ValueError(f"{name}: {invalid.sum():,} invalid {col} values")
    return df


def read_table(path, name):
    """Read an existing export without recomputing its features."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name}: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(
            path, dtype={"LOG_ID": "string", "MRN": "string"},
            low_memory=False,
        )
    raise ValueError(f"{name}: unsupported file format: {path.suffix}")


def check_binary(df, columns, name, allow_missing=True):
    """Validate existing binary indicators without imputing missingness."""
    for col in columns:
        values = df[col]
        if not allow_missing and values.isna().any():
            raise ValueError(f"{name}: missing values in {col}")
        if not values.dropna().isin([0, 1, True, False]).all():
            raise ValueError(f"{name}: non-binary values in {col}")


def numeric_clean(df, columns, name):
    """Reject nonnumeric encodings; mark invalid infinities as missing."""
    for col in columns:
        values = pd.to_numeric(df[col], errors="raise")
        invalid = values.isin([np.inf, -np.inf])
        if invalid.any():
            print(f"{name}: {col}: {invalid.sum():,} infinite values -> missing")
        df[col] = values.mask(invalid)
    return df


def prepare_cohort(df_cohort, expected_patients=EXPECTED_PATIENTS,
                   expected_surgeries=EXPECTED_SURGERIES):
    """Audit retained cohort fields before collapsing duplicate LOG_IDs."""
    name = "Cohort"
    required = ID_COLUMNS + OUTCOME_COLUMNS + COHORT_PREDICTORS + COHORT_TIMING_COLUMNS
    require_columns(df_cohort, required, name)
    df = validate_ids(df_cohort[required], name, ID_COLUMNS)

    for col in ["IN_OR_DTTM", "OUT_OR_DTTM", "AN_STOP_DATETIME", "baseline_time"]:
        df[col] = pd.to_datetime(df[col], errors="raise")

    print("\nCohort duplicate audit:")
    print(f"  Original rows: {len(df):,}")
    duplicate_rows = df["LOG_ID"].duplicated(keep=False)
    print(f"  LOG_IDs with repeated rows: {df.loc[duplicate_rows, 'LOG_ID'].nunique():,}")
    print(f"  Excess rows: {df['LOG_ID'].duplicated().sum():,}")

    # Strict check, including conflicts between missing and observed values.
    check_columns = [col for col in required if col != "LOG_ID"]
    conflicts = (
        df.loc[duplicate_rows]
        .groupby("LOG_ID", sort=False)[check_columns]
        .nunique(dropna=False)
        .gt(1)
    )

    # Resolve isolated age conflicts by preserving missingness
    age_conflict_ids = conflicts.index[
        conflicts["BIRTH_DATE"]
        & conflicts.sum(axis=1).eq(1)
    ]

    if len(age_conflict_ids):

        df.loc[
            df["LOG_ID"].isin(age_conflict_ids),
            "BIRTH_DATE"
        ] = pd.NA

        conflicts.loc[age_conflict_ids, "BIRTH_DATE"] = False

        print(
            f"  Age conflicts resolved as missing: "
            f"{len(age_conflict_ids):,}"
        )


    if conflicts.any(axis=1).any():
        counts = conflicts.sum()
        print(counts[counts.gt(0)].to_string())
        raise ValueError(
            f"Cohort: {conflicts.any(axis=1).sum():,} conflicting LOG_IDs; "
            "resolve them before consolidation. No records exported."
        )

    # Administrative fields not selected above are not used in the model.
    df = df.drop_duplicates("LOG_ID").reset_index(drop=True)
    if len(df) != expected_surgeries or df["MRN"].nunique() != expected_patients:
        raise ValueError(
            f"Unexpected cohort size: {len(df):,} surgeries, "
            f"{df['MRN'].nunique():,} patients; expected "
            f"{expected_surgeries:,} and {expected_patients:,}."
        )

    check_binary(df, OUTCOME_COLUMNS, name, allow_missing=False)

    if (
        df["IN_OR_DTTM"].isna().any()
        or df["OUT_OR_DTTM"].isna().any()
        or df["OUT_OR_DTTM"].le(df["IN_OR_DTTM"]).any()
    ):
        raise ValueError("Cohort: invalid operating-room timestamps")

    # The outcome algorithm permits a postoperative baseline fallback.
    # Only independently eligible preoperative values may be predictors.
    is_preop = (
        df["baseline_source"].eq("PREOP")
        & df["baseline_time"].notna()
        & df["baseline_time"].ge(df["IN_OR_DTTM"] - pd.Timedelta(days=30))
        & df["baseline_time"].le(df["IN_OR_DTTM"])
    )
    df["preop_creatinine"] = df["baseline_creatinine"].where(is_preop)
    # Anaesthesia can finish after OR exit: withhold total duration then.
    anesthesia_known = (
        df["AN_STOP_DATETIME"].notna()
        & df["AN_STOP_DATETIME"].le(df["OUT_OR_DTTM"])
    )
    df["ANESTHESIA_DURATION"] = df["ANESTHESIA_DURATION"].where(anesthesia_known)

    predictors = COHORT_PREDICTORS + ["preop_creatinine"]
    df = df[ID_COLUMNS + predictors + OUTCOME_COLUMNS].copy()
    numeric_clean(
        df,
        ["BIRTH_DATE", "HEIGHT", "WEIGHT", "BMI", "SURGERY_DURATION",
         "ANESTHESIA_DURATION", "preop_creatinine"],
        name,
    )
    print(f"  Final patients: {df['MRN'].nunique():,}")
    print(f"  Final surgeries: {len(df):,}")
    return df


def validate_source(df, cohort, name, keys, feature_columns):
    """Check uniqueness, cohort membership, identity agreement and schema."""
    require_columns(df, keys + feature_columns, name)
    df = validate_ids(df[keys + feature_columns], name, keys)
    if df["LOG_ID"].duplicated().any():
        repeated = df.loc[df["LOG_ID"].duplicated(keep=False)]
        conflicting = (
            repeated.groupby("LOG_ID", sort=False)
            .nunique(dropna=False).gt(1).any(axis=1).sum()
        )
        raise ValueError(
            f"{name}: {df['LOG_ID'].duplicated().sum():,} excess rows, "
            f"{conflicting:,} conflicting LOG_IDs. Resolve before merging."
        )
    if not df["LOG_ID"].isin(cohort["LOG_ID"]).all():
        raise ValueError(f"{name}: LOG_IDs outside the eligible cohort")
    if "MRN" in keys:
        expected = df["LOG_ID"].map(cohort.set_index("LOG_ID")["MRN"])
        if not df["MRN"].eq(expected).all():
            raise ValueError(f"{name}: MRN disagrees with cohort LOG_ID")
    return df


def merge_features(cohort, df, name, keys):
    """Perform a one-to-one left merge and verify the row count."""
    overlap = set(cohort.columns).intersection(df.columns) - set(keys)
    if overlap:
        raise ValueError(f"{name}: overlapping feature columns: {sorted(overlap)}")
    n_before = len(cohort)
    merged = cohort.merge(
        df, on=keys, how="left", validate="one_to_one",
        indicator="_feature_merge", sort=False,
    )
    matched = int(merged["_feature_merge"].eq("both").sum())
    print(f"  {name}: {matched:,}/{n_before:,} surgeries matched "
          f"({n_before - matched:,} unmatched)")
    merged = merged.drop(columns="_feature_merge")
    if len(merged) != n_before or not merged["LOG_ID"].is_unique:
        raise ValueError(f"{name}: merge changed cohort cardinality")
    return merged


def audit_optional_export(path, cohort, name, columns=None):
    """Review deferred domain exports without including them automatically."""
    if not Path(path).is_file():
        print(f"  {name}: export unavailable; deferred")
        return None
    df = read_table(path, name)
    if columns is None:
        columns = [col for col in df.columns if col not in ID_COLUMNS]
    df = validate_source(df, cohort, name, ID_COLUMNS, columns)
    print(f"  {name}: {len(df):,} surgeries; {len(columns)} features audited")
    return df


def feature_missingness(df, feature_domains):
    """Return descriptive availability of the entire consolidated cohort."""
    records = []
    for domain, features in feature_domains.items():
        for col in features:
            n = int(df[col].notna().sum())
            total = len(df)
            records.append({
                "domain": domain,
                "feature_name": col,
                "data_type": str(df[col].dtype),
                "n_total": total,
                "n_available": n,
                "n_missing": total - n,
                "availability_rate": round(100 * n / total, 2),
                "missing_rate": round(100 * (total - n) / total, 2),
            })
    return pd.DataFrame(records)


def consolidate_mover_features():
    """Consolidate all available MOVER predictor datasets."""

    from config import (
        CACHE_PATH,
        PARQUET_M_COHORT,
        PARQUET_M_SURGERY,
        PARQUET_M_COMORBIDITIES,
        PARQUET_M_MEDICATIONS_FEATURES,
        PARQUET_M_LAB_FEATURES,
        CSV_M_WAVEFORM_FEATURES,
        PARQUET_M_HEMO_PERIOP_FEATURES,
        PARQUET_M_PREPROCESSED,
        CSV_M_PREPROCESSED
    )

    from mover_comorbidities import load_comorbidity_definitions
    from mover_medications import load_medication_definitions
    from mover_lab import LABORATORY_CODES

    ################################
    # Initialise preprocessed dataset
    ################################

    df_preprocessed = prepare_cohort(
        read_table(PARQUET_M_COHORT, "Cohort")
    )

    # Remove the previous isolated creatinine predictor.
    # This will be replaced by the laboratory feature dataset.
    df_preprocessed = df_preprocessed.drop(
        columns=["preop_creatinine"],
        errors="ignore"
    )

    original_keys = df_preprocessed[ID_COLUMNS].copy()

    domains = {
        "demographics": COHORT_PREDICTORS[:6],
        "surgery": COHORT_PREDICTORS[6:]
    }

    print("\nInitial preprocessed DataFrame:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")

    ################################
    # Consolidate surgical features
    ################################

    raw = read_table(
        PARQUET_M_SURGERY,
        "Surgery"
    )

    # Automatically retrieve all surgical predictors
    surgery_features = [
        col for col in raw.columns
        if col not in ID_COLUMNS
    ]

    if not surgery_features:
        raise ValueError("Surgery: no predictors found")

    # Prevent outcome labels entering the predictors
    if set(surgery_features).intersection(OUTCOME_COLUMNS):
        raise ValueError(
            "Surgery: unexpected outcome columns"
        )

    df_surgery_features = validate_source(
        raw,
        df_preprocessed,
        "Surgery",
        ID_COLUMNS,
        surgery_features
    )

    ################################
    # Identify feature types
    ################################

    surgery_categories = [
        col for col in surgery_features
        if col.startswith("surgery_")
    ]

    surgery_numerical = [
        col for col in surgery_features
        if col not in surgery_categories
    ]

    ################################
    # Validate surgical features
    ################################

    check_binary(
        df_surgery_features,
        surgery_categories,
        "Surgery"
    )

    if (
        df_surgery_features[surgery_categories]
        .fillna(0)
        .sum(axis=1)
        .gt(1)
        .any()
    ):
        raise ValueError(
            "Surgery: multiple active surgical categories"
        )

    numeric_clean(
        df_surgery_features,
        surgery_numerical,
        "Surgery"
    )

    ################################
    # Merge surgical predictors
    ################################

    df_preprocessed = merge_features(
        df_preprocessed,
        df_surgery_features,
        "Surgery",
        ID_COLUMNS
    )

    domains["surgery"] += surgery_features

    print("\nAfter merging surgical features:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")

    ################################
    # Consolidate comorbidities
    ################################

    comorbidity_features = [
        definition["name"]
        for definition in load_comorbidity_definitions()[
            "comorbidities"
        ]
    ]

    df_comorbidity_features = validate_source(
        read_table(
            PARQUET_M_COMORBIDITIES,
            "Comorbidities"
        ),
        df_preprocessed,
        "Comorbidities",
        ID_COLUMNS,
        comorbidity_features
    )

    check_binary(
        df_comorbidity_features,
        comorbidity_features,
        "Comorbidities"
    )

    df_preprocessed = merge_features(
        df_preprocessed,
        df_comorbidity_features,
        "Comorbidities",
        ID_COLUMNS
    )

    domains["comorbidities"] = comorbidity_features

    print("\nAfter merging comorbidity features:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")

    ################################
    # Consolidate medications
    ################################

    medication_features = [
        definition["name"]
        for definition in load_medication_definitions()
    ]

    df_medication_features = validate_source(
        read_table(
            PARQUET_M_MEDICATIONS_FEATURES,
            "Medications"
        ),
        df_preprocessed,
        "Medications",
        ID_COLUMNS,
        medication_features
    )

    check_binary(
        df_medication_features,
        medication_features,
        "Medications"
    )

    df_preprocessed = merge_features(
        df_preprocessed,
        df_medication_features,
        "Medications",
        ID_COLUMNS
    )

    domains["medications"] = medication_features

    print("\nAfter merging medication features:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")

    ################################
    # Consolidate laboratory features
    ################################

    lab_features = [
        f"{phase}_{feature}"
        for feature in LABORATORY_CODES
        for phase in ["preop", "intraop", "postop"]
    ]

    df_lab_features = validate_source(
        read_table(
            PARQUET_M_LAB_FEATURES,
            "Laboratory"
        ),
        df_preprocessed,
        "Laboratory",
        ID_COLUMNS,
        lab_features
    )

    numeric_clean(
        df_lab_features,
        lab_features,
        "Laboratory"
    )

    df_preprocessed = merge_features(
        df_preprocessed,
        df_lab_features,
        "Laboratory",
        ID_COLUMNS
    )

    domains["laboratory"] = lab_features

    print("\nAfter merging laboratory features:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")

    ################################
    # Consolidate waveform features
    ################################

    df_waveform_features = validate_source(
        read_table(
            CSV_M_WAVEFORM_FEATURES,
            "Waveforms V6"
        ),
        df_preprocessed,
        "Waveforms V6",
        ["LOG_ID"],
        WAVEFORM_FEATURES
    )

    numeric_clean(
        df_waveform_features,
        WAVEFORM_FEATURES,
        "Waveforms V6"
    )

    df_preprocessed = merge_features(
        df_preprocessed,
        df_waveform_features,
        "Waveforms V6",
        ["LOG_ID"]
    )

    domains["waveform"] = WAVEFORM_FEATURES

    print("\nAfter merging waveform features:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")


    ################################
    # Consolidate numerical haemodynamic features
    ################################

    hemo_features = [
        f"{phase}_{feature}_{stat}"
        for phase in ["preop", "intraop", "postop"]
        for feature in ["sbp", "dbp", "map", "hr", "pulse_rate", "spo2"]
        for stat in ["mean", "min", "max"]
    ]

    df_hemo_features = validate_source(
        read_table(
            PARQUET_M_HEMO_PERIOP_FEATURES,
            "Numerical haemodynamics"
        ),
        df_preprocessed,
        "Numerical haemodynamics",
        ID_COLUMNS,
        hemo_features
    )

    numeric_clean(
        df_hemo_features,
        hemo_features,
        "Numerical haemodynamics"
    )

    df_preprocessed = merge_features(
        df_preprocessed,
        df_hemo_features,
        "Numerical haemodynamics",
        ID_COLUMNS
    )

    domains["hemodynamics"] = hemo_features

    print("\nAfter merging numerical haemodynamic features:")
    print(df_preprocessed.head().to_string(index=False))
    print(f"Shape: {df_preprocessed.shape}")

    ################################
    # Arrange final dataset columns
    ################################

    predictor_columns = [
        col
        for columns in domains.values()
        for col in columns
    ]

    if len(predictor_columns) != len(set(predictor_columns)):
        raise ValueError(
            "Duplicate predictor names across domains"
        )

    df_preprocessed = df_preprocessed[
        ID_COLUMNS
        + predictor_columns
        + OUTCOME_COLUMNS
    ]

    ################################
    # Final dataset validation
    ################################

    if not (
        df_preprocessed[ID_COLUMNS]
        .reset_index(drop=True)
        .equals(original_keys)
    ):
        raise ValueError(
            "Final cohort identifiers or their order changed"
        )

    if (
        len(df_preprocessed) != EXPECTED_SURGERIES
        or df_preprocessed["MRN"].nunique() != EXPECTED_PATIENTS
    ):
        raise ValueError("Final cohort size mismatch")

    check_binary(
        df_preprocessed,
        OUTCOME_COLUMNS,
        "Consolidated dataset",
        allow_missing=False
    )

    ################################
    # Predictor missingness
    ################################

    missingness = feature_missingness(
        df_preprocessed,
        domains
    )

    missingness_path = (
        Path(CACHE_PATH)
        / "mover_preprocessed_missingness.csv"
    )

    ################################
    # Export consolidated dataset
    ################################

    outputs = [
        (
            df_preprocessed,
            Path(PARQUET_M_PREPROCESSED),
            "parquet"
        ),
        (
            df_preprocessed,
            Path(CSV_M_PREPROCESSED),
            "csv"
        ),
        (
            missingness,
            missingness_path,
            "csv"
        )
    ]

    staged = []

    try:

        for table, path, fmt in outputs:

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            temp = path.with_name(path.name + ".tmp")

            staged.append((temp, path))

            if fmt == "parquet":
                table.to_parquet(temp, index=False)
            else:
                table.to_csv(temp, index=False)

        for temp, path in staged:
            temp.replace(path)

    finally:

        for temp, _ in staged:
            temp.unlink(missing_ok=True)

    ################################
    # Predictor missingness
    ################################

    print("\nPredictor missingness (%):")
    print(missingness.to_string(index=False))

    ################################
    # Export confirmation
    ################################

    for _, path, _ in outputs:
        print(f"\nExported: {path}")

    ################################
    # Final dataset summary
    ################################

    df_feature_summary = pd.DataFrame([
        {
            "domain": domain,
            "n_features": len(features)
        }
        for domain, features in domains.items()
    ])

    print("\n" + "=" * 70)
    print("CONSOLIDATED MOVER DATASET")
    print("=" * 70)

    print(f"\nShape: {df_preprocessed.shape}")
    print(f"Patients: {df_preprocessed['MRN'].nunique():,}")
    print(f"Surgeries: {df_preprocessed['LOG_ID'].nunique():,}")
    print(f"Duplicated LOG_IDs: {df_preprocessed['LOG_ID'].duplicated().sum():,}")

    print("\nFeature summary:")
    print(df_feature_summary.to_string(index=False))

    print(f"\nTotal features: {len(predictor_columns):,}")
    print(f"Outcome labels: {len(OUTCOME_COLUMNS)}")
    print(f"Identifiers: {len(ID_COLUMNS)}")
    print(f"Total columns: {df_preprocessed.shape[1]:,}")

    print("\nOutcome counts (surgery level):")
    print(df_preprocessed[OUTCOME_COLUMNS].sum().to_string())

    print("=" * 70)

    return df_preprocessed


if __name__ == "__main__":
    df_preprocessed = consolidate_mover_features()