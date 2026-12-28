import pandas as pd
import numpy as np

from tqdm.auto import tqdm
from config import *


# Preliminary laboratory feature mapping
LABORATORY_CODES = {
    "creatinine": ["2160-0"],
    "hemoglobin": ["30350-3"],
    "hematocrit": ["20570-8"],
    "platelets": ["26515-7"],
    "wbc": ["33256-9"],
    "potassium": ["2823-3"],
    "sodium": ["2951-2"],
    "chloride": ["2075-0"],
    "bicarbonate": ["2028-9"],
    "glucose": ["2345-7"],
    "ast": ["1920-8"],
    "alt": ["1742-6"],
    "bilirubin": ["1975-2"],
    "albumin": ["1751-7"],
    "hba1c": ["17856-6", "4548-4"]
}


def analyse_lab_avai(
    df_cohort,
    df_labs,
    preop_days=7,
    postop_days=7
):
    """Analyse laboratory availability across perioperative phases."""

    # Prepare surgical cohort
    cohort = df_cohort[
        ["MRN", "LOG_ID", "IN_OR_DTTM", "OUT_OR_DTTM"]
    ].drop_duplicates("LOG_ID").copy()

    for col in ["IN_OR_DTTM", "OUT_OR_DTTM"]:
        cohort[col] = pd.to_datetime(
            cohort[col],
            errors="raise"
        )

    cohort = cohort.reset_index(drop=True)

    n_surgeries = len(cohort)

    # Define perioperative windows
    preop_start = (
        cohort["IN_OR_DTTM"]
        - pd.Timedelta(days=preop_days)
    ).to_numpy(dtype="datetime64[ns]")

    in_or = cohort["IN_OR_DTTM"].to_numpy(dtype="datetime64[ns]")

    out_or = cohort["OUT_OR_DTTM"].to_numpy(dtype="datetime64[ns]")

    postop_end = (
        cohort["OUT_OR_DTTM"]
        + pd.Timedelta(days=postop_days)
    ).to_numpy(dtype="datetime64[ns]")

    # Restrict laboratory records to selected features
    selected_codes = [
        code
        for codes in LABORATORY_CODES.values()
        for code in codes
    ]

    print("\nFiltering selected laboratory records...")

    labs = df_labs.loc[
        df_labs["LAB_CODE"].isin(selected_codes)
        & df_labs["MRN"].isin(cohort["MRN"]),
        [
            "MRN",
            "LAB_CODE",
            "OBSERVATION_VALUE",
            "COLLECTION_DATETIME"
        ]
    ].copy()

    # Retain numeric measurements
    labs["OBSERVATION_VALUE"] = pd.to_numeric(
        labs["OBSERVATION_VALUE"],
        errors="coerce"
    )

    labs["COLLECTION_DATETIME"] = pd.to_datetime(
        labs["COLLECTION_DATETIME"],
        format="mixed",
        errors="coerce"
    )

    labs = labs.dropna(
        subset=[
            "OBSERVATION_VALUE",
            "COLLECTION_DATETIME"
        ]
    )

    labs = labs[np.isfinite(labs["OBSERVATION_VALUE"])]

    print(f"Selected laboratory records: {len(labs):,}")

    # Group surgical admissions by patient
    cohort_groups = cohort.groupby("MRN").indices

    results = []

    # Store measurement counts for every surgical admission
    df_lab_counts = cohort[["MRN", "LOG_ID"]].copy()

    # Iterate through laboratory features
    for feature, codes in tqdm(
        LABORATORY_CODES.items(),
        desc="Analysing laboratory availability",
        unit="feature"
    ):

        df_feature = labs[labs["LAB_CODE"].isin(codes)]

        preop_counts = np.zeros(n_surgeries, dtype=np.int64)
        intraop_counts = np.zeros(n_surgeries, dtype=np.int64)
        postop_counts = np.zeros(n_surgeries, dtype=np.int64)

        for mrn, group in df_feature.groupby("MRN", sort=False):

            indices = cohort_groups.get(mrn)

            if indices is None:
                continue

            timestamps = np.sort(
                group["COLLECTION_DATETIME"]
                .to_numpy(dtype="datetime64[ns]")
            )

            # Locate perioperative boundaries
            idx_preop = np.searchsorted(timestamps, preop_start[indices], side="left")
            idx_in_or = np.searchsorted(timestamps, in_or[indices], side="left")
            idx_out_or = np.searchsorted(timestamps, out_or[indices], side="left")
            idx_postop = np.searchsorted(timestamps, postop_end[indices], side="right")

            # Count measurements within each phase
            preop_counts[indices] = idx_in_or - idx_preop
            intraop_counts[indices] = idx_out_or - idx_in_or
            postop_counts[indices] = idx_postop - idx_out_or

        # Summarise availability
        for phase, counts in [
            ("preop", preop_counts),
            ("intraop", intraop_counts),
            ("postop", postop_counts)
        ]:

            n_available = int((counts > 0).sum())
            n_missing = n_surgeries - n_available

            results.append({
                "feature": feature,
                "phase": phase,
                "total_surgeries": n_surgeries,
                "n_measurements": int(counts.sum()),
                "n_available": n_available,
                "n_missing": n_missing,
                "availability_pct": round(n_available / n_surgeries * 100, 2),
                "missing_pct": round(n_missing / n_surgeries * 100, 2),
                "mean_measurements": round(
                    counts[counts > 0].mean(), 2
                ) if n_available else np.nan
            })

            df_lab_counts[
                f"{feature}_{phase}_count"
            ] = counts

    return pd.DataFrame(results), df_lab_counts


def inspect_lab_units(df_labs):
    """Inspect measurement units across selected laboratory features."""

    results = []

    for feature, codes in tqdm(
        LABORATORY_CODES.items(),
        desc="Inspecting laboratory units"
    ):

        df_feature = df_labs.loc[
            df_labs["LAB_CODE"].isin(codes),
            [
                "LAB_CODE",
                "LAB_NAME",
                "MEASUREMENT_UNITS",
                "OBSERVATION_VALUE"
            ]
        ].copy()

        df_feature["OBSERVATION_VALUE"] = pd.to_numeric(
            df_feature["OBSERVATION_VALUE"],
            errors="coerce"
        )

        summary = (
            df_feature
            .groupby(
                ["LAB_CODE", "LAB_NAME", "MEASUREMENT_UNITS"],
                dropna=False
            )
            .agg(
                n_records=("OBSERVATION_VALUE", "size"),
                n_numeric=("OBSERVATION_VALUE", "count"),
                minimum=("OBSERVATION_VALUE", "min"),
                median=("OBSERVATION_VALUE", "median"),
                maximum=("OBSERVATION_VALUE", "max")
            )
            .reset_index()
        )

        summary.insert(0, "feature", feature)
        results.append(summary)

    return pd.concat(results, ignore_index=True)


def extract_lab_features(
    df_cohort,
    df_labs,
    preop_days=30,
    postop_days=30
):
    """Extract latest laboratory measurements by surgical episode."""

    cohort = df_cohort[
        ["MRN", "LOG_ID", "IN_OR_DTTM", "OUT_OR_DTTM"]
    ].drop_duplicates().copy()

    if not cohort["LOG_ID"].is_unique:
        raise ValueError("Conflicting surgical records in cohort")

    cohort = cohort.reset_index(drop=True)

    # Initialise laboratory feature DataFrame
    df_lab_features = cohort[["MRN", "LOG_ID"]].copy()

    # Define perioperative observation windows
    IN_OR = pd.to_datetime(cohort["IN_OR_DTTM"])
    OUT_OR = pd.to_datetime(cohort["OUT_OR_DTTM"])

    WINDOWS = {
        "preop": (
            IN_OR - pd.Timedelta(days=preop_days),
            IN_OR
        ),
        "intraop": (IN_OR, OUT_OR),
        "postop": (
            OUT_OR,
            OUT_OR + pd.Timedelta(days=postop_days)
        )
    }

    # Filter relevant laboratory records
    selected_codes = [
        code
        for codes in LABORATORY_CODES.values()
        for code in codes
    ]

    labs = df_labs.loc[
        df_labs["LAB_CODE"].isin(selected_codes)
        & df_labs["MRN"].isin(cohort["MRN"]),
        [
            "MRN",
            "LAB_CODE",
            "OBSERVATION_VALUE",
            "COLLECTION_DATETIME",
            "MEASUREMENT_UNITS"
        ]
    ].copy()

    labs["OBSERVATION_VALUE"] = pd.to_numeric(
        labs["OBSERVATION_VALUE"],
        errors="coerce"
    )

    labs["COLLECTION_DATETIME"] = pd.to_datetime(
        labs["COLLECTION_DATETIME"],
        format="mixed",
        errors="coerce"
    )

    labs["MEASUREMENT_UNITS"] = (
        labs["MEASUREMENT_UNITS"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Remove invalid measurements
    labs = labs.loc[
        np.isfinite(labs["OBSERVATION_VALUE"])
        & labs["OBSERVATION_VALUE"].ne(9999999)
        & labs["COLLECTION_DATETIME"].notna()
        & labs["MEASUREMENT_UNITS"].notna()
        & labs["MEASUREMENT_UNITS"].ne("unknown")
    ].copy()

    cohort_groups = cohort.groupby("MRN").indices

    # Process each laboratory feature
    for feature, codes in tqdm(
        LABORATORY_CODES.items(),
        desc="Extracting laboratory features"
    ):

        df_feature = labs.loc[
            labs["LAB_CODE"].isin(codes)
        ].copy()

        # Retain the predominant source unit for this initial extraction.
        # Avoid mixing laboratory values with different units.
        unit_counts = df_feature["MEASUREMENT_UNITS"].value_counts()

        if not unit_counts.empty:
            selected_unit = unit_counts.index[0]

            df_feature = df_feature.loc[
                df_feature["MEASUREMENT_UNITS"].eq(selected_unit)
            ].copy()

            print(f"\n{feature}: {selected_unit}")

        # Initialise output arrays
        feature_values = {
            phase: np.full(len(cohort), np.nan)
            for phase in WINDOWS
        }

        # Extract independently for each patient's surgeries
        for mrn, group in df_feature.groupby("MRN", sort=False):

            indices = cohort_groups.get(mrn)

            if indices is None:
                continue

            group = group.drop_duplicates(
                subset=["COLLECTION_DATETIME", "OBSERVATION_VALUE"]
            )

            # Remove ambiguous values at identical collection times
            group = group.drop_duplicates(
                subset=["COLLECTION_DATETIME"],
                keep=False
            ).sort_values("COLLECTION_DATETIME")

            times = group["COLLECTION_DATETIME"].to_numpy(
                dtype="datetime64[ns]"
            )

            values = group["OBSERVATION_VALUE"].to_numpy(
                dtype=float
            )

            for phase, (start, end) in WINDOWS.items():

                starts = start.iloc[indices].to_numpy(
                    dtype="datetime64[ns]"
                )

                ends = end.iloc[indices].to_numpy(
                    dtype="datetime64[ns]"
                )

                # Postoperative upper boundary is inclusive
                side = "right" if phase == "postop" else "left"

                positions = np.searchsorted(
                    times, ends, side=side
                ) - 1

                valid = positions >= 0

                valid_indices = indices[valid]
                valid_positions = positions[valid]

                within_window = (
                    times[valid_positions] >= starts[valid]
                )

                feature_values[phase][
                    valid_indices[within_window]
                ] = values[valid_positions[within_window]]

        # Append feature columns
        for phase in WINDOWS:

            feature_name = f"{phase}_{feature}_last"

            df_lab_features[feature_name] = feature_values[phase]

            n_available = df_lab_features[feature_name].notna().sum()

            print(
                f"  {feature_name}: "
                f"{n_available:,}/{len(cohort):,} available"
            )

    return df_lab_features