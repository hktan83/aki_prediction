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