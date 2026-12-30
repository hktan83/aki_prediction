import pandas as pd
import numpy as np
import yaml

from config import *


def load_surgery_definitions():
    """Load surgical category definitions."""

    with open(YAML_M_SURGERY, "r") as f:
        return yaml.safe_load(f)


def classify_surgical_category(primary_procedure_nm, surgery_defs):
    """Classify a primary procedure into one surgical specialty.

    Trauma is given priority because trauma procedures may also
    contain keywords associated with other surgical categories.
    """

    if pd.isna(primary_procedure_nm):
        return None

    procedure = str(primary_procedure_nm).upper().strip()

    categories = surgery_defs.get("surgical_categories", [])

    ###########################################################################
    # Trauma takes priority
    ###########################################################################

    for category in categories:

        if category.get("name") != "trauma":
            continue

        for keyword in category.get("keywords", []):

            if keyword.upper() in procedure:
                return category.get("full_name")

    ###########################################################################
    # Remaining surgical categories
    ###########################################################################

    for category in categories:

        category_name = category.get("name")

        if category_name in ("trauma", "other"):
            continue

        for keyword in category.get("keywords", []):

            if keyword.upper() in procedure:
                return category.get("full_name")

    ###########################################################################
    # Unmatched procedures
    ###########################################################################

    return "Other / Uncategorized"


###############################################################################
# Previous surgical history
###############################################################################

def extract_prior_surgeries():
    """
    Calculate the number of previous observed completed
    surgeries for each surgical episode.

    Previous surgeries must have ended on or before
    the current surgery's operating-room entry time.
    """

    ################################
    # Load original surgical records
    ################################

    df_history = pd.read_csv(
        CSV_M_INFORMATION,
        usecols=[
            "MRN",
            "LOG_ID",
            "IN_OR_DTTM",
            "OUT_OR_DTTM"
        ],
        dtype={
            "MRN": str,
            "LOG_ID": str
        }
    )

    df_history = df_history.dropna(
        subset=["MRN", "LOG_ID"]
    ).copy()

    ################################
    # Exclude conflicting identities
    ################################

    conflicting_ids = (
        df_history.groupby("LOG_ID")["MRN"]
        .nunique()
    )

    conflicting_ids = conflicting_ids[
        conflicting_ids > 1
    ].index

    df_history = df_history[
        ~df_history["LOG_ID"].isin(conflicting_ids)
    ].copy()

    ################################
    # Convert surgical timestamps
    ################################

    for col in ["IN_OR_DTTM", "OUT_OR_DTTM"]:

        df_history[col] = pd.to_datetime(
            df_history[col],
            format="%m/%d/%y %H:%M",
            errors="coerce"
        )

    ################################
    # Retain valid surgical episodes
    ################################

    df_history = df_history[
        df_history["IN_OR_DTTM"].notna()
        & df_history["OUT_OR_DTTM"].notna()
        & (
            df_history["OUT_OR_DTTM"]
            > df_history["IN_OR_DTTM"]
        )
    ].drop_duplicates().copy()

    # Exclude conflicting surgical timestamps
    conflicting_ids = df_history.loc[
        df_history["LOG_ID"].duplicated(keep=False),
        "LOG_ID"
    ].unique()

    print(
        f"LOG_IDs with conflicting timestamps: "
        f"{len(conflicting_ids):,}"
    )

    df_history = df_history[
        ~df_history["LOG_ID"].isin(conflicting_ids)
    ].copy()

    ################################
    # Calculate previous surgeries
    ################################

    df_history = df_history.sort_values(
        ["MRN", "IN_OR_DTTM"]
    ).reset_index(drop=True)

    df_history["n_prev_surgeries"] = 0

    for mrn, group in df_history.groupby("MRN"):

        previous_end_times = np.sort(
            group["OUT_OR_DTTM"].to_numpy()
        )

        current_start_times = (
            group["IN_OR_DTTM"].to_numpy()
        )

        df_history.loc[
            group.index,
            "n_prev_surgeries"
        ] = np.searchsorted(
            previous_end_times,
            current_start_times,
            side="right"
        )

    df_history["n_prev_surgeries"] = (
        df_history["n_prev_surgeries"]
        .astype("Int64")
    )

    ################################
    # Print surgical history
    ################################

    print("\nPrevious surgical history:")
    print(df_history.head(15).to_string(index=False))

    print("\nPrevious surgery count distribution:")

    print(
        df_history["n_prev_surgeries"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return df_history[
        ["MRN", "LOG_ID", "n_prev_surgeries"]
    ].copy()