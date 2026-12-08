import re
import yaml
import pandas as pd
from tqdm.auto import tqdm
from config import *


def load_medication_definitions():
    """
    Load medication category definitions from YAML.
    """
    with open(YAML_M_MEDICATIONS, "r", encoding="utf-8") as f:
        definitions = yaml.safe_load(f)

    return definitions["medication_categories"]


def classify_medications(df_cohort, df_medications):
    """
    Extract and classify medication records at LOG_ID level.

    Medication categories are not mutually exclusive.
    Original medication columns and timestamps are retained.
    """

    medication_definitions = load_medication_definitions()

    # Standardise column names
    df_medications = df_medications.copy()
    df_medications.columns = df_medications.columns.str.upper()

    # Filter medication records within the study cohort
    cohort_log_ids = df_cohort["LOG_ID"].dropna().unique()

    df_medications = df_medications[
        df_medications["LOG_ID"].isin(cohort_log_ids)
    ].copy()

    # Combine medication names for keyword matching
    medication_text = (
        df_medications["MEDICATION_NM"].fillna("").astype(str)
        + " "
        + df_medications["DISPLAY_NAME"].fillna("").astype(str)
    ).str.upper()

    classified_medications = []

    # Classify each medication category independently

    pbar = tqdm(
        medication_definitions,
        desc="Classifying medications",
        unit="category"
    )
    for category in pbar:

        category_name = category["name"]
        pbar.set_postfix_str(category_name)

        keywords = category["keywords"]
        exclude_keywords = category.get("exclude_keywords", [])

        # Build inclusion pattern
        include_pattern = "|".join(
            re.escape(keyword.upper())
            for keyword in keywords
        )

        matched = medication_text.str.contains(
            include_pattern,
            regex=True,
            na=False
        )

        # Apply category-specific exclusions
        if exclude_keywords:

            exclude_pattern = "|".join(
                re.escape(keyword.upper())
                for keyword in exclude_keywords
            )

            excluded = medication_text.str.contains(
                exclude_pattern,
                regex=True,
                na=False
            )

            matched &= ~excluded

        # Extract matched medication records
        df_category = df_medications.loc[matched].copy()

        df_category["medication_class"] = category_name

        classified_medications.append(df_category)

    # Consolidate classified medication records
    df_medications_classified = pd.concat(
        classified_medications,
        ignore_index=True
    )

    return df_medications_classified
