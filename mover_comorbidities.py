import pandas as pd
import yaml
import logging

from config import *


def load_comorbidity_definitions():
    """Load comorbidity ICD-10-CM definitions from YAML."""

    with open(YAML_M_COMORBIDITIES, "r") as f:
        return yaml.safe_load(f)


def extract_comorbidity(df_coding, icd10_pattern):
    """Identify unique patients with a specific comorbidity."""

    mask = (
        df_coding["REF_BILL_CODE_SET_NAME"].eq("ICD-10-CM")
        &
        df_coding["REF_BILL_CODE"].str.contains(
            icd10_pattern,
            regex=True,
            na=False
        )
    )

    return df_coding.loc[mask, "MRN"].dropna().unique()


def extract_comorbidities(df_patients, df_coding):
    """Extract binary comorbidity indicators for eligible patients."""

    logging.info("Extracting comorbidities")

    comorbidity_defs = load_comorbidity_definitions()

    df_comorbidities = (
        df_patients[["MRN"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    for defn in comorbidity_defs["comorbidities"]:

        name = defn["name"]
        icd10_pattern = defn["icd10_pattern"]

        matched_patients = extract_comorbidity(
            df_coding,
            icd10_pattern
        )

        df_comorbidities[name] = (
            df_comorbidities["MRN"]
            .isin(matched_patients)
            .astype("int8")
        )

    return df_comorbidities


def summarise_comorbidities(df_comorbidities):
    """Summarise comorbidity prevalence among eligible patients."""

    comorbidity_defs = load_comorbidity_definitions()

    n_patients = len(df_comorbidities)
    results = []

    for defn in comorbidity_defs["comorbidities"]:

        name = defn["name"]
        full_name = defn["full_name"]

        count = int(df_comorbidities[name].sum())

        results.append({
            "comorbidity": name,
            "full_name": full_name,
            "total_patients": n_patients,
            "n_patients": count,
            "percentage": (
                round(count / n_patients * 100, 2)
                if n_patients else float("nan")
            )
        })

    return pd.DataFrame(results)