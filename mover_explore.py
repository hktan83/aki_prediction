import os, random, gzip
import pandas as pd
import numpy as np
import yaml
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import xml.etree.ElementTree as ET
import pyarrow.parquet as pq

from collections import defaultdict
from tqdm import tqdm
from datetime import datetime, timedelta
from pathlib import Path
from tqdm.auto import tqdm

from config import *
from cohort_stats import *
from waveform_decode import *
from patient_stats import patient_stats
from aki_creatinine import compute_aki_flags
from mover_comorbidities import *
from mover_surgery import *
from mover_medications import *
from mover_lab import *
from mover_hemo import *
from CSV_WAVES_FEATURES_HPHC import (
    extract_art_features,
    extract_ecg_features,
    extract_ppg_features
)

# Execution control
RUN_COHORT_PREP = True
RUN_AKI_CLASSIFICATION = True
RUN_COMORBIDITY = False
RUN_SURGERY = False
RUN_MEDICATIONS = False
RUN_LABORATORY = False
RUN_HEMO = False
RUN_WAVEFORM_EXPLORE = False
RUN_WAVEFORM = False
RUN_HEMO_NUM_FEATURES = False
RUN_HEMO_CONSOLIDATION = False
RUN_HEMO_SUMMARY = False

# Proposed to change AKI stage 1 criteria increase of creatinine >= 0.3 within 48 hours from post-op to 
ABSOLUTE_SCR_MODE = 'postop_rolling_48h'


# ============================================================
# Characteristics columns definitions
# ============================================================

CHARACTERISTICS_COLUMNS = [
    'id', 'feature_name', 'full_name', 'category', 'domain',
    'data_type', 'unit', 'cohort', 'n_total', 'n',
    'missing', 'missing_rate', 'mean', 'sd', 'median',
    'q1', 'q3', 'minimum', 'maximum', 'count',
    'percentage', 'statistical_test', 'p_value'
]


# ============================================================
# Helper functions
# ============================================================

def load_unit_conversions(yaml_path):
    """Load some pre-defined unit conversions into a table.

    Keyword arguments:
    unit_conversions -- 
    """
    with open(YAML_UNIT_CONVERSIONS, "r") as f:
        unit_conversions = yaml.safe_load(f)

    return unit_conversions


# Convert height from feet and inches to meter
def convert_height_to_m(height_str, unit_conversions):
    """Convert height from feet and inches to metres."""
    if pd.isna(height_str) or not str(height_str).strip():
        return None

    try:
        feet, inches = str(height_str).replace('"', '').split("'")

        feet = int(feet.strip())
        inches = int(inches.strip())

        if not 0 <= inches < 12:
            return None

        # Retrieve conversion factor from YAML
        factor = unit_conversions["FT"]["M"]

        # Convert height to metres
        return round((feet + inches / 12) * factor, 2)

    except (ValueError, TypeError):
        return None


# Convert weight from OZ to kilograms
def convert_weight_to_kg(weight_str, unit_conversions):
    """Convert weight from ounces to kilograms."""

    if pd.isna(weight_str) or not str(weight_str).strip():
        return None

    try:
        weight = float(str(weight_str).strip())

        # Retrieve conversion factor from YAML
        factor = unit_conversions["OZ"]["KG"]

        # Convert weight to kilograms
        return round(weight * factor, 2)

    except (ValueError, TypeError):
        return None
    

# Compute BMI using weight in kg and height in metres
def compute_BMI(weight_kg, height_m):
    """Calculate BMI using weight in kg and height in metres."""

    # Compute BMI for the entire pandas Series
    bmi = weight_kg / (height_m ** 2)

    # Replace invalid values with NaN
    bmi = bmi.where(
        (weight_kg > 0) & (height_m > 0)
    )

    return bmi.round(2)


# Convert Float to Integer  
def convert_to_int(df, column):
    if (df[column].dropna() % 1 == 0).all():
        return df[column].astype('Int64')
    return df[column]


# Convert sex to binary representation
def convert_sex_to_binary(sex):
    """Encode Female as 0 and Male as 1."""

    sex = sex.astype("string").str.strip().str.lower()

    mapping = {
        "female": 0,
        "male": 1
    }

    if (sex.notna() & ~sex.isin(mapping)).any():
        raise ValueError("Unexpected SEX categories")

    return sex.map(mapping).astype("Int8")



# ==============================================================
# Processing
# Load information csv file for tabular data exploration
#==============================================================
df = pd.read_csv(CSV_M_INFORMATION)
#print("Before Exclusion criteria")
#patient_stats(df)


if RUN_COHORT_PREP:
    ##########################
    ##  Exclusion criteria  ##
    ##########################
    # 0. Identify LOG_ID associated with multiple patients
    conflicting_log_ids = (df.groupby('LOG_ID')['MRN'].nunique())

    conflicting_log_ids = conflicting_log_ids[conflicting_log_ids > 1].index

    print(f"\nConflicting LOG_ID: {len(conflicting_log_ids):,}")

    # Exclude all records associated with conflicting LOG_ID
    df = df[
        ~df['LOG_ID'].isin(conflicting_log_ids)
    ].copy()

    print("\nAfter conflicting LOG_ID exclusion:")
    patient_stats(df)

    # 1. Exclude patients younger than 18
    df = df[df['BIRTH_DATE'] >= 18].copy()

    print("\nAfter age exclusion:")
    patient_stats(df)

    # Convert operating room and anesthesia timestamps
    datetime_cols = [
        'IN_OR_DTTM',
        'OUT_OR_DTTM',
        'AN_START_DATETIME',
        'AN_STOP_DATETIME'
    ]

    for col in datetime_cols:
        df[col] = pd.to_datetime(
            df[col],
            format='%m/%d/%y %H:%M',
            errors='coerce'
        )

    # 2. Exclude invalid operating room records
    df = df[
        df['IN_OR_DTTM'].notna() &
        df['OUT_OR_DTTM'].notna() &
        (df['OUT_OR_DTTM'] > df['IN_OR_DTTM'])
    ].copy()

    print("\nAfter surgery duration exclusion:")
    patient_stats(df)


    # 3. Exclude invalid anesthesia records
    df = df[
        df['AN_START_DATETIME'].notna() &
        df['AN_STOP_DATETIME'].notna() &
        (df['AN_STOP_DATETIME'] > df['AN_START_DATETIME'])
    ].copy()

    print("\nAfter anesthesia duration exclusion:")
    patient_stats(df)

    ##########################
    ##  Print Stats         ##     
    ##########################

    # Weight, Height conversion and BMI computation
    # Reformat weight and height to metric units
    df_formatted = df.copy()

    unit_conversions = load_unit_conversions(YAML_UNIT_CONVERSIONS)
    df_formatted["SEX"] = convert_sex_to_binary(df_formatted["SEX"])
    df_formatted["HEIGHT"] = df["HEIGHT"].apply(convert_height_to_m, unit_conversions=unit_conversions)
    df_formatted["WEIGHT"] = df["WEIGHT"].apply(convert_weight_to_kg,unit_conversions=unit_conversions)
    df_formatted["BMI"] = compute_BMI(df_formatted["WEIGHT"], df_formatted["HEIGHT"])

    ################################
    ##  Length of Stay (LOS).     ##
    ################################

    # Convert LOS (Lenght Of Stay), ASA_RATING_C to integer.
    for col in ['LOS', 'ASA_RATING_C']:
        df_formatted[col] = convert_to_int(df, col)


    ################################
    ##      Mortality           ##
    ################################
    df_formatted['MORTALITY'] = np.where(
        df_formatted['DISCH_DISP_C'].isna(),
        pd.NA,
        (df_formatted['DISCH_DISP_C'] == 3).astype(int)
    )

    df_formatted['MORTALITY'] = df_formatted['MORTALITY'].astype('Int64')
    
    print("\nMortality distribution:")
    print(df_formatted.drop_duplicates('LOG_ID')['MORTALITY'].value_counts(dropna=False))

    print("\nAfter mortality integration:")
    patient_stats(df_formatted, datetime_format='%Y-%m-%d %H:%M:%S')

    ################################
    ##      Surgery per patient   ##
    ################################
    # Count unique surgical records for each patient
    df_formatted['SURGERIES_PER_PATIENT'] = (
        df_formatted.groupby('MRN')['LOG_ID'].transform('nunique')
    )

    # Categorise surgeries per patient
    df_formatted['SURGERIES_PER_PATIENT_CATEGORY'] = (
        df_formatted['SURGERIES_PER_PATIENT']
        .clip(upper=4)
        .astype('string')
        .replace({'4': '>=4'})
    )

    series = df_formatted['SURGERIES_PER_PATIENT_CATEGORY']

    #print(series.map(repr).value_counts())

    ################################
    ## Surgery duration
    ################################
    # Convert timestamps to datetime
    for col in ['IN_OR_DTTM', 'OUT_OR_DTTM']:
        df_formatted[col] = pd.to_datetime(
            df_formatted[col],
            format='%m/%d/%y %H:%M',
            errors='coerce'
        )

    # Calculate duration in minutes
    df_formatted['SURGERY_DURATION'] = (
        df_formatted['OUT_OR_DTTM'] -
        df_formatted['IN_OR_DTTM']
    ).dt.total_seconds().div(60).round(2)

    # Remove negative durations
    df_formatted.loc[
        df_formatted['SURGERY_DURATION'] < 0,
        'SURGERY_DURATION'
    ] = pd.NA

    #print(df_formatted[['IN_OR_DTTM', 'OUT_OR_DTTM', 'SURGERY_DURATION']].head())
    #print(df_formatted['SURGERY_DURATION'].describe())
    #print("Missing:", df_formatted['SURGERY_DURATION'].isna().sum())

    ################################
    ## Anesthesia duration
    ################################

    # Calculate anesthesia duration in minutes
    df_formatted['ANESTHESIA_DURATION'] = (
        df_formatted['AN_STOP_DATETIME'] -
        df_formatted['AN_START_DATETIME']
    ).dt.total_seconds().div(60).round(2)


    # Validate the results
    #print(df_formatted['ANESTHESIA_DURATION'].describe())
    #print("Missing:", df_formatted['ANESTHESIA_DURATION'].isna().sum())
    #print("\n")


if RUN_AKI_CLASSIFICATION:
    ################################
    ## Load laboratory data
    ################################
    cache_path = os.path.join(CACHE_PATH, 'patient_labs.parquet')
    os.makedirs(CACHE_PATH, exist_ok=True)

    if os.path.exists(cache_path):
        print("Loading patient labs from Parquet...")
        df_crea = pd.read_parquet(cache_path)
    else:
        print("Loading patient labs from CSV...")

        chunks = []

        for chunk in tqdm(
            pd.read_csv(CSV_M_LABS, chunksize=100_000),
            desc="Loading patient labs",
            unit="chunk"
        ):
            chunks.append(chunk)

        df_crea = pd.concat(chunks, ignore_index=True)

        df_crea.columns = (
            df_crea.columns
            .str.strip()
            .str.upper()
            .str.replace(' ', '_')
        )

        df_crea.to_parquet(cache_path, index=False)

    print(f"Total laboratory records: {len(df_crea):,}")


    ################################
    ## Creatinine and AKI outcomes
    ################################

    df_formatted, aki_details = compute_aki_flags(
        df_formatted,
        df_crea,
        absolute_scr_mode=ABSOLUTE_SCR_MODE, #option 1: postop_rolling_48h, option 2: in_op_fixed_48h
        force_recompute=True
    )

    print(aki_details.keys())   

    # 4. Exclude admissions without PO-AKI eligibility
    df_formatted = df_formatted[
        df_formatted['po_aki_eligible'] == 1
    ].copy()

    print("\nAfter AKI eligibility exclusion:")
    patient_stats(df_formatted)


    print("\nCreatinine validation:")
    print(aki_details['creatinine_validation'])

    print("\nAKI outcome summary:")
    print(
        aki_details['surgery_outcomes'][
            ['po_aki', 'spo_aki', 'po_akd', 'denovo_akd']
        ].sum()
    )

    eligibility = aki_details['eligibility']

    for label, subset in [
        ('With baseline', eligibility),
        ('PO-AKI eligible', eligibility[eligibility['po_aki_eligible'] == 1]),
        ('PO-AKD eligible', eligibility[eligibility['po_akd_eligible'] == 1])
    ]:
        print(
            f"{label}: "
            f"{subset['MRN'].nunique():,} patients, "
            f"{subset['LOG_ID'].nunique():,} admissions"
        )


    ################################
    ## Load AKI intermediate results
    ################################

    baselines = aki_details['baselines']
    eligibility = aki_details['eligibility']
    outcomes = aki_details['surgery_outcomes']
    baseline_dynamic = aki_details['baseline_dynamic']

    print(f"Baselines: {len(baselines):,}")
    print(f"Eligibility: {len(eligibility):,}")
    print(f"Outcomes: {len(outcomes):,}")
    print(f"Dynamic baselines: {len(baseline_dynamic):,}")

    ################################
    ## Creatinine baseline validation
    ################################

    print("\nBaseline distribution:")
    print(baselines['baseline_source'].value_counts())

    print("\nBaseline creatinine distribution:")
    print(baselines['baseline_creatinine'].describe())

    print("\nFirst 10 baselines:")
    print(baselines.head(10).to_string(index=False))

    print("\nMissing baseline values:")
    print(baselines.isna().sum())

    print("\nDuplicate LOG_ID:")
    print(baselines['LOG_ID'].duplicated().sum())


    #########################################
    ## Generate the outcome summary table. ##
    #########################################

    # AKI/AKD outcome summary for the final cohort
    outcomes = ['po_aki', 'spo_aki', 'po_akd', 'denovo_akd']

    n_surgeries = df_formatted['LOG_ID'].nunique()
    n_patients = df_formatted['MRN'].nunique()

    summary = []

    for outcome in outcomes:
        cases = df_formatted[df_formatted[outcome] == 1]

        surgeries = cases['LOG_ID'].nunique()
        patients = cases['MRN'].nunique()

        summary.append({
            'Outcome': outcome.upper(),
            'Surgeries, n (%)': f'{surgeries:,} ({surgeries / n_surgeries * 100:.2f})',
            'Patients, n (%)': f'{patients:,} ({patients / n_patients * 100:.2f})'
        })

    df_aki_summary = pd.DataFrame(summary)

    print(df_aki_summary.to_string(index=False))

    #########################################
    ## Export MOVER study population cohort
    #########################################

    df_formatted.to_parquet(PARQUET_M_COHORT, index=False)
    df_formatted.to_csv(CSV_M_COHORT, index=False)

    print("\nMOVER study population cohort exported:")
    print(f"File: {PARQUET_M_COHORT}")
    print(f"Total records: {len(df_formatted):,}")
    print(f"Unique patients: {df_formatted['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_formatted['LOG_ID'].nunique():,}")
    print(f"Total columns: {df_formatted.shape[1]}")


if RUN_COMORBIDITY:

    ################################
    ## Load MOVER study population
    ################################

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    print("\nMOVER study population:")
    print(f"Unique patients: {df_cohort['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_cohort['LOG_ID'].nunique():,}")

    # Extract unique MRNs
    cohort_mrns = df_cohort["MRN"].dropna().unique()

    ################################
    ## Load patient coding data
    ################################

    # Load patient coding data
    df_coding = pd.read_csv(
        CSV_M_CODING,
        dtype=str,
        usecols=[
            "MRN",
            "REF_BILL_CODE_SET_NAME",
            "REF_BILL_CODE"
        ]
    )

    # Restrict coding records to the study population
    df_coding = df_coding[df_coding["MRN"].isin(cohort_mrns)].copy()

    ################################
    ## Extract comorbidities
    ################################  

    df_comorbidities = extract_comorbidities(df_cohort, df_coding)
    df_comorbidity_summary = summarise_comorbidities(df_comorbidities)

    print("\nComorbidity DataFrame:")
    print(df_comorbidities.head())

    print("\nComorbidity prevalence:")
    print(df_comorbidity_summary.to_string(index=False))


    ################################
    ## Export comorbidity predictors
    ################################

    df_comorbidity_features = (
        df_cohort[["MRN", "LOG_ID"]]
        .drop_duplicates()
        .merge(
            df_comorbidities,
            on="MRN",
            how="left",
            validate="many_to_one"
        )
    )

    # Export predictor datasets
    df_comorbidity_features.to_parquet(PARQUET_M_COMORBIDITIES, index=False)
    df_comorbidity_features.to_csv(CSV_M_COMORBIDITIES, index=False)

    # Validate exported predictors
    print("\nComorbidity predictor dataset:")
    print(f"Total records: {len(df_comorbidity_features):,}")
    print(f"Unique patients: {df_comorbidity_features['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_comorbidity_features['LOG_ID'].nunique():,}")
    print(f"Total predictors: {df_comorbidity_features.shape[1] - 2}")
    print(f"Duplicate LOG_ID: {df_comorbidity_features['LOG_ID'].duplicated().sum()}")

    print(df_comorbidity_features.head())


if RUN_SURGERY:
    ###############################################################################
    # Surgical procedure categorisation
    ###############################################################################

    # Load existing classified cohort
    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    # Load surgical category definitions
    surgery_defs = load_surgery_definitions()

    # Load surgical procedure information
    df_surgery = pd.read_csv(
        CSV_M_INFORMATION,
        usecols=["LOG_ID", "MRN", "PRIMARY_PROCEDURE_NM"],
        dtype={"LOG_ID": str, "MRN": str}
    )

    # Restrict to eligible surgical encounters
    df_surgery = df_surgery[
        df_surgery["LOG_ID"].isin(df_cohort["LOG_ID"])
    ].copy()

    # Classify surgery
    df_surgery["SURGICAL_CATEGORY"] = (
        df_surgery["PRIMARY_PROCEDURE_NM"].apply(
            lambda surgery: classify_surgical_category(
                surgery, surgery_defs
            )
        )
    )

    # Preliminary validation
    print(f"Unique patients: {df_surgery['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_surgery['LOG_ID'].nunique():,}")
    print(f"Total records: {len(df_surgery):,}")

    print(df_surgery["SURGICAL_CATEGORY"].value_counts(dropna=False))

    ################################
    ## Export surgical predictors
    ################################

    # Map full category names to standard feature names
    category_map = {
        category["full_name"]: f"surgery_{category['name']}"
        for category in surgery_defs["surgical_categories"]
    }

    category_map["Other / Uncategorized"] = "surgery_other"

    # Retain surgical admission identifiers
    df_surgery_features = df_surgery[
        ["MRN", "LOG_ID", "SURGICAL_CATEGORY"]
    ].drop_duplicates().copy()

    # Validate unique surgical admissions
    assert df_surgery_features["LOG_ID"].is_unique, \
        "Conflicting surgical categories for LOG_ID"

    # One hot encoding based on YAML definitions
    for category, feature_name in category_map.items():
        df_surgery_features[feature_name] = (
            df_surgery_features["SURGICAL_CATEGORY"]
            .eq(category)
            .astype("Int8")
        )

        # Preserve missing surgical categories
        df_surgery_features.loc[
            df_surgery_features["SURGICAL_CATEGORY"].isna(),
            feature_name
        ] = pd.NA

    # Remove original categorical column
    df_surgery_features.drop(
        columns=["SURGICAL_CATEGORY"],
        inplace=True
    )

    # Align with the study cohort
    df_surgery_features = (
        df_cohort[["MRN", "LOG_ID"]]
        .drop_duplicates()
        .merge(
            df_surgery_features,
            on=["MRN", "LOG_ID"],
            how="left",
            validate="one_to_one"
        )
    )


    ################################
    # Previous surgical history
    ################################

    df_prior_surgeries = extract_prior_surgeries()

    df_surgery_features = df_surgery_features.merge(
        df_prior_surgeries,
        on=["MRN", "LOG_ID"],
        how="left",
        validate="one_to_one"
    )

    print("\nSurgical feature DataFrame:")
    print(
        df_surgery_features.head()
        .to_string(index=False)
    )

    print(f"\nShape: {df_surgery_features.shape}")

    print("\nPrevious surgery count distribution:")

    print(
        df_surgery_features["n_prev_surgeries"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    # Export predictor datasets
    df_surgery_features.to_parquet(PARQUET_M_SURGERY, index=False)
    df_surgery_features.to_csv(CSV_M_SURGERY, index=False)

    # Validate exported predictors
    print("\nSurgical predictor dataset:")
    print(f"Total records: {len(df_surgery_features):,}")
    print(f"Unique patients: {df_surgery_features['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_surgery_features['LOG_ID'].nunique():,}")
    print(f"Total predictors: {df_surgery_features.shape[1] - 2}")
    print(f"Duplicate LOG_ID: {df_surgery_features['LOG_ID'].duplicated().sum()}")

    print("\nMissing values:")
    print(df_surgery_features.isna().sum())

    print(df_surgery_features.head())

# =============================================================================
# Medication extraction and categorisation
# =============================================================================

if RUN_MEDICATIONS:

    # Load existing study cohort
    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    # Load medication source
    df_medications = pd.read_csv(CSV_M_MEDICATIONS, low_memory=False)

    # Extract and classify medications
    df_medications_classified = (
        classify_medications(
            df_cohort,
            df_medications
        )
    )

    # Summarise medication distributions
    medication_summary = (
        df_medications_classified
        .groupby("medication_class")
        .agg(
            n_records=("LOG_ID", "size"),
            n_surgeries=("LOG_ID", "nunique"),
            n_patients=("MRN", "nunique")
        )
        .sort_values("n_surgeries", ascending=False)
    )

    print(medication_summary)
    ################################
    ## Export temporal medication records
    ################################

    #df_medications_classified.to_parquet(PARQUET_M_MEDICATIONS_TEMPORAL, index=False)

    ################################
    ## Compile binary medication predictors
    ################################

    medication_definitions = load_medication_definitions()

    # Retain surgical admission identifiers
    df_medication_features = (
        df_cohort[["MRN", "LOG_ID"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Generate binary indicators for each medication class
    for category in medication_definitions:

        category_name = category["name"]

        matched_log_ids = df_medications_classified.loc[
            df_medications_classified["medication_class"]
            == category_name,
            "LOG_ID"
        ].unique()

        df_medication_features[category_name] = (
            df_medication_features["LOG_ID"]
            .isin(matched_log_ids)
            .astype("Int8")
        )

    ################################
    ## Export medication predictors
    ################################

    df_medication_features.to_parquet(PARQUET_M_MEDICATIONS_FEATURES, index=False)
    df_medication_features.to_csv(CSV_M_MEDICATIONS_FEATURES, index=False)

    ################################
    ## Validate medication predictors
    ################################

    print("\nMedication predictor dataset:")

    print(f"Total records: {len(df_medication_features):,}")
    print(f"Unique patients: {df_medication_features['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_medication_features['LOG_ID'].nunique():,}")
    print(f"Total predictors: {df_medication_features.shape[1] - 2}")
    print(f"Duplicate LOG_ID: {df_medication_features['LOG_ID'].duplicated().sum()}")

    print("\nMissing values:")
    print(df_medication_features.isna().sum())

    print("\nMedication predictor distribution:")
    print(df_medication_features.drop(columns=["MRN", "LOG_ID"]).sum())

    print(df_medication_features.head())

    #print("\nAvailable medication record columns:")
    #print(df_medications_classified.columns.tolist())


if RUN_LABORATORY:

    # Load study population
    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    # Load cached laboratory records
    df_labs = pd.read_parquet(PARQUET_M_LABS)

    print(f"Total laboratory records: {len(df_labs):,}")

    #df_lab_units = inspect_lab_units(df_labs)
    #print("\nLaboratory measurement units:")
    #print(df_lab_units.to_string(index=False))


    ################################
    # Extract laboratory predictors
    ################################

    df_lab_features = extract_lab_features(
        df_cohort,
        df_labs,
        preop_days=30,
        postop_days=30
    )

    print("\nLaboratory feature DataFrame:")
    print(df_lab_features.head().to_string(index=False))

    print("\nLaboratory feature validation:")
    print(f"Shape: {df_lab_features.shape}")
    print(f"Unique patients: {df_lab_features['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_lab_features['LOG_ID'].nunique():,}")
    print(f"Duplicated LOG_IDs: {df_lab_features['LOG_ID'].duplicated().sum()}")

    print("\nLaboratory feature missingness (%):")
    print(
        df_lab_features
        .drop(columns=["MRN", "LOG_ID"])
        .isna()
        .mean()
        .mul(100)
        .round(2)
        .to_string()
    )

    df_lab_features.to_parquet(PARQUET_M_LAB_FEATURES, index=False)

    df_lab_features.to_csv(CSV_M_LAB_FEATURES, index=False)


    ################################
    ## Laboratory availability
    ################################

    df_lab_avai, df_lab_counts = analyse_lab_avai(
        df_cohort,
        df_labs,
        preop_days=30,
        postop_days=30
    )

    # Export results
    df_lab_avai.to_csv(CSV_M_LAB_AVAI, index=False)

    df_lab_counts.to_parquet(PARQUET_M_LAB_COUNTS, index=False)

    ################################
    ## Missing rate summary
    ################################

    df_missing_summary = (
        df_lab_avai.pivot(
            index="feature",
            columns="phase",
            values="missing_pct"
        )
        .reindex(
            columns=["preop", "intraop", "postop"]
        )
    )

    print("\nLaboratory missing rate (%):")
    print(df_missing_summary.to_string())

    print("\nLaboratory availability details:")
    print(df_lab_avai.to_string(index=False))



if RUN_HEMO:

    ################################
    ## Load study cohort
    ################################

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    print("\nAfter AKI eligibility exclusion:")
    patient_stats(df_cohort)

    ################################
    ## Haemodynamic extraction
    ################################

    if not os.path.exists(PARQUET_M_HEMO):

        extract_hemo(
            df_cohort,
            chunksize=500_000
        )

    ################################
    ## Haemodynamic duplicate removal
    ################################

    if not os.path.exists(PARQUET_M_HEMO_DUP):

        filter_hemo_duplicates(
            n_partitions=128,
            batch_size=500_000
        )

    ################################
    ## Haemodynamic measurement parsing
    ################################

    if (
        os.path.exists(PARQUET_M_HEMO_PARSED)
        and os.path.exists(CSV_M_HEMO_VALIDATION)
    ):

        df_hemo_validation = pd.read_csv(
            CSV_M_HEMO_VALIDATION
        )

    else:

        df_hemo_validation, df_hemo_units = parse_hemo(
            features_path=YAML_FEATURES,
            batch_size=500_000
        )

    ################################
    ## Perioperative timestamp alignment
    ################################

    if (
        os.path.exists(PARQUET_M_HEMO_ALIGNED)
        and os.path.exists(CSV_M_HEMO_AVAI)
        and os.path.exists(PARQUET_M_HEMO_COUNTS)
    ):

        df_hemo_avai = pd.read_csv(CSV_M_HEMO_AVAI)

        df_hemo_counts = pd.read_parquet(
            PARQUET_M_HEMO_COUNTS
        )

    else:

        df_hemo_avai, df_hemo_counts = align_hemo(
            df_cohort,
            preop_days=7,
            postop_days=7,
            batch_size=500_000
        )

    ################################
    ## Missing rate summary
    ################################

    print("\nHaemodynamic missing rate (%):")

    print(
        df_hemo_avai.pivot(
            index="feature",
            columns="phase",
            values="missing_pct"
        ).reindex(
            columns=["preop", "intraop", "postop"]
        ).to_string()
    )

    ################################
    ## Patient statistics after alignment
    ################################

    df_hemo_aligned_cohort = df_cohort.merge(
        df_hemo_counts[["MRN", "LOG_ID"]]
        .drop_duplicates(),
        on=["MRN", "LOG_ID"],
        how="inner"
    )

    print("\nPatient statistics after perioperative alignment:")
    patient_stats(df_hemo_aligned_cohort)

    ################################
    ## Sampling interval analysis
    ################################

    if os.path.exists(CSV_M_HEMO_INTERVALS):

        df_hemo_intervals = pd.read_csv(
            CSV_M_HEMO_INTERVALS
        )

    else:

        df_hemo_intervals = analyse_hemo_intervals()

        df_hemo_intervals.to_csv(
            CSV_M_HEMO_INTERVALS,
            index=False
        )

    print("\nMedian sampling intervals (minutes):")

    print(
        df_hemo_intervals.pivot(
            index="feature",
            columns="phase",
            values="median"
        ).reindex(
            columns=["preop", "intraop", "postop"]
        ).to_string()
    )


'''
if RUN_WAVEFORM:

    ################################
    ## Load study cohort
    ################################

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    print("\nAfter AKI eligibility exclusion:")
    patient_stats(df_cohort)

    ################################
    ## Waveform identifier mapping
    ################################

    df_mapping = pd.read_csv(
        CSV_M_ID_MAPPING,
        dtype=str
    )

    mapping_cols = ["MRN", "LOG_ID", "PAT_ID"]

    df_mapping = (
        df_mapping[mapping_cols]
        .dropna()
        .drop_duplicates()
    )

    df_cohort[mapping_cols[:2]] = (
        df_cohort[mapping_cols[:2]].astype(str)
    )

    ################################
    ## Identify available waveforms
    ################################

    waveform_ids = set()

    for i, directory in enumerate(WAVEFORM_DIRS_M):

        for path in tqdm(
            Path(directory).rglob("*.xml.gz"),
            desc=f"Scanning waveform directory {i+1}",
            unit="file"
        ):

            waveform_ids.add(path.name[:16])

    print(
        f"\nUnique waveform PAT_ID: "
        f"{len(waveform_ids):,}"
    )

    print(
        f"Matching PAT_ID in mapping table: "
        f"{df_mapping.loc[df_mapping['PAT_ID'].isin(waveform_ids), 'PAT_ID'].nunique():,}"
    )

    ################################
    ## Link waveforms to study cohort
    ################################

    df_waveform_mapping = df_mapping[
        df_mapping["PAT_ID"].isin(waveform_ids)
    ]

    df_waveform_cohort = df_cohort.merge(
        df_waveform_mapping,
        on=["MRN", "LOG_ID"],
        how="inner"
    )

    print("\nStudy cohort with potential waveform data:")
    patient_stats(df_waveform_cohort)

    ################################
    ## Waveform availability
    ################################

    patient_coverage = (
        df_waveform_cohort["MRN"].nunique()
        / df_cohort["MRN"].nunique() * 100
    )

    admission_coverage = (
        df_waveform_cohort["LOG_ID"].nunique()
        / df_cohort["LOG_ID"].nunique() * 100
    )

    print(f"\nPatient coverage: {patient_coverage:.2f}%")
    print(f"Admission coverage: {admission_coverage:.2f}%")

    print(
        f"Duplicate LOG_ID: "
        f"{df_waveform_cohort['LOG_ID'].duplicated().sum():,}"
    )

    ################################
    ## Validate waveform ID mapping
    ################################

    df_mapping_duplicates = df_waveform_cohort[
        df_waveform_cohort["LOG_ID"].duplicated(keep=False)
    ][["MRN", "LOG_ID", "PAT_ID"]].sort_values(
        ["LOG_ID", "PAT_ID"]
    )

    print("\nDuplicate waveform mapping:")

    print(df_mapping_duplicates.head(20).to_string(index=False))

    print("\nNumber of affected LOG_ID:")
    print(df_mapping_duplicates["LOG_ID"].nunique())

    print("\nUnique PAT_ID per affected LOG_ID:")

    print(
        df_mapping_duplicates.groupby("LOG_ID")["PAT_ID"]
        .nunique()
        .value_counts()
        .sort_index()
    )

    print("\nUnique MRN per affected LOG_ID:")

    print(
        df_mapping_duplicates.groupby("LOG_ID")["MRN"]
        .nunique()
        .value_counts()
        .sort_index()
    )

    print("\nDuplicate LOG_ID before waveform mapping:")
    print(df_cohort["LOG_ID"].duplicated().sum())

    print("\nExact duplicate cohort rows:")
    print(df_cohort.duplicated().sum())

    print("\nDuplicate mapping keys:")
    print(
        df_mapping.duplicated(
            subset=["MRN", "LOG_ID"]
        ).sum()
    )


    df_waveform_cohort_ids = (
        df_waveform_cohort[
            ["MRN", "LOG_ID", "PAT_ID"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    print("\nValidated waveform cohort mapping:")

    print(f"Total rows: {len(df_waveform_cohort_ids):,}")

    print(
        f"Number of patients: "
        f"{df_waveform_cohort_ids['MRN'].nunique():,}"
    )

    print(
        f"Number of admissions: "
        f"{df_waveform_cohort_ids['LOG_ID'].nunique():,}"
    )

    print(
        f"Number of waveform PAT_ID: "
        f"{df_waveform_cohort_ids['PAT_ID'].nunique():,}"
    )

    print(
        f"Duplicate LOG_ID: "
        f"{df_waveform_cohort_ids['LOG_ID'].duplicated().sum():,}"
    )

    assert df_waveform_cohort_ids["LOG_ID"].is_unique

    df_waveform_cohort_ids.to_parquet(PARQUET_M_WAVEFORM_MAPPING, index=False)
    df_waveform_cohort_ids.to_csv(CSV_M_WAVEFORM_MAPPING, index=False)
'''


if RUN_WAVEFORM_EXPLORE:

    ################################
    ## Load study cohort
    ################################

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    df_waveform_mapping = pd.read_parquet(
        PARQUET_M_WAVEFORM_MAPPING
    )

    ################################
    ## Retrieve surgical timestamps
    ################################

    df_surgery_times = (
        df_cohort[
            ["MRN", "LOG_ID", "IN_OR_DTTM", "OUT_OR_DTTM"]
        ]
        .drop_duplicates()
    )

    df_waveform_cohort = df_waveform_mapping.merge(
        df_surgery_times,
        on=["MRN", "LOG_ID"],
        how="left"
    )

    print("\nWaveform cohort:")
    print(df_waveform_cohort.head())

    print(f"\nTotal rows: {len(df_waveform_cohort):,}")

    print("\nMissing values:")
    print(df_waveform_cohort.isna().sum())

    print("\nDuplicate LOG_ID:")
    print(df_waveform_cohort["LOG_ID"].duplicated().sum())

    print("\nColumn data types:")
    print(df_waveform_cohort.dtypes)

'''
if RUN_WAVEFORM:

    ################################
    ## Load study cohort
    ################################

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    df_waveform_mapping = pd.read_parquet(PARQUET_M_WAVEFORM_MAPPING)

    ################################
    ## Retrieve surgical timestamps
    ################################

    df_surgery_times = (
        df_cohort[
            ["MRN", "LOG_ID", "IN_OR_DTTM", "OUT_OR_DTTM"]
        ]
        .drop_duplicates()
    )

    df_waveform_cohort = df_waveform_mapping.merge(
        df_surgery_times,
        on=["MRN", "LOG_ID"],
        how="left"
    )

    print("\nWaveform cohort:")
    print(df_waveform_cohort.head())

    print(f"\nTotal rows: {len(df_waveform_cohort):,}")

    print("\nMissing values:")
    print(df_waveform_cohort.isna().sum())

    print("\nDuplicate LOG_ID:")
    print(df_waveform_cohort["LOG_ID"].duplicated().sum())

    print("\nColumn data types:")
    print(df_waveform_cohort.dtypes)

    ################################
    ## Waveform filename timestamps
    ################################

    waveform_files = {}

    cohort_pat_ids = set(df_waveform_cohort["PAT_ID"])

    for i, directory in enumerate(WAVEFORM_DIRS_M):

        for path in tqdm(
            Path(directory).rglob("*.xml.gz"),
            desc=f"Indexing waveform directory {i+1}",
            unit="file"
        ):

            if path.name[:16] in cohort_pat_ids:

                waveform_files.setdefault(
                    path.name, str(path)
                )

    df_waveform_files = pd.DataFrame({
        "filename": list(waveform_files.keys()),
        "filepath": list(waveform_files.values())
    })

    df_waveform_files["PAT_ID"] = (
        df_waveform_files["filename"].str[:16]
    )

    df_waveform_files["recording_type"] = (
        df_waveform_files["filename"].str[16:18]
    )

    df_waveform_files["waveform_start_utc"] = pd.to_datetime(
        df_waveform_files["filename"].str[19:-7],
        format="%Y-%m-%d-%H-%M-%S-%fZ",
        errors="coerce",
        utc=True
    )

    print("\nWaveform file inventory:")
    print(f"Total unique files: {len(df_waveform_files):,}")

    print("\nInvalid timestamps:")
    print(df_waveform_files["waveform_start_utc"].isna().sum())

    print("\nRecording types:")
    print(df_waveform_files["recording_type"].value_counts())

    print("\nSample waveform records:")
    print(df_waveform_files.head().to_string(index=False))


    ################################
    ## Waveform timestamp compatibility
    ################################

    df_waveform_alignment = df_waveform_cohort.merge(
        df_waveform_files,
        on="PAT_ID",
        how="inner"
    )

    utc_time = df_waveform_alignment["waveform_start_utc"]

    timestamp_scenarios = {
        "UTC": utc_time.dt.tz_localize(None),

        "UTC_minus_7h": (
            utc_time - pd.Timedelta(hours=7)
        ).dt.tz_localize(None),

        "UTC_minus_8h": (
            utc_time - pd.Timedelta(hours=8)
        ).dt.tz_localize(None),

        "Pacific_local": (
            utc_time.dt.tz_convert("America/Los_Angeles")
            .dt.tz_localize(None)
        )
    }

    results = []

    for scenario, start_time in timestamp_scenarios.items():

        # Provisional 30-minute archive duration
        end_time = start_time + pd.Timedelta(minutes=30)

        matched = df_waveform_alignment[
            (start_time < df_waveform_alignment["OUT_OR_DTTM"])
            &
            (end_time > df_waveform_alignment["IN_OR_DTTM"])
        ]

        n_admissions = matched["LOG_ID"].nunique()

        results.append({
            "scenario": scenario,
            "patients": matched["MRN"].nunique(),
            "admissions": n_admissions,
            "waveform_files": matched["filename"].nunique(),
            "coverage_pct": round(
                n_admissions / df_cohort["LOG_ID"].nunique() * 100,
                2
            )
        })

    df_timestamp_comparison = pd.DataFrame(results)

    print("\nWaveform timestamp compatibility:")
    print(df_timestamp_comparison.to_string(index=False))


    ################################
    ## Perioperative waveform alignment
    ################################

    df_waveform_alignment["waveform_start"] = (
        timestamp_scenarios["Pacific_local"]
    )

    df_waveform_alignment["waveform_end"] = (
        df_waveform_alignment["waveform_start_utc"]
        + pd.Timedelta(minutes=30)
    ).dt.tz_convert(
        "America/Los_Angeles"
    ).dt.tz_localize(None)

    df_waveform_aligned = df_waveform_alignment[
        (
            df_waveform_alignment["waveform_start"]
            < df_waveform_alignment["OUT_OR_DTTM"]
        )
        &
        (
            df_waveform_alignment["waveform_end"]
            > df_waveform_alignment["IN_OR_DTTM"]
        )
    ].copy()

    df_waveform_aligned.to_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS,
        index=False
    )

    print("\nAligned waveform inventory:")

    print(f"Total associations: {len(df_waveform_aligned):,}")
    print(f"Unique files: {df_waveform_aligned['filename'].nunique():,}")
    print(f"Unique patients: {df_waveform_aligned['MRN'].nunique():,}")
    print(f"Unique admissions: {df_waveform_aligned['LOG_ID'].nunique():,}")

    print("\nRecording types:")
    print(
        df_waveform_aligned.drop_duplicates("filename")
        ["recording_type"].value_counts()
    )

    print("\nAligned waveform inventory saved.")
'''

'''
if RUN_WAVEFORM:

    df = pd.read_parquet(
        PARQUET_M_WAVE_FEATURES
    )

    print(f"\nTotal procedures: {len(df):,}")

    ################################
    ## Valid waveform coverage
    ################################

    for signal in ["ABP", "ECG", "PPG"]:

        coverage = df[f"{signal}_coverage_pct"]
        available = coverage > 0

        print(f"\n{signal} waveform coverage")

        print(
            f"Procedures with valid signal: "
            f"{available.sum():,} "
            f"({available.mean() * 100:.2f}%)"
        )

        print(
            f"Procedures without valid signal: "
            f"{(~available).sum():,}"
        )

        print("\nCoverage among available procedures (%):")

        print(
            coverage[available].describe(
                percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
            ).round(2)
        )

        for threshold in [5, 10, 25, 50, 75, 90]:

            count = (coverage >= threshold).sum()

            print(
                f"Coverage >= {threshold:2d}%: "
                f"{count:,} procedures "
                f"({count / len(df) * 100:.2f}%)"
            )

    ################################
    ## Combined feature availability
    ################################

    availability = pd.DataFrame({
        "ABP": df["MAP_min"].notna(),
        "ECG": df["SDNN"].notna(),
        "PPG": df["PWAV"].notna()
    })

    print("\nCombined feature availability:")

    print(
        availability.value_counts()
        .rename("procedures")
        .reset_index()
        .to_string(index=False)
    )

    print(
        f"\nAt least one signal available: "
        f"{availability.any(axis=1).sum():,}"
    )

    print(
        f"All three signals available: "
        f"{availability.all(axis=1).sum():,}"
    )

    ################################
    ## Failed procedures
    ################################

    if os.path.exists(CSV_M_WAVE_FEATURE_ERRORS):

        df_errors = pd.read_csv(
            CSV_M_WAVE_FEATURE_ERRORS
        )

        print("\nFailed procedures:")

        print(df_errors.to_string(index=False))

    ################################
    ## Availability by recording type
    ################################

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)

    df_recording = (
        df_aligned
        .groupby("LOG_ID")["recording_type"]
        .agg(lambda x: "+".join(sorted(set(x.dropna()))))
        .reset_index()
    )

    df_comparison = df.merge(
        df_recording,
        on="LOG_ID",
        how="left",
        validate="one_to_one"
    )

    df_comparison["ABP_available"] = (df_comparison["MAP_min"].notna())

    df_comparison["ECG_available"] = (df_comparison["SDNN"].notna())

    df_comparison["PPG_available"] = (df_comparison["PWAV"].notna())

    df_comparison["any_available"] = (
        df_comparison[
            [
                "ABP_available",
                "ECG_available",
                "PPG_available"
            ]
        ].any(axis=1)
    )

    summary = df_comparison.groupby(
        "recording_type"
    ).agg(
        procedures=("LOG_ID", "size"),
        ABP=("ABP_available", "sum"),
        ECG=("ECG_available", "sum"),
        PPG=("PPG_available", "sum"),
        Any=("any_available", "sum")
    )

    for signal in ["ABP", "ECG", "PPG", "Any"]:

        summary[f"{signal}_pct"] = (
            summary[signal]
            / summary["procedures"] * 100
        ).round(2)

    print("\nFeature availability by recording type:")
    print(summary.to_string())
'''

if RUN_WAVEFORM:

    df_waveform_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_wave_features = extract_waveform_features(
        df_waveform_aligned,
        checkpoint_every=100
    )



###############################################################################
# Numerical haemodynamic feature extraction
###############################################################################

if RUN_HEMO_NUM_FEATURES:

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)

    df_hemo_features = extract_hemo_periop_features(df_cohort)

    print("\nNumerical haemodynamic feature DataFrame:")
    print(df_hemo_features.head().to_string(index=False))

    print(f"\nShape: {df_hemo_features.shape}")
    print(f"Patients: {df_hemo_features['MRN'].nunique():,}")
    print(f"Surgeries: {df_hemo_features['LOG_ID'].nunique():,}")

    print("\nFeature missingness (%):")

    print(
        df_hemo_features
        .drop(columns=["MRN", "LOG_ID"])
        .isna()
        .mean()
        .mul(100)
        .round(2)
        .to_string()
    )

    df_hemo_features.to_parquet(PARQUET_M_HEMO_PERIOP_FEATURES, index=False)
    df_hemo_features.to_csv(CSV_M_HEMO_PERIOP_FEATURES, index=False)



###################################################
##      Compile cohort characteristics           ##
####################################################
#df_cohort = compile_cohort_characteristics(df_formatted)

#print(df_cohort)

 
## Observe ABP waveform


# how many surgery are available for ABB waveform in pre-op, intra-op, post-op
# This information to determine 