import os, random, gzip
import pandas as pd
import numpy as np
import yaml
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import xml.etree.ElementTree as ET

from collections import defaultdict
from tqdm import tqdm
from datetime import datetime, timedelta
from pathlib import Path
from tqdm.auto import tqdm

from config import *
from cohort_stats import *
from waveform_decode import process_waveform_file
from patient_stats import patient_stats
from aki_creatinine import compute_aki_flags
from mover_comorbidities import *
from mover_surgery import *
from mover_medications import *


# Execution control
RUN_COHORT_PREP = True
RUN_AKI_CLASSIFICATION = True
RUN_COMORBIDITY = False
RUN_SURGERY = False
RUN_MEDICATIONS = False


# Proposed to change AKi stage 1 criteria increase of creatinine >= 0.3 within 48 hours from post-op to 
ABSOLUTE_SCR_MODE = 'postop_rolling_48h'

if ABSOLUTE_SCR_MODE == 'postop_rolling_48h':
    cohort_parquet = PARQUET_HPHC_COHORT_POSTOP_ROLLING_48H
    cohort_csv = CSV_HPHC_COHORT_POSTOP_ROLLING_48H

elif ABSOLUTE_SCR_MODE == 'in_op_fixed_48h':
    cohort_parquet = PARQUET_HPHC_COHORT_IN_OP_FIXED_48H
    cohort_csv = CSV_HPHC_COHORT_IN_OP_FIXED_48H

else:
    raise ValueError(f'Invalid mode: {ABSOLUTE_SCR_MODE}')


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


# Convert height from cm to meter
def convert_height_to_m(height_cm):
    """Convert height from centimetres to metres."""
    if pd.isna(height_cm):
        return None

    try:
        return round(float(height_cm) / 100, 2)

    except (ValueError, TypeError):
        return None


# Convert weight from string to integer
def convert_weight_to_kg(weight_str):
    """Convert weight from string to numeric kilograms."""

    if pd.isna(weight_str) or not str(weight_str).strip():
        return None

    try:
        return round(float(str(weight_str).strip()), 2)

    except (ValueError, TypeError, OverflowError):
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


#  Convert Float to Integer  
def convert_to_int(df, column):
    if (df[column].dropna() % 1 == 0).all():
        return df[column].astype('Int64')
    return df[column]


# ==============================================================
# Processing
# Load information csv file for tabular data exploration
#==============================================================
# Load HPHC main dataframe
df = pd.read_csv(CSV_HPHC_MAIN, sep=';')

# Harmonise HPHC main column names
df = df.rename(columns=HPHC_MAIN_COLUMN_MAP, errors='raise')

# Load HPHC mortality dataframe
df_mort = pd.read_csv(CSV_HPHC_MORT, sep=',')

# Harmonise HPHC column names to MOVER
df_mort = df_mort.rename(columns=HPHC_MORT_COLUMN_MAP, errors='raise')

# Integrate the unique patient identifier
df = df.merge(
    df_mort[['LOG_ID', 'MRN']],
    on='LOG_ID',
    how='left',
    validate='many_to_one'
)

print("Before Exclusion criteria")
patient_stats(df, datetime_format='%Y-%m-%d %H:%M:%S')


if RUN_COHORT_PREP:
    ##########################
    ##  Exclusion criteria  ##
    ##########################
    # 0. Identify LOG_ID associated with multiple patients
    conflicting_log_ids = (df.groupby('LOG_ID')['MRN'].nunique())

    conflicting_log_ids = conflicting_log_ids[conflicting_log_ids > 1].index

    print(f"\nConflicting LOG_ID: {len(conflicting_log_ids):,}")

    # Exclude all records associated with conflicting LOG_ID
    df = df[~df['LOG_ID'].isin(conflicting_log_ids)].copy()

    print("\nAfter conflicting LOG_ID exclusion:")
    patient_stats(df, datetime_format='%Y-%m-%d %H:%M:%S')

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
            format='%Y-%m-%d %H:%M:%S',
            errors='coerce'
        )

    # 1. Exclude patients younger than 18
    df = df[df['BIRTH_DATE'] >= 18].copy()

    print("\nAfter age exclusion:")
    patient_stats(df, datetime_format='%Y-%m-%d %H:%M:%S')

    # 2. Exclude invalid operating room records
    # Convert operating room and anesthesia timestamps
    df = df[
        df['IN_OR_DTTM'].notna() &
        df['OUT_OR_DTTM'].notna() &
        (df['OUT_OR_DTTM'] > df['IN_OR_DTTM'])
    ].copy()

    print("\nAfter surgery duration exclusion:")
    patient_stats(df, datetime_format='%Y-%m-%d %H:%M:%S')

    # 3. Exclude invalid anesthesia records
    df = df[
        df['AN_START_DATETIME'].notna() &
        df['AN_STOP_DATETIME'].notna() &
        (df['AN_STOP_DATETIME'] > df['AN_START_DATETIME'])
    ].copy()

    print("\nAfter anesthesia duration exclusion:")
    patient_stats(df, datetime_format='%Y-%m-%d %H:%M:%S')

    ##########################
    ##  Print Stats         ##     
    ##########################

    # Weight, Height conversion and BMI computation
    # Reformat weight and height to metric units
    df_formatted = df.copy()

  #  unit_conversions = load_unit_conversions(YAML_UNIT_CONVERSIONS)
    df_formatted["HEIGHT"] = df["HEIGHT"].apply(convert_height_to_m)
    df_formatted["WEIGHT"] = df["WEIGHT"].apply(convert_weight_to_kg)
    df_formatted["BMI"] = compute_BMI(df_formatted["WEIGHT"], df_formatted["HEIGHT"])

   
    ################################
    ##  Length of Stay (LOS).     ##
    ################################
    # HPHC has no informatino of LOS

    ################################
    ##  ASA rating               ##
    ################################   
    df_formatted['ASA_RATING_C'] = convert_to_int(df_formatted, 'ASA_RATING_C')
    
    ################################
    ##      Mortality           ##
    ################################
    # Merge mortality into the formatted cohort
    df_formatted = df_formatted.merge(
        df_mort[['LOG_ID', 'MORTALITY']],
        on='LOG_ID',
        how='left',
        validate='many_to_one'
    )

    # Convert mortality to nullable integer
    df_formatted['MORTALITY'] = df_formatted['MORTALITY'].astype('Int64')
   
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
   
    ################################
    ## Surgery duration
    ################################
    # Calculate duration in minutes
    df_formatted['SURGERY_DURATION'] = (
        df_formatted['OUT_OR_DTTM'] -
        df_formatted['IN_OR_DTTM']
    ).dt.total_seconds().div(60).round(2)
   
    ################################
    ## Anesthesia duration
    ################################
    # Calculate duration in minutes
    df_formatted['ANESTHESIA_DURATION'] = (
        df_formatted['AN_STOP_DATETIME'] -
        df_formatted['AN_START_DATETIME']
    ).dt.total_seconds().div(60).round(2)

    duration_cols = ['SURGERY_DURATION', 'ANESTHESIA_DURATION']


if RUN_AKI_CLASSIFICATION:
    ################################
    ## Load laboratory data
    ################################
    cache_path = os.path.join(CACHE_PATH, 'hphc_patient_labs.parquet')
    os.makedirs(CACHE_PATH, exist_ok=True)

    if os.path.exists(cache_path):
        print("Loading HPHC patient labs from Parquet...")
        df_labs = pd.read_parquet(cache_path)

    else:
        print("Loading HPHC patient labs from CSV...")

        chunks = []

        for chunk in tqdm(
            pd.read_csv(CSV_HPHC_CREA, sep=',', chunksize=100_000),
            desc="Loading HPHC patient labs",
            unit="chunk"
        ):
            chunks.append(chunk)

        df_labs = pd.concat(chunks, ignore_index=True)

        # Harmonise HPHC laboratory column names
        df_labs = df_labs.rename(
            columns=HPHC_CREA_COLUMN_MAP,
            errors='raise'
        )

        df_labs.to_parquet(cache_path, index=False)

    print(f"Total laboratory records: {len(df_labs):,}")
    print(f"Unique patients: {df_labs['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_labs['LOG_ID'].nunique():,}")

    ################################
    ## Creatinine data harmonisation
    ################################

    with open(YAML_FEATURES, "r") as f:
        features = yaml.safe_load(f)

    crea_feat = next(
        feat for feat in features['laboratory']
        if feat['name'] == 'creatinine'
    )

    crea_unit = crea_feat['unit']
    crea_min, crea_max = crea_feat['norm_range']

    # Combine collection date and time
    df_labs['COLLECTION_DATETIME'] = pd.to_datetime(
        df_labs['COLLECTION_DATE'] + ' ' + df_labs['COLLECTION_TIME'],
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

    # Convert measurement values to numeric
    df_labs['OBSERVATION_VALUE'] = pd.to_numeric(
        df_labs['OBSERVATION_VALUE'],
        errors='coerce'
    )

    # Load unit conversion factors
    unit_conversions = load_unit_conversions(YAML_UNIT_CONVERSIONS)

    # Convert creatinine measurements to standard unit
    for unit in ['mikromol/L', 'µmol/L']:
        mask = df_labs['MEASUREMENT_UNITS'] == unit
        factor = unit_conversions[unit][crea_unit]

        df_labs.loc[mask, 'OBSERVATION_VALUE'] *= factor
        df_labs.loc[mask, 'MEASUREMENT_UNITS'] = crea_unit

    # Standardise laboratory name for AKI classification
    df_labs['LAB_NAME'] = 'Creatinine'

    print("\nCreatinine feature configuration:")
    print(f"Standard unit: {crea_unit}")
    print(f"Acceptable range: {crea_min} - {crea_max}")

    invalid_creatinine = df_labs[
        (df_labs['MEASUREMENT_UNITS'] == crea_unit) &
        (
            (df_labs['OBSERVATION_VALUE'] < crea_min) |
            (df_labs['OBSERVATION_VALUE'] > crea_max)
        )
    ]

    print(f"Records outside norm_range: {len(invalid_creatinine):,}")
    print(f"Affected patients: {invalid_creatinine['MRN'].nunique():,}")

    
    ################################
    ## Creatinine and AKI outcomes
    ################################
    
    df_formatted, aki_details = compute_aki_flags(
        df_formatted,
        df_labs,
        absolute_scr_mode=ABSOLUTE_SCR_MODE, #option 1: postop_rolling_48h, option 2: in_op_fixed_48h
        force_recompute=True,
        dataset='HPHC'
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
    ## Load cached AKI results
    ################################

    baselines = aki_details['baselines']
    eligibility = aki_details['eligibility']
    outcomes = aki_details['surgery_outcomes']
    baseline_dynamic = aki_details['baseline_dynamic']

    print(f"Baselines: {len(baselines):,}")
    print(f"Eligibility: {len(eligibility):,}")
    print(f"Outcomes: {len(outcomes):,}")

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

    df_formatted.to_parquet(cohort_parquet, index=False)

    print("\nHPHC study population cohort exported:")
    print(f"File: {cohort_parquet}")
    print(f"Total records: {len(df_formatted):,}")
    print(f"Unique patients: {df_formatted['MRN'].nunique():,}")
    print(f"Unique surgeries: {df_formatted['LOG_ID'].nunique():,}")
    print(f"Total columns: {df_formatted.shape[1]}")
    

if RUN_COMORBIDITY:

    ################################
    ## Load MOVER study population
    ################################

    df_cohort = pd.read_parquet(cohort_parquet)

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
    df_coding = df_coding[
        df_coding["MRN"].isin(cohort_mrns)
    ].copy()


    ################################
    ## Extract comorbidities
    ################################  

    df_comorbidities = extract_comorbidities(
        df_cohort,
        df_coding
    )

    df_comorbidity_summary = summarise_comorbidities(
        df_comorbidities
    )

    print("\nComorbidity DataFrame:")
    print(df_comorbidities.head())

    print("\nComorbidity prevalence:")
    print(df_comorbidity_summary.to_string(index=False))


if RUN_SURGERY:
    ###############################################################################
    # Surgical procedure categorisation
    ###############################################################################

    # Load existing classified cohort
    df_cohort = pd.read_parquet(cohort_parquet)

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


# =============================================================================
# Medication extraction and categorisation
# =============================================================================

if RUN_MEDICATIONS:

    # Load existing study cohort
    df_cohort = pd.read_parquet(cohort_parquet)

    # Load original medication records
    df_medications = pd.read_csv(
        CSV_M_MEDICATIONS,
        low_memory=False
    )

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



# %% Export cohort for sensitivity analysis

#df_formatted.to_csv(cohort_csv, index=False)

###################################################
##      Compile cohort characteristics           ##
####################################################
#df_cohort = compile_cohort_characteristics(df_formatted)

#print(df_cohort)

 
## Observe ABP waveform


# how many surgery are available for ABB waveform in pre-op, intra-op, post-op
# This information to determine 