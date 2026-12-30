import pandas as pd
import numpy as np
import yaml
import joblib

from tqdm import tqdm
from config import (
    ID_COLUMNS,
    OUTCOME_COLUMNS,
    GROUP_COLUMN,
    PRIMARY_ID,
    PARQUET_M_PREPROCESSED,
    PARQUET_M_TRAIN,
    PARQUET_M_VAL,
    PARQUET_M_TEST,
    JOBLIB_M_IMPUTER,
    CSV_M_SPLIT_CHARACTERISTICS,
    CSV_M_SPLIT_MISSINGNESS
)

CHARACTERISTICS_COLUMNS = [
    'id', 'feature_name', 'full_name', 'category', 'domain',
    'data_type', 'unit', 'cohort', 'n_total', 'n',
    'missing', 'missing_rate', 'mean', 'sd', 'median',
    'q1', 'q3', 'minimum', 'maximum', 'count',
    'percentage', 'statistical_test', 'p_value'
]


def create_cohort_characteristics():
    return pd.DataFrame(columns=CHARACTERISTICS_COLUMNS)


def cohort_characteristics(df, features_yaml, cohort='MOVER'):
    with open(YAML_M_FEATURES, 'r') as f:
        features = yaml.safe_load(f)

    rows = []
    row_id = 1

    for domain, feature_list in features.items():
        for feature in feature_list:
            col = feature['source_column']

            if col not in df.columns:
                print(f"Warning: '{col}' not found in DataFrame. Skipping {feature['name']}.")
                return df_cohort

            series = df[col]
            n_total = len(series)
            n = series.notna().sum()

            base = {
                'feature_name': feature['name'],
                'full_name': feature['full_name'],
                'domain': domain,
                'data_type': feature['data_type'],
                'unit': feature.get('unit'),
                'cohort': cohort,
                'n_total': n_total,
                'n': n,
                'missing': n_total - n,
                'missing_rate': (n_total - n) / n_total * 100
                                if n_total else None,
            }

            if feature['data_type'] == 'continuous':
                s = pd.to_numeric(series, errors='coerce')

                rows.append({
                    **base,
                    'id': row_id,
                    'category': None,
                    'n': s.count(),
                    'missing': n_total - s.count(),
                    'missing_rate': (n_total - s.count()) / n_total * 100
                                    if n_total else None,
                    'mean': s.mean(),
                    'sd': s.std(),
                    'median': s.median(),
                    'q1': s.quantile(0.25),
                    'q3': s.quantile(0.75),
                    'minimum': s.min(),
                    'maximum': s.max()
                })
                row_id += 1

            else:
                for category, count in series.value_counts().items():
                    rows.append({
                        **base,
                        'id': row_id,
                        'category': category,
                        'count': count,
                        'percentage': count / n * 100 if n else None
                    })
                    row_id += 1

    return pd.DataFrame(rows, columns=CHARACTERISTICS_COLUMNS)


def append_cohort_characteristics(df_cohort, df, feature, cohort='MOVER'):
    col = feature['source_column']
    series = df[col]

    n_total = len(series)
    n = series.notna().sum()

    row = {
        'id': len(df_cohort) + 1,
        'feature_name': feature['name'],
        'full_name': feature['full_name'],
        'domain': feature['domain'],
        'data_type': feature['data_type'],
        'unit': feature.get('unit'),
        'cohort': cohort,
        'n_total': n_total,
        'n': n,
        'missing': n_total - n,
        'missing_rate': round((n_total - n) / n_total * 100, 2) if n_total else None
    }

    if feature['data_type'] == 'continuous':
        s = pd.to_numeric(series, errors='coerce')

        row.update({
            'n': s.count(),
            'missing': n_total - s.count(),
            'missing_rate': round((n_total - s.count()) / n_total * 100, 2)
                            if n_total else None,
            'mean': round(s.mean(), 2),
            'sd': round(s.std(), 2),
            'median': round(s.median(), 2),
            'q1': s.quantile(0.25),
            'q3': s.quantile(0.75),
            'minimum': s.min(),
            'maximum': s.max()
        })

        new_rows = [row]

    else:
        new_rows = []

        categories = feature.get('source_values') or series.dropna().unique()

        for category in categories:
            values = series.astype('string').str.strip()

            if str(category).strip() in ['>=4', '≥4']:
                count = values.isin(['>=4', '≥4']).sum()
            else:
                count = values.eq(str(category).strip()).sum()

            new_rows.append({
                **row,
                'id': len(df_cohort) + len(new_rows) + 1,
                'category': category,
                'count': count,
                'percentage': round(count / n * 100, 2)  if n else None
            })

    return pd.concat(
        [df_cohort, pd.DataFrame(new_rows)],
        ignore_index=True
    )


def compile_cohort_characteristics(df, cohort='MOVER'):
    df_cohort = create_cohort_characteristics()

    with open(YAML_M_FEATURES, 'r') as f:
        features = yaml.safe_load(f)

    for domain, feature_list in features.items():
        for feature in feature_list:
            print(f"Processing: {feature['name']}")
            # Patient-level statistics for surgeries per patient
            if feature['name'] in [
                'surgeries_per_patient',
                'surgeries_per_patient_category'
            ]:
                df_source = df.drop_duplicates(subset='MRN')
            else:
                df_source = df

            df_cohort = append_cohort_characteristics(
                df_cohort, df_source, feature, cohort=cohort
            )

    return df_cohort


def compute_art_cohort_characteristics():
    """Compute surgery-level ART characteristics by AKI/AKD outcome."""
    from pathlib import Path
    from config import CACHE_PATH, PARQUET_M_COHORT

    ART_DIR = Path(CACHE_PATH) / "ART_final_v6"
    INPUT_CSV = ART_DIR / "ART_features_final.csv"
    OUTPUT_CSV = ART_DIR / "ART_cohort_characteristics.csv"

    ART_FEATURES = {
        "MAP_min": ("Minimum mean arterial pressure", "mmHg"),
        "MAP_p5": ("5th percentile mean arterial pressure", "mmHg"),
        "MAP_CV": ("Coefficient of variation of mean arterial pressure", "ratio"),

        "AUT_65": ("Area under MAP threshold of 65 mmHg", "mmHg·min"),
        "TWA_65": ("Time-weighted average MAP deficit below 65 mmHg", "mmHg"),
        "hypo_dur_65": ("Duration of hypotension below 65 mmHg", "min"),
        "hypo_fraction_65": ("Percentage of time below 65 mmHg", "%"),
        "num_hypo_events_65": ("Number of hypotensive events below 65 mmHg", "count"),
        "len_hypo_event_avg_65": ("Average duration of hypotensive events below 65 mmHg", "min"),

        "AUT_55": ("Area under MAP threshold of 55 mmHg", "mmHg·min"),
        "TWA_55": ("Time-weighted average MAP deficit below 55 mmHg", "mmHg"),
        "hypo_dur_55": ("Duration of hypotension below 55 mmHg", "min"),
        "hypo_fraction_55": ("Percentage of time below 55 mmHg", "%"),
        "num_hypo_events_55": ("Number of hypotensive events below 55 mmHg", "count"),
        "len_hypo_event_avg_55": ("Average duration of hypotensive events below 55 mmHg", "min")
    }

    OUTCOMES = {
        "PO-AKI": "po_aki",
        "sPO-AKI": "spo_aki",
        "PO-AKD": "po_akd",
        "De novo AKD": "denovo_akd"
    }

    df_cohort = pd.read_parquet(PARQUET_M_COHORT)
    df_art = pd.read_csv(INPUT_CSV, dtype={"LOG_ID": str}, low_memory=False)

    df_cohort["LOG_ID"] = df_cohort["LOG_ID"].astype("string")
    df_art["LOG_ID"] = df_art["LOG_ID"].astype("string")

    print("\nLOG_ID validation:")
    print(f"Cohort rows: {len(df_cohort):,}")
    print(f"Cohort unique LOG_IDs: {df_cohort['LOG_ID'].nunique():,}")
    print(f"Cohort duplicated LOG_IDs: {df_cohort['LOG_ID'].duplicated().sum():,}")

    print(f"ART rows: {len(df_art):,}")
    print(f"ART unique LOG_IDs: {df_art['LOG_ID'].nunique():,}")
    print(f"ART duplicated LOG_IDs: {df_art['LOG_ID'].duplicated().sum():,}")


    if df_cohort["LOG_ID"].isna().any() or df_art["LOG_ID"].isna().any():
        raise ValueError("Missing LOG_IDs")

    # Verify outcome consistency before removing duplicated LOG_IDs
    check_cols = list(OUTCOMES.values())
    if "MRN" in df_cohort.columns:
        check_cols.append("MRN")

    conflicts = df_cohort.groupby("LOG_ID")[check_cols].nunique(dropna=False)
    conflicting_ids = conflicts.index[conflicts.gt(1).any(axis=1)]

    if len(conflicting_ids):
        print(df_cohort.loc[df_cohort["LOG_ID"].isin(conflicting_ids),
                        ["LOG_ID"] + check_cols].to_string(index=False))
        raise ValueError(f"{len(conflicting_ids)} LOG_IDs with conflicting records")

    df_cohort = df_cohort[["LOG_ID"] + check_cols].drop_duplicates().reset_index(drop=True)

    if df_art["LOG_ID"].duplicated().any():
        raise ValueError("Duplicated ART LOG_IDs")

    print(f"Final unique cohort LOG_IDs: {df_cohort['LOG_ID'].nunique():,}")


    # Retain all AKI-eligible procedures
    df = df_cohort.merge(df_art, on="LOG_ID", how="left", validate="one_to_one", indicator=True)

    print("\nART cohort merge:")
    print(df["_merge"].value_counts().to_string())

    outcome_cols = list(OUTCOMES.values())
    if not df[outcome_cols].isin([True, False, 0, 1]).all().all():
        raise ValueError("Missing or invalid AKI/AKD outcome flags")

    flags = df[outcome_cols].astype(bool)
    cohorts = {
        "Overall": df,
        "Non-AKI/AKD": df.loc[~flags.any(axis=1)],
        **{name: df.loc[flags[column]] for name, column in OUTCOMES.items()}
    }

    records = []

    for feature, (full_name, unit) in ART_FEATURES.items():
        for cohort_name, cohort in cohorts.items():

            values = pd.to_numeric(cohort[feature], errors="coerce")
            values = values.replace([np.inf, -np.inf], np.nan).dropna()

            n_total = len(cohort)
            n = len(values)

            records.append({
                "id": len(records) + 1,
                "feature_name": feature,
                "full_name": full_name,
                "category": None,
                "domain": "hemodynamics",
                "data_type": "continuous",
                "unit": unit,
                "cohort": cohort_name,
                "n_total": n_total,
                "n": n,
                "missing": n_total - n,
                "missing_rate": 100 * (n_total - n) / n_total
                                if n_total else np.nan,
                "mean": values.mean(),
                "sd": values.std(),
                "median": values.median(),
                "q1": values.quantile(0.25),
                "q3": values.quantile(0.75),
                "minimum": values.min(),
                "maximum": values.max(),
                "count": None,
                "percentage": None,
                "statistical_test": None,
                "p_value": None
            })

    df_stats = pd.DataFrame(
        records,
        columns=CHARACTERISTICS_COLUMNS
    )

    print("\nCohort sizes:")
    for name, cohort in cohorts.items():
        print(f"{name:15s}: {len(cohort):,}")

    print("\nART cohort characteristics:")
    print(df_stats.round(3).to_string(index=False))

    print(f"\nTotal rows: {len(df_stats)}")
    print(f"Total columns: {len(df_stats.columns)}")

    df_stats.to_csv(OUTPUT_CSV, index=False)

    print(f"\nExported: {OUTPUT_CSV}")

    return df_stats


def compute_waveform_missingness():
    """Compute surgery-level missingness of all 24 waveform predictors."""

    from pathlib import Path
    from config import CACHE_PATH, PARQUET_M_COHORT

    BASE_DIR = Path(CACHE_PATH)

    ART_FEATURES = [
        "MAP_min",
        "MAP_p5",
        "MAP_CV",
        "AUT_65",
        "TWA_65",
        "hypo_dur_65",
        "hypo_fraction_65",
        "num_hypo_events_65",
        "len_hypo_event_avg_65",
        "AUT_55",
        "TWA_55",
        "hypo_dur_55",
        "hypo_fraction_55",
        "num_hypo_events_55",
        "len_hypo_event_avg_55"
    ]

    ECG_FEATURES = [
        "tachy_dur",
        "brady_dur",
        "TWA_tachy",
        "TWA_brady",
        "SDNN",
        "RMSSD",
        "pNN50",
        "ectopic_density"
    ]

    PPG_FEATURES = ["PWAV"]

    WAVEFORM_FILES = {
        "ART": (
            BASE_DIR / "ART_final_v6" / "ART_features_final.csv",
            ART_FEATURES
        ),
        "ECG": (
            BASE_DIR / "ECG_final_v6" / "ECG_features_final.csv",
            ECG_FEATURES
        ),
        "PPG": (
            BASE_DIR / "PPG_final_v6" / "PPG_features_final.csv",
            PPG_FEATURES
        )
    }

    ################################
    # Load unique surgical cohort
    ################################

    df_cohort = pd.read_parquet(
        PARQUET_M_COHORT,
        columns=["LOG_ID"]
    )

    print(f"\nOriginal cohort rows: {len(df_cohort):,}")

    df_cohort = (
        df_cohort.dropna(subset=["LOG_ID"])
        .drop_duplicates("LOG_ID")
        .copy()
    )

    df_cohort["LOG_ID"] = df_cohort["LOG_ID"].astype(str)

    n_total = len(df_cohort)

    print(f"Unique cohort LOG_IDs: {n_total:,}")

    ################################
    # Merge waveform predictors
    ################################

    df_waveform = df_cohort.copy()

    for modality, (filepath, features) in WAVEFORM_FILES.items():

        df_features = pd.read_csv(
            filepath,
            dtype={"LOG_ID": str},
            usecols=["LOG_ID"] + features,
            low_memory=False
        )

        if df_features["LOG_ID"].isna().any():
            raise ValueError(f"{modality}: Missing LOG_IDs")

        if df_features["LOG_ID"].duplicated().any():
            raise ValueError(f"{modality}: Duplicated LOG_IDs")

        if not set(df_features["LOG_ID"]).issubset(df_cohort["LOG_ID"]):
            raise ValueError(f"{modality}: LOG_IDs outside eligible cohort")

        print(f"{modality} unique LOG_IDs: {len(df_features):,}")

        df_waveform = df_waveform.merge(
            df_features,
            on="LOG_ID",
            how="left",
            validate="one_to_one"
        )

    ################################
    # Compute feature missingness
    ################################

    records = []

    for modality, (_, features) in WAVEFORM_FILES.items():

        for feature in features:

            n = int(df_waveform[feature].notna().sum())

            missing = n_total - n

            records.append({
                "modality": modality,
                "feature_name": feature,
                "n_total": n_total,
                "n": n,
                "missing": missing,
                "availability_rate": 100 * n / n_total,
                "missing_rate": 100 * missing / n_total
            })

    df_missing = pd.DataFrame(records)

    ################################
    # Export results
    ################################

    df_waveform.to_csv(
        BASE_DIR / "waveform_features_v6.csv",
        index=False
    )

    df_missing.to_csv(
        BASE_DIR / "waveform_feature_missingness.csv",
        index=False
    )

    print("\nWaveform feature missingness:")
    print(df_missing.round(2).to_string(index=False))

    print(f"\nTotal surgeries: {n_total:,}")
    print(f"Total waveform predictors: {len(df_missing)}")

    return df_missing



###############################################################################
# MOVER split characteristics
###############################################################################

def summarise_mover_splits():
    """Summarise the original MOVER dataset and its partitions."""

    ################################
    # Load original datasets
    ################################

    datasets = {
        "overall": pd.read_parquet(PARQUET_M_PREPROCESSED),
        "train": pd.read_parquet(PARQUET_M_TRAIN),
        "val": pd.read_parquet(PARQUET_M_VAL),
        "test": pd.read_parquet(PARQUET_M_TEST)
    }

    ################################
    # Identify features
    ################################

    imputers = joblib.load(JOBLIB_M_IMPUTER)

    binary_columns = imputers["train"]["binary"]["columns"]

    feature_columns = [
        col for col in datasets["overall"].columns
        if col not in ID_COLUMNS + OUTCOME_COLUMNS
    ]

    ################################
    # Define categorical features
    ################################

    categorical_features = {
        "SEX": [0, 1],
        "ASA_RATING_C": [1, 2, 3, 4, 5],
        "n_prev_surgeries": [0, 1, 2, 3, ">=4"]
    }

    sex_labels = {
        0: "Female",
        1: "Male"
    }

    characteristics = {}
    missingness = {}

    ################################
    # Calculate cohort characteristics
    ################################

    for name, df in tqdm(
        datasets.items(), desc="Summarising cohorts", unit="cohort"
    ):

        characteristics[name] = {
            "Surgeries, n": df[PRIMARY_ID].nunique(),
            "Patients, n": df[GROUP_COLUMN].nunique()
        }

        missingness[name] = {}

        ################################
        # Outcome distribution
        ################################

        for outcome in OUTCOME_COLUMNS:

            n = int(df[outcome].sum())
            pct = df[outcome].mean() * 100

            characteristics[name][f"{outcome}, n (%)"] = f"{n:,} ({pct:.2f}%)"

        ################################
        # Feature characteristics
        ################################

        for feature in feature_columns:

            values = df[feature].dropna()
            n_valid = len(values)

            missingness[name][feature] = round(df[feature].isna().mean() * 100, 2)

            ################################
            # Categorical features
            ################################

            if feature in categorical_features:

                categories = categorical_features[feature]
                n_counted = 0

                for category in categories:

                    if category == ">=4":
                        n = int(values.ge(4).sum())
                    else:
                        n = int(values.eq(category).sum())

                    n_counted += n

                    category_label = sex_labels[category] if feature == "SEX" else category
                    label = f"{feature}: {category_label}"

                    if n_valid:
                        pct = 100 * n / n_valid
                        characteristics[name][label] = f"{n:,} ({pct:.2f}%)"
                    else:
                        characteristics[name][label] = "NA"

                if n_counted != n_valid:
                    raise ValueError(f"{feature}: unexpected categories in {name}")

                continue

            ################################
            # Completely missing features
            ################################

            if values.empty:
                characteristics[name][feature] = "NA"
                continue

            ################################
            # Binary features
            ################################

            if feature in binary_columns:

                n = int(values.eq(1).sum())
                pct = 100 * n / n_valid

                characteristics[name][feature] = f"{n:,} ({pct:.2f}%)"

            ################################
            # Numerical features
            ################################

            else:

                values = pd.to_numeric(values, errors="raise")

                median = values.median()
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)

                characteristics[name][feature] = f"{median:.2f} [{q1:.2f}, {q3:.2f}]"

    ################################
    # Compile summary DataFrames
    ################################

    df_characteristics = pd.DataFrame(characteristics)
    df_missingness = pd.DataFrame(missingness)

    df_characteristics.index.name = "feature_name"
    df_missingness.index.name = "feature_name"

    ################################
    # Export results
    ################################

    df_characteristics.to_csv(CSV_M_SPLIT_CHARACTERISTICS)
    df_missingness.to_csv(CSV_M_SPLIT_MISSINGNESS)

    ################################
    # Print results
    ################################

    print("\n" + "=" * 70)
    print("MOVER SPLIT CHARACTERISTICS")
    print("=" * 70)

    print(df_characteristics.to_string())

    print("\n" + "=" * 70)
    print("MOVER SPLIT FEATURE MISSINGNESS (%)")
    print("=" * 70)

    print(df_missingness.to_string())

    print(f"\nCharacteristics shape: {df_characteristics.shape}")
    print(f"Missingness shape: {df_missingness.shape}")

    print(f"\nExported: {CSV_M_SPLIT_CHARACTERISTICS}")
    print(f"Exported: {CSV_M_SPLIT_MISSINGNESS}")

    return df_characteristics, df_missingness