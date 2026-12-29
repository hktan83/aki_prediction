import os
import tempfile
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from tqdm.auto import tqdm
from config import *



HEMO_KEYWORDS = [
    "arterial",
    "art line",
    "abp",
    "abp1",
    "abp2",
    "a-line",
    "blood pressure",
    "bp",
    "systolic",
    "diastolic",
    "map",
    "ecg",
    "ekg",
    "heart rate",
    "pulse",
    "spo2",
    "oximetry",
    "pleth",
    "ppg"
]


HEMO_CANDIDATES = [
    "Arterial Line BP (ART)",
    "Arterial Line MAP (ART)",
    "BP-ART A-line",
    "MAP-ART A-line",
    "Heart Rate",
    "Pulse",
    "SpO2",
    "EKG",
    "Heart Rate Source"
]


###############################################################################
# Haemodynamic measurement extraction
###############################################################################

HEMO_VARIABLES = [
    "Arterial Line BP (ART)",
    "Arterial Line MAP (ART)",
    "BP-ART A-line",
    "MAP-ART A-line",
    "Heart Rate",
    "Pulse",
    "SpO2"
]


def extract_hemo(df_cohort, chunksize=500_000):

    columns = [
        "MRN",
        "LOG_ID",
        "FLO_DISPLAY_NAME",
        "RECORD_TYPE",
        "RECORDED_TIME",
        "MEAS_VALUE",
        "UNITS"
    ]

    cohort_mrns = set(
        df_cohort["MRN"].dropna().astype(str)
    )

    print(f"Cohort patients: {len(cohort_mrns):,}")
    print(f"Selected measurement names: {len(HEMO_VARIABLES)}")

    # Verify all source files exist
    for filepath in MEASUREMENTS_MEMBERS_M:
        if not os.path.exists(filepath):
            raise FileNotFoundError(filepath)

    # Consistent schema across all chunks
    schema = pa.schema([
        (col, pa.string()) for col in columns
    ])

    # Temporary output to prevent incomplete cache
    temp_path = PARQUET_M_HEMO + ".tmp"

    total_records = 0

    with pq.ParquetWriter(
        temp_path,
        schema=schema,
        compression="snappy"
    ) as writer:

        progress = tqdm(
            MEASUREMENTS_MEMBERS_M,
            desc="Extracting haemodynamics",
            unit="file"
        )

        for filepath in progress:

            file_records = 0

            for chunk in pd.read_csv(
                filepath,
                compression="gzip",
                usecols=columns,
                dtype=str,
                chunksize=chunksize
            ):

                mask = (
                    chunk["FLO_DISPLAY_NAME"].isin(HEMO_VARIABLES)
                    & chunk["MRN"].isin(cohort_mrns)
                )

                df_filtered = chunk.loc[
                    mask, columns
                ].copy()

                if df_filtered.empty:
                    continue

                table = pa.Table.from_pandas(
                    df_filtered,
                    schema=schema,
                    preserve_index=False
                )

                writer.write_table(table)

                file_records += len(df_filtered)
                total_records += len(df_filtered)

                progress.set_postfix(
                    extracted=f"{total_records:,}",
                    refresh=False
                )

            tqdm.write(
                f"{os.path.basename(filepath)}: "
                f"{file_records:,} records extracted"
            )

    if total_records == 0:
        os.remove(temp_path)
        raise ValueError("No haemodynamic records extracted.")

    # Rename only after successful extraction
    os.replace(temp_path, PARQUET_M_HEMO)

    print("\nHaemodynamic extraction completed.")
    print(f"Total records extracted: {total_records:,}")
    print(f"Output: {PARQUET_M_HEMO}")

    print(
        f"Parquet file size: "
        f"{os.path.getsize(PARQUET_M_HEMO) / 1024**3:.2f} GB"
    )



def inspect_hemo(chunksize=500_000):

    results = []

    columns = [
        "FLO_DISPLAY_NAME",
        "RECORD_TYPE",
        "UNITS"
    ]

    pattern = "|".join(HEMO_KEYWORDS)

    for filepath in tqdm(
        MEASUREMENTS_MEMBERS_M,
        desc="Inspecting haemodynamics",
        unit="file"
    ):

        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            continue

        for chunk in pd.read_csv(
            filepath,
            compression="gzip",
            usecols=columns,
            dtype=str,
            chunksize=chunksize
        ):

            mask = chunk["FLO_DISPLAY_NAME"].str.contains(
                pattern,
                case=False,
                na=False,
                regex=True
            )

            df_filtered = chunk.loc[mask]

            if df_filtered.empty:
                continue

            counts = (
                df_filtered
                .groupby(columns, dropna=False)
                .size()
                .reset_index(name="n_records")
            )

            results.append(counts)

    if not results:
        return pd.DataFrame(
            columns=columns + ["n_records"]
        )

    df_hemo_inventory = (
        pd.concat(results, ignore_index=True)
        .groupby(columns, dropna=False)["n_records"]
        .sum()
        .reset_index()
        .sort_values("n_records", ascending=False)
        .reset_index(drop=True)
    )

    return df_hemo_inventory



def inspect_hemo_values(nrows=100_000, n_samples=10):

    columns = [
        "FLO_DISPLAY_NAME",
        "RECORD_TYPE",
        "MEAS_VALUE",
        "UNITS"
    ]

    results = []

    for filepath in tqdm(
        MEASUREMENTS_MEMBERS_M,
        desc="Quick haemodynamic inspection",
        unit="file"
    ):

        df = pd.read_csv(
            filepath,
            compression="gzip",
            usecols=columns,
            dtype=str,
            nrows=nrows
        )

        df = df.loc[
            df["FLO_DISPLAY_NAME"].isin(HEMO_CANDIDATES)
            & df["MEAS_VALUE"].notna()
        ]

        results.append(
            df.drop_duplicates()
            .groupby(
                ["FLO_DISPLAY_NAME", "RECORD_TYPE"],
                dropna=False
            )
            .head(n_samples)
        )

    df_samples = (
        pd.concat(results, ignore_index=True)
        .drop_duplicates()
        .groupby(
            ["FLO_DISPLAY_NAME", "RECORD_TYPE"],
            dropna=False
        )
        .head(n_samples)
        .sort_values(
            ["FLO_DISPLAY_NAME", "RECORD_TYPE"]
        )
        .reset_index(drop=True)
    )

    return df_samples


def validate_hemo_cache(n_groups=10):

    parquet = pq.ParquetFile(PARQUET_M_HEMO)

    # Select row groups distributed across the cache
    group_indices = np.linspace(
        0,
        parquet.num_row_groups - 1,
        min(n_groups, parquet.num_row_groups),
        dtype=int
    )

    df_sample = parquet.read_row_groups(
        group_indices.tolist()
    ).to_pandas()

    print(f"\nTotal row groups: {parquet.num_row_groups:,}")
    print(f"Sampled records: {len(df_sample):,}")

    # Measurement distribution
    print("\nMeasurement distribution:")
    print(df_sample["FLO_DISPLAY_NAME"].value_counts())

    # Missing values
    print("\nMissing values (%):")
    print(df_sample.isna().mean().mul(100).round(2))

    # Timestamp formats
    print("\nTimestamp examples:")
    print(df_sample["RECORDED_TIME"].head(10))

    # Duplicate measurements
    duplicate_cols = [
        "MRN",
        "RECORDED_TIME",
        "FLO_DISPLAY_NAME",
        "MEAS_VALUE",
        "UNITS"
    ]

    n_duplicates = df_sample.duplicated(
        subset=duplicate_cols
    ).sum()

    print(f"\nPotential duplicate records: {n_duplicates:,}")

    print(
        f"Potential duplicate rate: "
        f"{n_duplicates / len(df_sample) * 100:.2f}%"
    )

    # Records associated with multiple surgical episodes
    df_multi_log = (
        df_sample.groupby(
            duplicate_cols,
            dropna=False
        )["LOG_ID"]
        .nunique()
    )

    print(
        "\nMeasurements associated with multiple LOG_IDs: "
        f"{(df_multi_log > 1).sum():,}"
    )



def inspect_hemo_timestamps(n_groups=10):

    parquet = pq.ParquetFile(PARQUET_M_HEMO)

    group_indices = np.linspace(
        0,
        parquet.num_row_groups - 1,
        min(n_groups, parquet.num_row_groups),
        dtype=int
    )

    columns = [
        "FLO_DISPLAY_NAME",
        "RECORD_TYPE",
        "RECORDED_TIME"
    ]

    df = parquet.read_row_groups(
        group_indices.tolist(),
        columns=columns
    ).to_pandas()

    df["RECORDED_TIME"] = pd.to_datetime(
        df["RECORDED_TIME"],
        format="mixed",
        errors="coerce"
    )

    n_invalid = df["RECORDED_TIME"].isna().sum()

    df = df.dropna(subset=["RECORDED_TIME"])

    df["is_midnight"] = (
        df["RECORDED_TIME"]
        == df["RECORDED_TIME"].dt.normalize()
    )

    print(f"\nValid timestamps: {len(df):,}")
    print(f"Invalid timestamps: {n_invalid:,}")

    print("\nTimestamp precision:")
    print(
        df["is_midnight"]
        .value_counts()
        .rename({
            True: "Midnight",
            False: "Non-midnight"
        })
    )

    print(
        f"\nMidnight timestamps: "
        f"{df['is_midnight'].mean() * 100:.2f}%"
    )

    # Timestamp precision by recorded phase
    df_summary = (
        df.groupby("RECORD_TYPE", dropna=False)
        .agg(
            n_records=("is_midnight", "size"),
            n_midnight=("is_midnight", "sum"),
            midnight_pct=("is_midnight", "mean")
        )
    )

    df_summary["midnight_pct"] *= 100

    print("\nTimestamp precision by RECORD_TYPE:")
    print(df_summary.round(2))

    # Timestamp precision by measurement name
    print("\nMidnight percentage by measurement:")

    print(
        df.groupby("FLO_DISPLAY_NAME")["is_midnight"]
        .mean()
        .mul(100)
        .round(2)
    )

    print("\nNon-midnight timestamp examples:")

    print(
        df.loc[
            ~df["is_midnight"],
            columns
        ].head(20).to_string(index=False)
    )


def inspect_hemo_duplicates(n_groups=10):

    parquet = pq.ParquetFile(PARQUET_M_HEMO)

    group_indices = np.linspace(
        0,
        parquet.num_row_groups - 1,
        min(n_groups, parquet.num_row_groups),
        dtype=int
    )

    df = parquet.read_row_groups(
        group_indices.tolist()
    ).to_pandas()

    n_records = len(df)

    print(f"\nSampled records: {n_records:,}")

    duplicate_configs = {

        "Exact duplicates": [
            "MRN",
            "LOG_ID",
            "FLO_DISPLAY_NAME",
            "RECORD_TYPE",
            "RECORDED_TIME",
            "MEAS_VALUE",
            "UNITS"
        ],

        "Ignoring RECORD_TYPE": [
            "MRN",
            "LOG_ID",
            "FLO_DISPLAY_NAME",
            "RECORDED_TIME",
            "MEAS_VALUE",
            "UNITS"
        ],

        "Ignoring LOG_ID": [
            "MRN",
            "FLO_DISPLAY_NAME",
            "RECORD_TYPE",
            "RECORDED_TIME",
            "MEAS_VALUE",
            "UNITS"
        ],

        "Ignoring LOG_ID and RECORD_TYPE": [
            "MRN",
            "FLO_DISPLAY_NAME",
            "RECORDED_TIME",
            "MEAS_VALUE",
            "UNITS"
        ]
    }

    results = []

    for name, columns in duplicate_configs.items():

        n_duplicates = df.duplicated(
            subset=columns
        ).sum()

        results.append({
            "duplicate_type": name,
            "n_records": n_records,
            "n_duplicates": n_duplicates,
            "n_unique": n_records - n_duplicates,
            "duplicate_pct": round(
                n_duplicates / n_records * 100, 2
            )
        })

    df_duplicates = pd.DataFrame(results)

    print("\nDuplicate comparison:")
    print(df_duplicates.to_string(index=False))

    ################################
    ## Conflicting measurements
    ################################

    df_conflicts = (
        df.groupby(
            [
                "MRN",
                "LOG_ID",
                "FLO_DISPLAY_NAME",
                "RECORDED_TIME"
            ],
            dropna=False
        )["MEAS_VALUE"]
        .nunique()
    )

    print(
        "\nMeasurement groups with conflicting values: "
        f"{(df_conflicts > 1).sum():,}"
    )

    return df_duplicates




###############################################################################
# Haemodynamic data preparation
###############################################################################

def filter_hemo_duplicates(
    n_partitions=128,
    batch_size=500_000
):

    parquet = pq.ParquetFile(PARQUET_M_HEMO)

    schema = parquet.schema_arrow

    n_original = parquet.metadata.num_rows

    n_filtered = 0

    temp_output = PARQUET_M_HEMO_DUP + ".tmp"

    print("\nHaemodynamic duplicate removal")
    print(f"Original records: {n_original:,}")

    with tempfile.TemporaryDirectory(
        prefix="hemo_parts_",
        dir=CACHE_PATH
    ) as temp_dir:

        ################################
        ## Patient based partitioning
        ################################

        writers = {}

        try:

            with tqdm(
                total=n_original,
                desc="Partitioning measurements",
                unit="records",
                unit_scale=True
            ) as progress:

                for batch in parquet.iter_batches(
                    batch_size=batch_size
                ):

                    df = batch.to_pandas()

                    patient_hash = pd.util.hash_pandas_object(
                        df["MRN"],
                        index=False
                    ).to_numpy(dtype=np.uint64)

                    df["_partition"] = (
                        patient_hash % n_partitions
                    )

                    for partition_id, group in df.groupby(
                        "_partition",
                        sort=False
                    ):

                        partition_id = int(partition_id)

                        filepath = os.path.join(
                            temp_dir,
                            f"part_{partition_id:03d}.parquet"
                        )

                        if partition_id not in writers:

                            writers[partition_id] = (
                                pq.ParquetWriter(
                                    filepath,
                                    schema=schema,
                                    compression="snappy"
                                )
                            )

                        table = pa.Table.from_pandas(
                            group.drop(columns="_partition"),
                            schema=schema,
                            preserve_index=False
                        )

                        writers[partition_id].write_table(
                            table
                        )

                    progress.update(len(df))

        finally:

            for writer in writers.values():
                writer.close()

        ################################
        ## Remove exact duplicates
        ################################

        partition_files = sorted([
            os.path.join(temp_dir, filename)
            for filename in os.listdir(temp_dir)
            if filename.endswith(".parquet")
        ])

        n_partitioned = sum(
            pq.ParquetFile(filepath).metadata.num_rows
            for filepath in partition_files
        )

        assert n_original == n_partitioned, (
            "Partition record count mismatch."
        )

        with pq.ParquetWriter(
            temp_output,
            schema=schema,
            compression="snappy"
        ) as writer:

            for filepath in tqdm(
                partition_files,
                desc="Removing exact duplicates",
                unit="partition"
            ):

                df = pd.read_parquet(filepath)

                df = df.drop_duplicates(
                    keep="first",
                    ignore_index=True
                )

                n_filtered += len(df)

                table = pa.Table.from_pandas(
                    df,
                    schema=schema,
                    preserve_index=False
                )

                writer.write_table(table)

                del df, table

        ################################
        ## Validate filtered output
        ################################

        n_written = pq.ParquetFile(
            temp_output
        ).metadata.num_rows

        assert n_filtered == n_written, (
            "Filtered record count mismatch."
        )

        assert n_filtered <= n_original, (
            "Invalid filtered record count."
        )

        os.replace(
            temp_output,
            PARQUET_M_HEMO_DUP
        )

    ################################
    ## Summary
    ################################

    n_duplicates = n_original - n_filtered

    duplicate_pct = (
        n_duplicates / n_original * 100
        if n_original else 0
    )

    print("\nHaemodynamic duplicate removal completed.")

    print(f"Original records:  {n_original:,}")
    print(f"Duplicate records: {n_duplicates:,}")
    print(f"Remaining records: {n_filtered:,}")

    print(f"Duplicate rate:    {duplicate_pct:.2f}%")

    print(
        f"Original size:     "
        f"{os.path.getsize(PARQUET_M_HEMO) / 1024**3:.2f} GB"
    )

    print(
        f"Filtered size:     "
        f"{os.path.getsize(PARQUET_M_HEMO_DUP) / 1024**3:.2f} GB"
    )

    print(f"Output: {PARQUET_M_HEMO_DUP}")


###############################################################################
# Haemodynamic feature configuration
###############################################################################

def load_hemo_features(features_path):

    with open(features_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    hemo_features = config["hemodynamics"]

    feature_config = {}

    for feature in hemo_features:

        source = feature["sources"].get("MOVER")

        if source is None:
            continue

        feature_config[feature["name"]] = {
            "source_values": source["source_values"],
            "transform": feature["transform"],
            "norm_range": feature["norm_range"],
            "unit": feature["unit"]
        }

    return feature_config


###############################################################################
# Haemodynamic measurement parsing and validation
###############################################################################

def parse_hemo(features_path, batch_size=500_000):

    feature_config = load_hemo_features(features_path)

    parquet = pq.ParquetFile(PARQUET_M_HEMO_DUP)

    n_original = parquet.metadata.num_rows

    temp_path = PARQUET_M_HEMO_PARSED + ".tmp"

    validation = []
    unit_summary = []

    schema = pa.schema([
        ("MRN", pa.string()),
        ("LOG_ID", pa.string()),
        ("FLO_DISPLAY_NAME", pa.string()),
        ("RECORD_TYPE", pa.string()),
        ("RECORDED_TIME", pa.timestamp("ns")),
        ("MEAS_VALUE", pa.string()),
        ("UNITS", pa.string()),
        ("feature", pa.string()),
        ("value", pa.float64()),
        ("unit", pa.string())
    ])

    print("\nHaemodynamic measurement parsing")
    print(f"Input records: {n_original:,}")

    print("\nLoaded haemodynamic features:")

    for name, cfg in feature_config.items():

        print(
            f"{name}: "
            f"{cfg['norm_range']} "
            f"{cfg['unit']}"
        )

    with pq.ParquetWriter(
        temp_path,
        schema=schema,
        compression="snappy"
    ) as writer:

        with tqdm(
            total=n_original,
            desc="Parsing haemodynamics",
            unit="records",
            unit_scale=True
        ) as progress:

            for batch in parquet.iter_batches(
                batch_size=batch_size
            ):

                df = batch.to_pandas()

                ################################
                ## Timestamp parsing
                ################################

                df["RECORDED_TIME"] = pd.to_datetime(
                    df["RECORDED_TIME"],
                    format="mixed",
                    errors="coerce"
                )

                ################################
                ## Feature extraction
                ################################

                for feature, cfg in feature_config.items():

                    df_feature = df.loc[
                        df["FLO_DISPLAY_NAME"].isin(
                            cfg["source_values"]
                        )
                    ].copy()

                    if df_feature.empty:
                        continue

                    raw_values = (
                        df_feature["MEAS_VALUE"]
                        .astype("string")
                        .str.strip()
                    )

                    transform = cfg["transform"]

                    ################################
                    ## Measurement transformation
                    ################################

                    if transform == "numeric":

                        values = pd.to_numeric(
                            raw_values,
                            errors="coerce"
                        )

                    elif transform in [
                        "systolic_bp",
                        "diastolic_bp"
                    ]:

                        bp = raw_values.str.extract(
                            r"^(\d+(?:\.\d+)?)\s*/\s*"
                            r"(\d+(?:\.\d+)?)"
                            r"(?:\s*\(\d+(?:\.\d+)?\))?$"
                        )

                        bp_column = (
                            0 if transform == "systolic_bp"
                            else 1
                        )

                        values = pd.to_numeric(
                            bp[bp_column],
                            errors="coerce"
                        )

                    else:

                        raise ValueError(
                            f"Unsupported transform: {transform}"
                        )

                    df_feature["feature"] = feature

                    df_feature["value"] = values.astype(
                        "float64"
                    )

                    df_feature["unit"] = cfg["unit"]

                    ################################
                    ## Inspect original units
                    ################################

                    df_units = (
                        df_feature.groupby(
                            ["FLO_DISPLAY_NAME", "UNITS"],
                            dropna=False
                        )
                        .size()
                        .reset_index(name="n_records")
                    )

                    df_units["feature"] = feature

                    unit_summary.append(df_units)

                    ################################
                    ## Measurement validation
                    ################################

                    lower, upper = cfg["norm_range"]

                    missing = (
                        raw_values.isna()
                        | raw_values.eq("").fillna(False)
                    )

                    invalid_numeric = (
                        ~missing
                        & ~np.isfinite(df_feature["value"])
                    )

                    valid_numeric = (
                        ~missing
                        & ~invalid_numeric
                    )

                    out_of_range = (
                        valid_numeric
                        & ~df_feature["value"].between(
                            lower, upper
                        )
                    )

                    invalid_timestamp = (
                        valid_numeric
                        & ~out_of_range
                        & df_feature["RECORDED_TIME"].isna()
                    )

                    valid = (
                        valid_numeric
                        & ~out_of_range
                        & ~invalid_timestamp
                    )

                    ################################
                    ## Validation statistics
                    ################################

                    validation.append({
                        "feature": feature,
                        "n_records": len(df_feature),
                        "n_missing": int(missing.sum()),
                        "n_invalid_numeric": int(
                            invalid_numeric.sum()
                        ),
                        "n_out_of_range": int(
                            out_of_range.sum()
                        ),
                        "n_invalid_timestamp": int(
                            invalid_timestamp.sum()
                        ),
                        "n_valid": int(valid.sum())
                    })

                    ################################
                    ## Write validated measurements
                    ################################

                    df_valid = df_feature.loc[
                        valid, schema.names
                    ]

                    if df_valid.empty:
                        continue

                    table = pa.Table.from_pandas(
                        df_valid,
                        schema=schema,
                        preserve_index=False
                    )

                    writer.write_table(table)

                progress.update(len(df))

    ################################
    ## Consolidate validation
    ################################

    df_validation = (
        pd.DataFrame(validation)
        .groupby("feature", as_index=False)
        .sum()
    )

    df_validation["n_invalid"] = (
        df_validation["n_records"]
        - df_validation["n_valid"]
    )

    df_validation["valid_pct"] = (
        df_validation["n_valid"]
        / df_validation["n_records"] * 100
    ).round(2)

    ################################
    ## Consolidate original units
    ################################

    df_units = (
        pd.concat(unit_summary, ignore_index=True)
        .groupby(
            ["feature", "FLO_DISPLAY_NAME", "UNITS"],
            dropna=False,
            as_index=False
        )["n_records"]
        .sum()
    )

    ################################
    ## Validate output
    ################################

    n_valid = int(df_validation["n_valid"].sum())

    n_written = pq.ParquetFile(
        temp_path
    ).metadata.num_rows

    assert n_valid == n_written, (
        "Parsed record count mismatch."
    )

    os.replace(temp_path, PARQUET_M_HEMO_PARSED)

    df_validation.to_csv(
        CSV_M_HEMO_VALIDATION,
        index=False
    )

    print("\nHaemodynamic parsing completed.")
    print(f"Input records: {n_original:,}")
    print(f"Valid numerical records: {n_valid:,}")
    print("\nMeasurement validation:")
    print(df_validation.to_string(index=False))
    print("\nOriginal measurement units:")
    print(df_units.to_string(index=False))
    print(f"\nOutput: {PARQUET_M_HEMO_PARSED}")

    return df_validation, df_units


###############################################################################
# Arterial blood pressure validation
###############################################################################

def validate_hemo_bp(batch_size=500_000, n_samples=20):

    parquet = pq.ParquetFile(PARQUET_M_HEMO_DUP)

    columns = [
        "FLO_DISPLAY_NAME",
        "MEAS_VALUE"
    ]

    bp_names = [
        "Arterial Line BP (ART)",
        "BP-ART A-line"
    ]

    total_bp = 0
    total_missing = 0
    total_failed = 0
    total_parsed = 0
    total_in_range = 0
    total_inconsistent = 0

    failed_values = []
    inconsistent_values = []

    for batch in tqdm(
        parquet.iter_batches(
            batch_size=batch_size,
            columns=columns
        ),
        total=int(np.ceil(
            parquet.metadata.num_rows / batch_size
        )),
        desc="Validating arterial BP",
        unit="batch"
    ):

        df = batch.to_pandas()

        df = df.loc[
            df["FLO_DISPLAY_NAME"].isin(bp_names)
        ].copy()

        if df.empty:
            continue

        total_bp += len(df)

        raw_values = (
            df["MEAS_VALUE"]
            .astype("string")
            .str.strip()
        )

        ################################
        ## Parse arterial BP
        ################################

        bp = raw_values.str.extract(
            r"^(\d+(?:\.\d+)?)\s*/\s*"
            r"(\d+(?:\.\d+)?)"
            r"(?:\s*\(\d+(?:\.\d+)?\))?$"
        )

        df["sbp"] = pd.to_numeric(
            bp[0], errors="coerce"
        )

        df["dbp"] = pd.to_numeric(
            bp[1], errors="coerce"
        )

        ################################
        ## Identify parsing failures
        ################################

        missing = (
            raw_values.isna()
            | raw_values.eq("").fillna(False)
        )

        parsed = (
            df["sbp"].notna()
            & df["dbp"].notna()
        )

        failed = ~missing & ~parsed

        total_missing += int(missing.sum())
        total_failed += int(failed.sum())
        total_parsed += int(parsed.sum())

        if failed.any():

            failed_values.append(
                df.loc[failed, columns]
                .value_counts(dropna=False)
                .reset_index(name="n_records")
            )

        ################################
        ## Validate SBP and DBP consistency
        ################################

        in_range = (
            parsed
            & df["sbp"].between(30, 300)
            & df["dbp"].between(10, 120)
        )

        inconsistent = (
            in_range
            & (df["sbp"] < df["dbp"])
        )

        total_in_range += int(in_range.sum())
        total_inconsistent += int(inconsistent.sum())

        if inconsistent.any():

            inconsistent_values.append(
                df.loc[inconsistent, [
                    "FLO_DISPLAY_NAME",
                    "MEAS_VALUE",
                    "sbp",
                    "dbp"
                ]]
                .value_counts(dropna=False)
                .reset_index(name="n_records")
            )

    ################################
    ## Validation summary
    ################################

    print("\nArterial BP validation summary:")

    print(f"Total BP records:       {total_bp:,}")
    print(f"Missing values:         {total_missing:,}")
    print(f"Failed parsing:         {total_failed:,}")
    print(f"Successfully parsed:    {total_parsed:,}")
    print(f"Both within range:      {total_in_range:,}")
    print(f"SBP < DBP:              {total_inconsistent:,}")

    if total_bp:

        print(
            f"Parsing failure rate:   "
            f"{total_failed / total_bp * 100:.4f}%"
        )

    if total_in_range:

        print(
            f"Inconsistency rate:     "
            f"{total_inconsistent / total_in_range * 100:.4f}%"
        )

    ################################
    ## Inspect failed measurement formats
    ################################

    if failed_values:

        df_failed = (
            pd.concat(failed_values, ignore_index=True)
            .groupby(columns, dropna=False, as_index=False)
            ["n_records"]
            .sum()
            .sort_values("n_records", ascending=False)
        )

        print("\nMost frequent failed BP formats:")

        print(
            df_failed.head(n_samples)
            .to_string(index=False)
        )

    ################################
    ## Inspect inconsistent BP measurements
    ################################

    if inconsistent_values:

        df_inconsistent = (
            pd.concat(
                inconsistent_values,
                ignore_index=True
            )
            .groupby(
                [
                    "FLO_DISPLAY_NAME",
                    "MEAS_VALUE",
                    "sbp",
                    "dbp"
                ],
                dropna=False,
                as_index=False
            )["n_records"]
            .sum()
            .sort_values("n_records", ascending=False)
        )

        print("\nMost frequent inconsistent BP values:")

        print(
            df_inconsistent.head(n_samples)
            .to_string(index=False)
        )


###############################################################################
# Perioperative haemodynamic alignment
# - Matched haemodynamic measurements to surgical admissions using MRN and LOG_ID.
# - Assigned each measurement to the preoperative, intraoperative or postoperative phase 
#   based on IN_OR_DTTM and OUT_OR_DTTM.
# - Calculated the relative measurement time in minutes from OR entry.
###############################################################################

def align_hemo(
    df_cohort,
    preop_days=7,
    postop_days=7,
    batch_size=500_000
):

    ################################
    ## Prepare surgical cohort
    ################################

    cohort = df_cohort[[
        "MRN",
        "LOG_ID",
        "IN_OR_DTTM",
        "OUT_OR_DTTM"
    ]].drop_duplicates().copy()

    for col in ["MRN", "LOG_ID"]:
        cohort[col] = cohort[col].astype("string")

    for col in ["IN_OR_DTTM", "OUT_OR_DTTM"]:
        cohort[col] = pd.to_datetime(
            cohort[col],
            errors="coerce"
        )

    assert not cohort.duplicated(
        ["MRN", "LOG_ID"]
    ).any(), "Duplicate surgical identifiers."

    assert (
        cohort["IN_OR_DTTM"].notna()
        & cohort["OUT_OR_DTTM"].notna()
        & (cohort["OUT_OR_DTTM"] > cohort["IN_OR_DTTM"])
    ).all(), "Invalid surgical timestamps."

    cohort["preop_start"] = (cohort["IN_OR_DTTM"] - pd.Timedelta(days=preop_days))

    cohort["postop_end"] = (
        cohort["OUT_OR_DTTM"]
        + pd.Timedelta(days=postop_days)
    )

    ################################
    ## Load parsed haemodynamics
    ################################

    parquet = pq.ParquetFile(PARQUET_M_HEMO_PARSED)
    n_original = parquet.metadata.num_rows
    temp_path = PARQUET_M_HEMO_ALIGNED + ".tmp"

    schema = pa.schema([
        ("MRN", pa.string()),
        ("LOG_ID", pa.string()),
        ("FLO_DISPLAY_NAME", pa.string()),
        ("RECORD_TYPE", pa.string()),
        ("RECORDED_TIME", pa.timestamp("ns")),
        ("feature", pa.string()),
        ("value", pa.float64()),
        ("unit", pa.string()),
        ("IN_OR_DTTM", pa.timestamp("ns")),
        ("OUT_OR_DTTM", pa.timestamp("ns")),
        ("phase", pa.string()),
        ("minutes_from_or", pa.float64())
    ])

    columns = [
        "MRN",
        "LOG_ID",
        "FLO_DISPLAY_NAME",
        "RECORD_TYPE",
        "RECORDED_TIME",
        "feature",
        "value",
        "unit"
    ]

    counts = []

    n_matched = 0
    n_aligned = 0

    print("\nPerioperative haemodynamic alignment")
    print(f"Input measurements: {n_original:,}")

    ################################
    ## Batch processing
    ################################

    with pq.ParquetWriter(
        temp_path,
        schema=schema,
        compression="snappy"
    ) as writer:

        with tqdm(
            total=n_original,
            desc="Aligning haemodynamics",
            unit="records",
            unit_scale=True
        ) as progress:

            for batch in parquet.iter_batches(
                batch_size=batch_size,
                columns=columns
            ):

                df = batch.to_pandas()

                n_batch = len(df)

                for col in ["MRN", "LOG_ID"]:
                    df[col] = df[col].astype("string")

                ################################
                ## Match surgical admissions
                ################################

                df = df.merge(
                    cohort,
                    on=["MRN", "LOG_ID"],
                    how="inner",
                    validate="many_to_one"
                )

                n_matched += len(df)

                ################################
                ## Restrict observation window
                ################################

                df = df.loc[
                    (
                        df["RECORDED_TIME"]
                        >= df["preop_start"]
                    )
                    & (
                        df["RECORDED_TIME"]
                        <= df["postop_end"]
                    )
                ].copy()

                if df.empty:

                    progress.update(n_batch)
                    continue

                ################################
                ## Assign perioperative phase
                ################################

                df["phase"] = np.select(
                    [
                        df["RECORDED_TIME"]
                        < df["IN_OR_DTTM"],

                        df["RECORDED_TIME"]
                        < df["OUT_OR_DTTM"]
                    ],
                    [
                        "preop",
                        "intraop"
                    ],
                    default="postop"
                )

                ################################
                ## Relative measurement time
                ################################

                df["minutes_from_or"] = (
                    df["RECORDED_TIME"]
                    - df["IN_OR_DTTM"]
                ).dt.total_seconds().div(60)

                ################################
                ## Measurement availability
                ################################

                df_counts = (
                    df.groupby([
                        "MRN",
                        "LOG_ID",
                        "feature",
                        "phase"
                    ])
                    .size()
                    .reset_index(name="n_measurements")
                )

                counts.append(df_counts)

                ################################
                ## Export aligned measurements
                ################################

                table = pa.Table.from_pandas(
                    df[schema.names],
                    schema=schema,
                    preserve_index=False
                )

                writer.write_table(table)

                n_aligned += len(df)

                progress.update(n_batch)

    ################################
    ## Consolidate measurement counts
    ################################

    if not counts:
        raise ValueError("No aligned measurements found.")

    df_hemo_counts = (
        pd.concat(counts, ignore_index=True)
        .groupby(
            ["MRN", "LOG_ID", "feature", "phase"],
            as_index=False
        )["n_measurements"]
        .sum()
    )

    ################################
    ## Validate aligned measurements
    ################################

    n_written = pq.ParquetFile(
        temp_path
    ).metadata.num_rows

    assert n_written == n_aligned

    assert (
        df_hemo_counts["n_measurements"].sum()
        == n_aligned
    )

    os.replace(
        temp_path,
        PARQUET_M_HEMO_ALIGNED
    )

    df_hemo_counts.to_parquet(
        PARQUET_M_HEMO_COUNTS,
        index=False
    )

    ################################
    ## Availability summary
    ################################

    feature_config = load_hemo_features(YAML_FEATURES)

    phases = ["preop", "intraop", "postop"]

    n_surgeries = cohort["LOG_ID"].nunique()

    summary = []

    for feature in feature_config:

        for phase in phases:

            subset = df_hemo_counts.loc[
                (df_hemo_counts["feature"] == feature)
                & (df_hemo_counts["phase"] == phase)
            ]

            n_available = subset["LOG_ID"].nunique()

            n_missing = n_surgeries - n_available

            summary.append({
                "feature": feature,
                "phase": phase,
                "total_surgeries": n_surgeries,
                "n_available": n_available,
                "n_missing": n_missing,
                "availability_pct": round(
                    n_available / n_surgeries * 100, 2
                ),
                "missing_pct": round(
                    n_missing / n_surgeries * 100, 2
                ),
                "n_measurements": int(
                    subset["n_measurements"].sum()
                ),
                "median_measurements": (
                    subset["n_measurements"].median()
                    if n_available else np.nan
                )
            })

    df_hemo_avai = pd.DataFrame(summary)

    df_hemo_avai.to_csv(
        CSV_M_HEMO_AVAI,
        index=False
    )

    ################################
    ## Alignment summary
    ################################

    print("\nHaemodynamic alignment completed.")

    print(f"Input measurements:       {n_original:,}")
    print(f"Matched measurements:     {n_matched:,}")
    print(f"Unmatched measurements:   {n_original - n_matched:,}")
    print(f"Outside observation window: {n_matched - n_aligned:,}")
    print(f"Aligned measurements:     {n_aligned:,}")

    print(f"\nOutput: {PARQUET_M_HEMO_ALIGNED}")

    return df_hemo_avai, df_hemo_counts


def analyse_hemo_intervals():

    columns = [
        "MRN",
        "LOG_ID",
        "feature",
        "phase",
        "RECORDED_TIME"
    ]

    print("\nLoading haemodynamic timestamps...")

    df = pd.read_parquet(
        PARQUET_M_HEMO_ALIGNED,
        columns=columns
    )

    # Retain unique measurement timestamps
    df = df.drop_duplicates()

    group_cols = [
        "MRN", "LOG_ID", "feature", "phase"
    ]

    df = df.sort_values(
        group_cols + ["RECORDED_TIME"]
    )

    # Calculate consecutive recording intervals
    df["interval_min"] = (
        df.groupby(group_cols)["RECORDED_TIME"]
        .diff()
        .dt.total_seconds()
        .div(60)
    )

    # Retain positive intervals
    df = df[df["interval_min"] > 0]

    # Summarise sampling intervals
    summary = (
        df.groupby(["feature", "phase"])["interval_min"]
        .agg(
            n_intervals="count",
            mean="mean",
            median="median",
            sd="std",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
            maximum="max",
            within_1min=lambda x: (x <= 1).mean() * 100,
            within_5min=lambda x: (x <= 5).mean() * 100,
            above_60min=lambda x: (x > 60).mean() * 100
        )
        .reset_index()
        .round(2)
    )

    return summary


###############################################################################
# Numerical haemodynamic feature extraction
###############################################################################

def compute_hemo_numerical_features(df_procedure):

    features = {}

    surgery_start = df_procedure["IN_OR_DTTM"].iloc[0]
    surgery_end = df_procedure["OUT_OR_DTTM"].iloc[0]

    surgery_minutes = (
        surgery_end - surgery_start
    ).total_seconds() / 60

    if surgery_minutes <= 0:
        raise ValueError("Invalid OR duration")

    ################################
    ## Resample to 1-minute intervals
    ################################

    df = df_procedure[
        ["RECORDED_TIME", "feature", "value"]
    ].copy()

    df = df.drop_duplicates()

    df["minute"] = np.floor(
        (
            df["RECORDED_TIME"] - surgery_start
        ).dt.total_seconds() / 60
    ).astype(int)

    n_minutes = int(np.ceil(surgery_minutes))

    df = df[
        df["minute"].between(0, n_minutes - 1)
    ]

    df_1min = (
        df.groupby(["minute", "feature"])["value"]
        .mean()
        .unstack("feature")
        .reindex(range(n_minutes))
    )

    # Duration represented by each minute bin
    weights = np.minimum(
        1.0,
        surgery_minutes - np.arange(n_minutes)
    )

    ################################
    ## Initialise numerical predictors
    ################################

    feature_names = [
        "MAP_min_num",
        "MAP_p5_num",
        "MAP_CV_num",

        "tachy_dur_num",
        "brady_dur_num",
        "TWA_tachy_num",
        "TWA_brady_num",

        "HR_mean_num",
        "HR_min_num",
        "HR_max_num",
        "HR_CV_num",

        "SpO2_min_num",
        "SpO2_mean_num",
        "SpO2_under_90_dur_num",
        "AUT_SpO2_90_num"
    ]

    for thr in [65, 55]:

        feature_names.extend([
            f"AUT_{thr}_num",
            f"TWA_{thr}_num",
            f"hypo_dur_{thr}_num",
            f"hypo_fraction_{thr}_num",
            f"num_hypo_events_{thr}_num",
            f"len_hypo_event_avg_{thr}_num"
        ])

    features = dict.fromkeys(feature_names, np.nan)

    ################################
    ## Numerical measurement coverage
    ################################

    for signal in ["MAP", "HR", "SpO2"]:

        if signal in df_1min.columns:

            valid = np.isfinite(
                df_1min[signal].to_numpy(dtype=float)
            )

            observed_minutes = weights[valid].sum()

        else:

            observed_minutes = 0.0

        features[f"{signal}_observed_mins_num"] = (
            observed_minutes
        )

        features[f"{signal}_coverage_pct_num"] = (
            observed_minutes / surgery_minutes * 100
        )

    ################################
    ## MAP predictors (15)
    ################################

    if "MAP" in df_1min.columns:

        map_sig = df_1min["MAP"].to_numpy(dtype=float)

        valid = np.isfinite(map_sig)
        map_clean = map_sig[valid]

        if len(map_clean) > 0:

            features["MAP_min_num"] = np.min(map_clean)

            features["MAP_p5_num"] = np.percentile(
                map_clean, 5
            )

            if len(map_clean) >= 2:

                features["MAP_CV_num"] = (
                    np.std(map_clean) / np.mean(map_clean)
                )

            for thr in [65, 55]:

                hypo_mask = valid & (map_sig < thr)

                aut = np.sum(
                    (thr - map_sig[hypo_mask])
                    * weights[hypo_mask]
                )

                hypo_dur = weights[hypo_mask].sum()

                features[f"AUT_{thr}_num"] = aut

                features[f"TWA_{thr}_num"] = (
                    aut / surgery_minutes
                )

                features[f"hypo_dur_{thr}_num"] = (
                    hypo_dur
                )

                features[f"hypo_fraction_{thr}_num"] = (
                    hypo_dur / surgery_minutes * 100
                )

                ################################
                ## Contiguous hypotensive events
                ################################

                edges = np.diff(
                    np.r_[False, hypo_mask, False]
                    .astype(int)
                )

                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]

                durations = [
                    weights[start:end].sum()
                    for start, end in zip(starts, ends)
                ]

                valid_events = [
                    duration for duration in durations
                    if duration >= 1.0
                ]

                features[f"num_hypo_events_{thr}_num"] = (
                    len(valid_events)
                )

                features[f"len_hypo_event_avg_{thr}_num"] = (
                    np.mean(valid_events)
                    if valid_events else 0.0
                )

    ################################
    ## Heart rate predictors (8)
    ################################

    if "HR" in df_1min.columns:

        hr = df_1min["HR"].to_numpy(dtype=float)

        valid = np.isfinite(hr)
        hr_clean = hr[valid]

        if len(hr_clean) > 0:

            tachy_mask = valid & (hr > 100)
            brady_mask = valid & (hr < 50)

            tachy_dur = weights[tachy_mask].sum()
            brady_dur = weights[brady_mask].sum()

            features["tachy_dur_num"] = tachy_dur
            features["brady_dur_num"] = brady_dur

            features["TWA_tachy_num"] = (
                tachy_dur / surgery_minutes
            )

            features["TWA_brady_num"] = (
                brady_dur / surgery_minutes
            )

            features["HR_mean_num"] = np.mean(hr_clean)
            features["HR_min_num"] = np.min(hr_clean)
            features["HR_max_num"] = np.max(hr_clean)

            if len(hr_clean) >= 2:

                features["HR_CV_num"] = (
                    np.std(hr_clean) / np.mean(hr_clean)
                )

    ################################
    ## Oxygen saturation predictors (4)
    ################################

    if "SpO2" in df_1min.columns:

        spo2 = df_1min["SpO2"].to_numpy(dtype=float)

        valid = np.isfinite(spo2)
        spo2_clean = spo2[valid]

        if len(spo2_clean) > 0:

            hypoxemia_mask = valid & (spo2 < 90)

            features["SpO2_min_num"] = np.min(
                spo2_clean
            )

            features["SpO2_mean_num"] = np.mean(
                spo2_clean
            )

            features["SpO2_under_90_dur_num"] = (
                weights[hypoxemia_mask].sum()
            )

            features["AUT_SpO2_90_num"] = np.sum(
                (90 - spo2[hypoxemia_mask])
                * weights[hypoxemia_mask]
            )

    ################################
    ## SBP, DBP and Pulse rate predictors
    ################################

    for signal in ["SBP", "DBP", "PULSE_RATE"]:

        for stat in ["mean", "min", "max", "CV"]:
            features[f"{signal}_{stat}_num"] = np.nan

        features[f"{signal}_observed_mins_num"] = 0.0
        features[f"{signal}_coverage_pct_num"] = 0.0

        if signal not in df_1min.columns:
            continue

        values = df_1min[signal].to_numpy(dtype=float)

        valid = np.isfinite(values)
        clean = values[valid]

        if len(clean) == 0:
            continue

        mean_value = np.mean(clean)

        features[f"{signal}_mean_num"] = mean_value
        features[f"{signal}_min_num"] = np.min(clean)
        features[f"{signal}_max_num"] = np.max(clean)

        if len(clean) >= 2 and mean_value != 0:
            features[f"{signal}_CV_num"] = (
                np.std(clean) / mean_value
            )

        observed_minutes = weights[valid].sum()

        features[f"{signal}_observed_mins_num"] = (
            observed_minutes
        )

        features[f"{signal}_coverage_pct_num"] = (
            observed_minutes / surgery_minutes * 100
        )

    return features


def extract_hemo_numerical_features(force=False):

    ################################
    ## Reuse existing feature cache
    ################################

    if os.path.exists(PARQUET_M_HEMO_NUM_FEATURES) and not force:

        print("\nLoading cached numerical predictors...")

        return pd.read_parquet(PARQUET_M_HEMO_NUM_FEATURES)

    ################################
    ## Load aligned measurements
    ################################

    print("\nLoading intraoperative haemodynamics...")

    df = pd.read_parquet(
        PARQUET_M_HEMO_ALIGNED,
        columns=[
            "MRN",
            "LOG_ID",
            "RECORDED_TIME",
            "feature",
            "value",
            "IN_OR_DTTM",
            "OUT_OR_DTTM"
        ],
        filters=[
            ("phase", "==", "intraop")
        ]
    )

    print(f"Loaded measurements: {len(df):,}")

    print("\nAvailable feature names:")
    print(df["feature"].value_counts())

    ################################
    ## Select numerical variables
    ################################

    # Standardise feature names
    df["feature"] = (
        df["feature"].str.strip().str.upper()
    )

    df["feature"] = df["feature"].replace({
        "SPO2": "SpO2"
    })

    df = df[
        df["feature"].isin([
            "MAP", "HR", "SpO2",
            "SBP", "DBP", "PULSE_RATE"
        ])
    ].copy()

    if df.empty:

        raise ValueError(
            "No matching numerical measurements found."
        )

    print(f"\nSelected measurements: {len(df):,}")
    print(f"Patients: {df['MRN'].nunique():,}")
    print(f"Procedures: {df['LOG_ID'].nunique():,}")

    ################################
    ## Extract procedure-level features
    ################################

    results = []

    grouped = df.groupby(
        ["MRN", "LOG_ID"],
        sort=False
    )

    for (mrn, log_id), group in tqdm(
        grouped,
        total=grouped.ngroups,
        desc="Extracting numerical haemodynamic features",
        unit="procedure",
        dynamic_ncols=True
    ):

        features = compute_hemo_numerical_features(group)

        results.append({
            "MRN": mrn,
            "LOG_ID": log_id,
            **features
        })

    df_features = pd.DataFrame(results)
    assert df_features.shape[1] == 53, (
        f"Expected 53 columns, "
        f"but obtained {df_features.shape[1]}"
    )

    ################################
    ## Export feature dataset
    ################################

    assert not df_features.duplicated(
        ["MRN", "LOG_ID"]
    ).any(), "Duplicate surgical identifiers."

    temp_path = PARQUET_M_HEMO_NUM_FEATURES + ".tmp"

    df_features.to_parquet(temp_path, index=False)

    os.replace(
        temp_path,
        PARQUET_M_HEMO_NUM_FEATURES
    )

    ################################
    ## Feature availability
    ################################

    print("\nNumerical feature extraction completed.")

    print(f"Patients: {df_features['MRN'].nunique():,}")
    print(f"Procedures: {len(df_features):,}")
    print(f"Columns: {df_features.shape[1]}")

    print("\nNumerical feature availability (%):")

    print(
        df_features.notna()
        .mean()
        .mul(100)
        .round(2)
        .to_string()
    )

    print(f"\nParquet: {PARQUET_M_HEMO_NUM_FEATURES}")
    print(f"CSV: {CSV_M_HEMO_NUM_FEATURES}")

    return df_features


###############################################################################
# Consolidate waveform and numerical haemodynamic predictors
###############################################################################

def consolidate_hemo_features(df_cohort):

    ################################
    ## Load existing feature caches
    ################################

    df_wave = pd.read_parquet(PARQUET_M_WAVE_FEATURES)
    df_num = pd.read_parquet(PARQUET_M_HEMO_NUM_FEATURES)

    ################################
    ## Prepare surgical identifiers
    ################################

    cohort = (
        df_cohort[["MRN", "LOG_ID"]]
        .drop_duplicates()
        .copy()
    )

    assert cohort["LOG_ID"].is_unique, (
        "Duplicate LOG_ID in cohort"
    )

    assert df_wave["LOG_ID"].is_unique, (
        "Duplicate waveform LOG_ID"
    )

    ################################
    ## Remove unavailable PI predictors
    ################################

    df_wave = df_wave.drop(
        columns=[
            "PI_mean",
            "PI_min",
            "PI_CV"
        ],
        errors="ignore"
    )

    ################################
    ## Consolidate predictors
    ################################

    df_features = cohort.merge(
        df_num,
        on=["MRN", "LOG_ID"],
        how="left",
        validate="one_to_one"
    )

    df_features = df_features.merge(
        df_wave,
        on="LOG_ID",
        how="left",
        validate="one_to_one"
    )

    assert len(df_features) == len(cohort), (
        "Cohort size mismatch"
    )

    ################################
    ## Export consolidated features
    ################################

    temp_path = PARQUET_M_HEMO_FEATURES + ".tmp"

    df_features.to_parquet(
        temp_path,
        index=False
    )

    os.replace(
        temp_path,
        PARQUET_M_HEMO_FEATURES
    )

    ################################
    ## Summary
    ################################

    print("\nHaemodynamic feature consolidation completed.")

    print(f"Patients: {df_features['MRN'].nunique():,}")
    print(f"Procedures: {len(df_features):,}")
    print(f"Columns: {df_features.shape[1]}")

    print("\nCombined feature availability (%):")

    print(
        df_features.notna()
        .mean()
        .mul(100)
        .round(2)
        .to_string()
    )

    print(f"\nParquet: {PARQUET_M_HEMO_FEATURES}")

    return df_features



def summarise_hemo_features():

    df = pd.read_parquet(PARQUET_M_HEMO_FEATURES)

    # Exclude identifiers
    df_numeric = df.drop(
        columns=["MRN", "LOG_ID"]
    ).select_dtypes(include="number")

    df_summary = pd.DataFrame({
        "N": df_numeric.count(),
        "Missing rate (%)": df_numeric.isna().mean() * 100,
        "Median": df_numeric.median(),
        "P25": df_numeric.quantile(0.25),
        "P75": df_numeric.quantile(0.75)
    })

    df_summary["Median (P25, P75)"] = df_summary.apply(
        lambda row: (
            f"{row['Median']:.3f} "
            f"({row['P25']:.3f}, {row['P75']:.3f})"
        ) if row["N"] > 0 else "NA",
        axis=1
    )

    df_summary = df_summary[
        ["N", "Missing rate (%)", "Median (P25, P75)"]
    ]

    df_summary["Missing rate (%)"] = (
        df_summary["Missing rate (%)"].round(2)
    )

    df_summary.index.name = "Variable"

    print("\nHaemodynamic feature summary:")
    print(df_summary.to_string())

    return df_summary


def extract_hemo_periop_features(df_cohort, batch_size=500_000):
    """Extract numerical haemodynamic summaries across perioperative phases."""

    FEATURES = ["sbp", "dbp", "map", "hr", "pulse_rate", "spo2"]
    PHASES = ["preop", "intraop", "postop"]
    STATS = ["mean", "min", "max"]

    cohort = df_cohort[["MRN", "LOG_ID"]].drop_duplicates().copy()

    assert cohort["LOG_ID"].is_unique

    results = []

    parquet = pq.ParquetFile(PARQUET_M_HEMO_ALIGNED)

    for batch in tqdm(
        parquet.iter_batches(
            batch_size=batch_size,
            columns=[
                "MRN", "LOG_ID",
                "feature", "phase", "value"
            ]
        ),
        desc="Extracting perioperative haemodynamics",
        total=int(np.ceil(
            parquet.metadata.num_rows / batch_size
        )),
        unit="batch"
    ):

        df = batch.to_pandas()

        df["feature"] = (
            df["feature"].str.strip().str.lower()
        )

        df["value"] = pd.to_numeric(
            df["value"],
            errors="coerce"
        )

        df = df.loc[
            df["feature"].isin(FEATURES)
            & df["phase"].isin(PHASES)
            & np.isfinite(df["value"])
        ]

        summary = (
            df.groupby(
                ["MRN", "LOG_ID", "phase", "feature"]
            )["value"]
            .agg(["sum", "count", "min", "max"])
            .reset_index()
        )

        results.append(summary)

    if not results:
        raise ValueError("No haemodynamic measurements found")

    ################################
    # Consolidate batch statistics
    ################################

    df_summary = (
        pd.concat(results, ignore_index=True)
        .groupby(
            ["MRN", "LOG_ID", "phase", "feature"],
            as_index=False
        )
        .agg(
            sum=("sum", "sum"),
            count=("count", "sum"),
            min=("min", "min"),
            max=("max", "max")
        )
    )

    df_summary["mean"] = (df_summary["sum"] / df_summary["count"])

    ################################
    # Convert to surgery-level features
    ################################

    df_hemo_features = df_summary.pivot(
        index=["MRN", "LOG_ID"],
        columns=["phase", "feature"],
        values=STATS
    )

    df_hemo_features.columns = [
        f"{phase}_{feature}_{stat}"
        for stat, phase, feature
        in df_hemo_features.columns
    ]

    feature_columns = [
        f"{phase}_{feature}_{stat}"
        for phase in PHASES
        for feature in FEATURES
        for stat in STATS
    ]

    df_hemo_features = (
        df_hemo_features
        .reindex(columns=feature_columns)
        .reset_index()
    )

    # Retain all eligible surgeries
    df_hemo_features = cohort.merge(
        df_hemo_features,
        on=["MRN", "LOG_ID"],
        how="left",
        validate="one_to_one"
    )

    return df_hemo_features