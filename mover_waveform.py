import os
import contextlib

from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm

from config import *

from waveform_decode import (
    standardise_surgical_timestamps
)

from mover_waveform_validation import (
    load_art_segments_v4,
    screen_invp1_coverage,
    extract_ge_art_map_intervals,
    extract_ge_art_interval_features
)


def compile_art_features(
    checkpoint_every=10,
    test_limit=None
):

    ################################
    # 1. Output configuration
    ################################

    SQA_VERSION = "ART_v4"

    output_dir = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v4"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        "ART_features_test.csv"
        if test_limit is not None
        else "ART_features.csv"
    )

    temporary_path = output_path.with_suffix(
        ".tmp.csv"
    )

    if checkpoint_every < 1:
        raise ValueError(
            "checkpoint_every must be positive"
        )

    if test_limit is not None and test_limit < 1:
        raise ValueError(
            "test_limit must be positive"
        )

    ################################
    # 2. Initialise ART predictors
    ################################

    empty_features = extract_ge_art_interval_features(
        pd.DataFrame(),
        surgery_sec=1.0
    )

    if len(empty_features) != 15:

        raise ValueError(
            "Expected exactly 15 ART features"
        )

    ################################
    # 3. Load aligned waveform inventory
    ################################

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df = df.loc[
        df["LOG_ID"].notna()
    ].copy()

    df["LOG_ID"] = df["LOG_ID"].astype(str)

    grouped = df.groupby(
        "LOG_ID",
        sort=False
    )

    all_ids = sorted(grouped.groups.keys())

    ################################
    # 4. Prioritise validation LOG_IDs
    ################################

    priority_ids = []

    v3_path = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v3"
        / "ART_features.csv"
    )

    if test_limit is not None:

        if not v3_path.exists():

            raise FileNotFoundError(
                f"V3 validation registry not found: {v3_path}"
            )

        v3 = pd.read_csv(
            v3_path,
            dtype={"LOG_ID": str}
        )

        v3 = v3.loc[
            v3["LOG_ID"].isin(all_ids)
        ].copy()

        ################################
        # Previously corrupted XML archives
        ################################

        priority_ids = v3.loc[

            v3["error"]
            .fillna("")
            .str.startswith("ParseError"),

            "LOG_ID"

        ].tolist()

        ################################
        # Passed and failed channel cases
        ################################

        for channel in ["INVP1", "GE_ART"]:

            for passed in [True, False]:

                candidates = v3.loc[

                    v3[f"{channel}_available"]
                    .astype(str)
                    .str.lower()
                    .eq("true")

                    & v3[
                        f"{channel}_observed_sec"
                    ].notna()

                    & ~v3["LOG_ID"].isin(priority_ids)

                ].copy()

                if passed:

                    candidates = candidates.loc[
                        candidates[
                            f"{channel}_observed_sec"
                        ] > 0
                    ]

                else:

                    candidates = candidates.loc[
                        candidates[
                            f"{channel}_observed_sec"
                        ] == 0
                    ]

                selected = candidates.sample(

                    n=min(5, len(candidates)),

                    random_state=42

                )

                priority_ids.extend(
                    selected["LOG_ID"].tolist()
                )

        priority_ids = list(
            dict.fromkeys(priority_ids)
        )

        all_ids = (

            priority_ids

            +

            [
                log_id
                for log_id in all_ids
                if log_id not in priority_ids
            ]
        )

        all_ids = all_ids[:test_limit]

    ################################
    # 5. Resume checkpoint
    ################################

    records = {}

    if output_path.exists():

        previous = pd.read_csv(
            output_path,
            dtype={"LOG_ID": str}
        )

        if previous["LOG_ID"].duplicated().any():

            raise ValueError(
                "Duplicate checkpoint LOG_IDs"
            )

        if not set(previous["LOG_ID"]).issubset(
            set(all_ids)
        ):

            raise ValueError(
                "Checkpoint cohort mismatch"
            )

        if not previous["SQA_version"].eq(
            SQA_VERSION
        ).all():

            raise ValueError(
                "Checkpoint SQA version mismatch"
            )

        records = {

            row["LOG_ID"]: row

            for row in previous.to_dict("records")

        }

    pending = [

        log_id

        for log_id in all_ids

        if log_id not in records

    ]

    print(f"\nART feature extraction: {SQA_VERSION}")

    print(f"Total LOG_IDs: {len(all_ids):,}")

    print(
        f"Previously completed: {len(records):,}"
    )

    print(f"Pending: {len(pending):,}")

    print(f"Output: {output_path}")

    ################################
    # Checkpoint helper
    ################################

    def save_checkpoint():

        if not records:
            return

        checkpoint = pd.DataFrame(
            list(records.values())
        )

        checkpoint = (
            checkpoint
            .sort_values("LOG_ID")
            .reset_index(drop=True)
        )

        checkpoint.to_csv(
            temporary_path,
            index=False
        )

        os.replace(
            temporary_path,
            output_path
        )

    ################################
    # 6. Process individual procedures
    ################################

    progress = tqdm(

        pending,

        desc="ART V4 feature extraction",

        unit="procedure",

        dynamic_ncols=True

    )

    consecutive_errors = 0

    try:

        with open(os.devnull, "w") as quiet:

            for number, log_id in enumerate(
                progress,
                start=1
            ):

                record = {

                    "LOG_ID": log_id,

                    "SQA_version": SQA_VERSION,

                    "ART_selected_channel": None,

                    "ART_selection_status":
                        "Not_assessed",

                    "surgery_minutes": np.nan,

                    "INVP1_available": None,

                    "GE_ART_available": None,

                    "INVP1_observed_sec": np.nan,

                    "GE_ART_observed_sec": np.nan,

                    "INVP1_coverage_pct": np.nan,

                    "GE_ART_coverage_pct": np.nan,

                    "ART_observed_sec": np.nan,

                    "ART_observed_coverage_pct": np.nan,

                    "ART_observed_missing_pct": np.nan,

                    "ART_archive_error_count": 0,

                    "INVP1_error": None,

                    "GE_ART_error": None,

                    "ART_feature_error": None,

                    "error": None,

                    **empty_features

                }

                processing_errors = []

                try:

                    files = grouped.get_group(
                        log_id
                    )

                    ################################
                    # 7. Validate surgical boundaries
                    ################################

                    in_values = (

                        files["IN_OR_DTTM"]
                        .dropna()
                        .unique()

                    )

                    out_values = (

                        files["OUT_OR_DTTM"]
                        .dropna()
                        .unique()

                    )

                    if (
                        len(in_values) != 1
                        or len(out_values) != 1
                    ):

                        raise ValueError(
                            "Inconsistent surgical timestamps"
                        )

                    if (
                        "MRN" in files.columns
                        and files["MRN"].nunique() != 1
                    ):

                        raise ValueError(
                            "Inconsistent patient identifier"
                        )

                    boundaries = (
                        standardise_surgical_timestamps(
                            in_values[0],
                            out_values[0]
                        )
                    )

                    in_or = boundaries["IN_OR_UTC"]

                    out_or = boundaries["OUT_OR_UTC"]

                    surgery_sec = boundaries["surgery_sec"]

                    record["surgery_minutes"] = (
                        surgery_sec / 60
                    )

                    ################################
                    # 8. Fault-tolerant archive loading
                    ################################

                    segments, archive_errors = (
                        load_art_segments_v4(files)
                    )

                    record["ART_archive_error_count"] = (
                        len(archive_errors)
                    )

                    processing_errors.extend([

                        f"{e['filename']}: {e['error']}"

                        for e in archive_errors

                    ])

                    available = set(
                        segments["channel"]
                    )

                    ################################
                    # 9. Independent channel processing
                    ################################

                    channel_intervals = {}

                    for channel in ["INVP1", "GE_ART"]:

                        if channel in available:

                            record[
                                f"{channel}_available"
                            ] = True

                        elif archive_errors:

                            # Channel availability cannot
                            # be completely established.

                            record[
                                f"{channel}_available"
                            ] = None

                        else:

                            record[
                                f"{channel}_available"
                            ] = False

                        ################################
                        # Channel not available
                        ################################

                        if channel not in available:

                            if not archive_errors:

                                record[
                                    f"{channel}_observed_sec"
                                ] = 0.0

                                record[
                                    f"{channel}_coverage_pct"
                                ] = 0.0

                            continue

                        ################################
                        # Apply channel-specific SQA
                        ################################

                        try:

                            with (
                                contextlib.redirect_stdout(
                                    quiet
                                ),

                                contextlib.redirect_stderr(
                                    quiet
                                )
                            ):

                                if channel == "INVP1":

                                    intervals = (
                                        screen_invp1_coverage(

                                            segments.loc[
                                                segments["channel"]
                                                == "INVP1"
                                            ],

                                            in_or,

                                            out_or,

                                            return_intervals=True,

                                            timestamp_aligned=True

                                        )
                                    )

                                else:

                                    intervals, _, _ = (
                                        extract_ge_art_map_intervals(

                                            segments,

                                            in_or,

                                            out_or,

                                            max_gap_sec=0.0,

                                            use_autocorrelation=False

                                        )
                                    )

                            ################################
                            # Validate MAP intervals
                            ################################

                            if not intervals.empty:

                                intervals = (

                                    intervals
                                    .sort_values("start_sec")
                                    .reset_index(drop=True)

                                )

                                starts = intervals[
                                    "start_sec"
                                ].to_numpy()

                                ends = intervals[
                                    "end_sec"
                                ].to_numpy()

                                if (
                                    not np.isfinite(starts).all()
                                    or not np.isfinite(ends).all()
                                ):

                                    raise ValueError(
                                        "Invalid MAP interval boundaries"
                                    )

                                if np.any(ends <= starts):

                                    raise ValueError(
                                        "Nonpositive MAP interval duration"
                                    )

                                if np.any(
                                    starts < -1e-6
                                ) or np.any(
                                    ends > surgery_sec + 1e-6
                                ):

                                    raise ValueError(
                                        "MAP intervals outside surgery"
                                    )

                                if np.any(
                                    starts[1:]
                                    < ends[:-1] - 1e-6
                                ):

                                    raise ValueError(
                                        "Overlapping MAP intervals"
                                    )

                            ################################
                            # Observed MAP duration
                            ################################

                            observed_sec = (

                                float(
                                    intervals[
                                        "duration_sec"
                                    ].sum()
                                )

                                if not intervals.empty

                                else 0.0

                            )

                            if (
                                not np.isfinite(observed_sec)
                                or observed_sec < 0
                                or observed_sec > surgery_sec + 1e-6
                            ):

                                raise ValueError(
                                    "Invalid observed MAP duration"
                                )

                            record[
                                f"{channel}_observed_sec"
                            ] = observed_sec

                            record[
                                f"{channel}_coverage_pct"
                            ] = (

                                100
                                * observed_sec
                                / surgery_sec

                            )

                            ################################
                            # Retain any positive MAP duration
                            ################################

                            if observed_sec > 0:

                                channel_intervals[channel] = (
                                    intervals
                                )

                        except Exception as e:

                            message = (
                                f"{type(e).__name__}: {e}"
                            )

                            record[
                                f"{channel}_error"
                            ] = message

                            processing_errors.append(

                                f"{channel}: {message}"

                            )

                            # Continue processing the other
                            # channel of the same LOG_ID.

                            continue

                    ################################
                    # 10. Select channel with best coverage
                    ################################

                    selected = None

                    if channel_intervals:

                        selected = max(

                            channel_intervals,

                            key=lambda channel: (

                                record[
                                    f"{channel}_observed_sec"
                                ],

                                channel == "GE_ART"

                            )

                        )

                        if len(channel_intervals) == 2:

                            status = "Both_pass"

                        else:

                            status = f"{selected}_only_pass"

                    elif processing_errors:

                        status = "Processing_error"

                    elif not available:

                        status = "No_ART_channel"

                    else:

                        status = "Neither_pass"

                    record["ART_selected_channel"] = (
                        selected
                    )

                    record["ART_selection_status"] = (
                        status
                    )

                    ################################
                    # 11. Selected channel MAP coverage
                    ################################

                    if selected is not None:

                        selected_sec = record[
                            f"{selected}_observed_sec"
                        ]

                        record["ART_observed_sec"] = (
                            selected_sec
                        )

                        record[
                            "ART_observed_coverage_pct"
                        ] = (

                            100
                            * selected_sec
                            / surgery_sec

                        )

                        record[
                            "ART_observed_missing_pct"
                        ] = (

                            100

                            - record[
                                "ART_observed_coverage_pct"
                            ]

                        )

                    elif not processing_errors:

                        record["ART_observed_sec"] = 0.0

                        record[
                            "ART_observed_coverage_pct"
                        ] = 0.0

                        record[
                            "ART_observed_missing_pct"
                        ] = 100.0

                    ################################
                    # 12. Extract available ART predictors
                    ################################

                    if selected is not None:

                        try:

                            features = (
                                extract_ge_art_interval_features(

                                    channel_intervals[selected],

                                    surgery_sec=surgery_sec,

                                    min_event_sec=60.0

                                )
                            )

                            ################################
                            # Retain independent predictors
                            ################################

                            for feature_name in empty_features:

                                value = features.get(
                                    feature_name,
                                    np.nan
                                )

                                record[feature_name] = (

                                    float(value)

                                    if pd.notna(value)
                                    and np.isfinite(value)

                                    else np.nan

                                )

                        except Exception as e:

                            message = (
                                f"{type(e).__name__}: {e}"
                            )

                            record[
                                "ART_feature_error"
                            ] = message

                            processing_errors.append(

                                f"Feature extraction: {message}"

                            )

                            # Preserve the selected channel,
                            # coverage and any successfully
                            # extracted predictors.

                    ################################
                    # Record processing limitations
                    ################################

                    record["error"] = (

                        " | ".join(processing_errors)

                        if processing_errors

                        else None

                    )

                    if status == "Processing_error":

                        consecutive_errors += 1

                    else:

                        consecutive_errors = 0

                ################################
                # Procedure-level exception
                ################################

                except Exception as e:

                    message = (
                        f"{type(e).__name__}: {e}"
                    )

                    processing_errors.append(message)

                    record["error"] = (
                        " | ".join(processing_errors)
                    )

                    if record[
                        "ART_selected_channel"
                    ] is None:

                        record[
                            "ART_selection_status"
                        ] = "Processing_error"

                    # Do not reset previously extracted
                    # predictors or selected channel.

                    consecutive_errors += 1

                    tqdm.write(
                        f"Error {log_id}: {e}"
                    )

                ################################
                # 13. Checkpoint and progress
                ################################

                records[log_id] = record

                progress.set_postfix({

                    "completed":

                        f"{len(records)}/{len(all_ids)}",

                    "selected":

                        record["ART_selected_channel"]
                        or "None",

                    "coverage":

                        f"{record['ART_observed_coverage_pct']:.2f}%",

                    "status":

                        record["ART_selection_status"]

                })

                if (
                    number % checkpoint_every == 0
                    or log_id in priority_ids
                ):

                    save_checkpoint()

                if consecutive_errors >= 10:

                    tqdm.write(
                        "Stopped after 10 consecutive processing errors."
                    )

                    break

    finally:

        save_checkpoint()

    ################################
    # 14. Final extraction summary
    ################################

    result = pd.DataFrame(
        list(records.values())
    )

    if result.empty:

        return result

    result = (

        result
        .sort_values("LOG_ID")
        .reset_index(drop=True)

    )

    print("\nART selection status:")

    print(

        result["ART_selection_status"]
        .value_counts(dropna=False)

    )

    print("\nSelected ART channels:")

    print(

        result["ART_selected_channel"]
        .value_counts(dropna=False)

    )

    print("\nAvailable ART features:")

    print(

        result[
            list(empty_features)
        ].notna().sum()

    )

    ################################
    # Processing limitations
    ################################

    issue_mask = (

        result["error"].notna()

        & result["error"].astype(str).str.strip().ne("")

    )

    print("\nProcedures with processing limitations:")

    print(

        result.loc[
            issue_mask,

            [
                "LOG_ID",
                "ART_selection_status",
                "ART_selected_channel",
                "error"
            ]

        ].to_string(index=False)

    )

    print(
        f"\nCompleted: {len(result):,}/{len(all_ids):,}"
    )

    print(f"Output: {output_path}")

    ################################
    # 15. Finalise full cohort predictors
    ################################

    if (
        test_limit is None
        and len(records) == len(all_ids)
    ):

        finalise_art_features()

    return result



def finalise_art_features():

    output_dir = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v4"
    )

    input_path = output_dir / "ART_features.csv"
    output_path = output_dir / "ART_features_final.csv"

    df_art = pd.read_csv(
        input_path,
        dtype={"LOG_ID": str}
    )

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

    EVENT_FEATURES = [
        "num_hypo_events_65",
        "num_hypo_events_55",
        "len_hypo_event_avg_65",
        "len_hypo_event_avg_55"
    ]

    if df_art["LOG_ID"].duplicated().any():

        raise ValueError("Duplicated LOG_IDs")

    ################################
    # GE_ART event assessment limitation
    ################################

    ge_art_mask = (
        df_art["ART_selected_channel"] == "GE_ART"
    )

    df_art.loc[
        ge_art_mask,
        EVENT_FEATURES
    ] = np.nan

    ################################
    # Preserve individually valid features
    ################################

    df_art[ART_FEATURES] = (
        df_art[ART_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
    )

    df_art["ART_available_features"] = (
        df_art[ART_FEATURES].notna().sum(axis=1)
    )

    ################################
    # Document event assessment policy
    ################################

    df_art["ART_event_features_status"] = (
        "No_valid_MAP"
    )

    df_art.loc[
        ge_art_mask,
        "ART_event_features_status"
    ] = "Excluded_GE_ART_recording_gaps"

    df_art.loc[
        df_art["ART_selected_channel"] == "INVP1",
        "ART_event_features_status"
    ] = "Retained_INVP1_V3"

    ################################
    # Final summary
    ################################

    print("\nFinal ART feature availability:")

    print(
        df_art[ART_FEATURES].notna().sum()
    )

    print("\nAvailable predictors per LOG_ID:")

    print(
        df_art["ART_available_features"]
        .value_counts()
        .sort_index()
    )

    print("\nFeature availability by channel:")

    print(
        pd.crosstab(
            df_art["ART_selected_channel"].fillna("None"),
            df_art["ART_available_features"]
        )
    )

    print(f"\nTotal LOG_IDs: {len(df_art):,}")

    df_art.to_csv(output_path, index=False)

    print(f"\nExported: {output_path}")

    return df_art


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test-limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    compile_art_features(
        test_limit=args.test_limit
    )