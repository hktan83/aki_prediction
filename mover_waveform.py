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
    load_art_segments_for_screening,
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

    output_dir = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v3"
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

    ################################
    # 2. Initialise feature columns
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
    # 3. Load aligned inventory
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
    # 4. Prioritise known validation cases
    ################################

    priority_ids = [

        # GE_ART cases
        "278a881bcabf19b7",
        "d1fc26017be3cc30",

        # Both channels available
        "9ecc1889cb4ac438",

        # INVP1 cases
        "b2b13eb7d3f43fad",
        "3ffd6e623857e62e"

    ]

    all_ids = (
        [
            i for i in priority_ids
            if i in grouped.groups
        ]
        +
        [
            i for i in all_ids
            if i not in priority_ids
        ]
    )

    if test_limit is not None:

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
            "ART_v3_no_autocorrelation"
        ).all():

            raise ValueError(
                "Checkpoint SQA version mismatch"
            )

        records = {
            r["LOG_ID"]: r
            for r in previous.to_dict("records")
        }

    pending = [
        i for i in all_ids
        if i not in records
    ]

    print(f"\nTotal LOG_IDs: {len(all_ids):,}")
    print(f"Previously completed: {len(records):,}")
    print(f"Pending: {len(pending):,}")
    print(f"Output: {output_path}")

    def save_checkpoint():

        if not records:
            return

        checkpoint = pd.DataFrame(
            list(records.values())
        )

        checkpoint = checkpoint.sort_values(
            "LOG_ID"
        ).reset_index(drop=True)

        checkpoint.to_csv(
            temporary_path,
            index=False
        )

        os.replace(
            temporary_path,
            output_path
        )

    ################################
    # 6. Process procedures
    ################################

    progress = tqdm(
        pending,
        desc="ART feature extraction",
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

                    "SQA_version":
                        "ART_v3_no_autocorrelation",

                    "ART_selected_channel": None,
                    "ART_selection_status": "Not_assessed",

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

                    "error": None,

                    **empty_features

                }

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
                    # 8. Decode only once
                    ################################

                    segments = (
                        load_art_segments_for_screening(
                            files
                        )
                    )

                    available = set(
                        segments["channel"]
                    )

                    record["INVP1_available"] = (
                        "INVP1" in available
                    )

                    record["GE_ART_available"] = (
                        "GE_ART" in available
                    )

                    invp1 = pd.DataFrame()
                    ge_art = pd.DataFrame()

                    ################################
                    # 9. Apply channel specific SQA
                    ################################

                    with (
                        contextlib.redirect_stdout(quiet),
                        contextlib.redirect_stderr(quiet)
                    ):

                        if "INVP1" in available:

                            invp1 = screen_invp1_coverage(
                                segments.loc[
                                    segments["channel"] == "INVP1"
                                ],
                                in_or,
                                out_or,
                                return_intervals=True
                            )

                        if "GE_ART" in available:

                            ge_art, _, _ = (
                                extract_ge_art_map_intervals(
                                    segments,
                                    in_or,
                                    out_or,
                                    max_gap_sec=0.0,
                                    use_autocorrelation=False
                                )
                            )

                    ################################
                    # 10. Calculate observed coverage
                    ################################

                    invp1_sec = (
                        float(invp1["duration_sec"].sum())
                        if not invp1.empty
                        else 0.0
                    )

                    ge_art_sec = (
                        float(ge_art["duration_sec"].sum())
                        if not ge_art.empty
                        else 0.0
                    )

                    for seconds in [
                        invp1_sec,
                        ge_art_sec
                    ]:

                        if (
                            not np.isfinite(seconds)
                            or seconds < 0
                            or seconds > surgery_sec + 1e-6
                        ):

                            raise ValueError(
                                "Invalid observed MAP duration"
                            )

                    record["INVP1_observed_sec"] = invp1_sec
                    record["GE_ART_observed_sec"] = ge_art_sec

                    record["INVP1_coverage_pct"] = (
                        100 * invp1_sec / surgery_sec
                    )

                    record["GE_ART_coverage_pct"] = (
                        100 * ge_art_sec / surgery_sec
                    )

                    ################################
                    # 11. Select the better channel
                    ################################

                    selected = None

                    if invp1_sec > 0 and ge_art_sec > 0:

                        status = "Both_pass"

                        selected = (
                            "INVP1"
                            if invp1_sec > ge_art_sec
                            else "GE_ART"
                        )

                    elif invp1_sec > 0:

                        selected = "INVP1"
                        status = "INVP1_only_pass"

                    elif ge_art_sec > 0:

                        selected = "GE_ART"
                        status = "GE_ART_only_pass"

                    elif not available:

                        status = "No_ART_channel"

                    else:

                        status = "Neither_pass"

                    record["ART_selected_channel"] = selected
                    record["ART_selection_status"] = status

                    selected_sec = max(
                        invp1_sec,
                        ge_art_sec
                    )

                    record["ART_observed_sec"] = selected_sec

                    record["ART_observed_coverage_pct"] = (
                        100 * selected_sec / surgery_sec
                    )

                    record["ART_observed_missing_pct"] = (
                        100
                        - record["ART_observed_coverage_pct"]
                    )

                    ################################
                    # 12. Extract the same 15 features
                    ################################

                    if selected is not None:

                        intervals = (
                            invp1
                            if selected == "INVP1"
                            else ge_art
                        )

                        intervals = intervals.sort_values(
                            "start_sec"
                        )

                        starts = intervals[
                            "start_sec"
                        ].to_numpy()

                        ends = intervals[
                            "end_sec"
                        ].to_numpy()

                        if np.any(
                            starts[1:] < ends[:-1] - 1e-6
                        ):

                            raise ValueError(
                                "Overlapping MAP intervals"
                            )

                        features = (
                            extract_ge_art_interval_features(
                                intervals,
                                surgery_sec=surgery_sec,
                                min_event_sec=60.0
                            )
                        )

                        if set(features) != set(empty_features):

                            raise ValueError(
                                "Unexpected ART feature columns"
                            )

                        if not np.isfinite(
                            list(features.values())
                        ).all():

                            raise ValueError(
                                "Nonfinite ART features"
                            )

                        record.update(features)

                    consecutive_errors = 0

                except Exception as e:

                    record.update(empty_features)

                    record["ART_selected_channel"] = None

                    record["ART_selection_status"] = (
                        "Processing_error"
                    )

                    record["error"] = (
                        f"{type(e).__name__}: {e}"
                    )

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
                        record["ART_selected_channel"] or "None",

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
                        "Stopped after 10 consecutive errors."
                    )

                    break

    finally:

        save_checkpoint()

    ################################
    # 14. Final summary
    ################################

    result = pd.DataFrame(
        list(records.values())
    )

    if result.empty:
        return result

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
        result[list(empty_features)]
        .notna()
        .sum()
    )

    print("\nProcessing errors:")

    print(
        result.loc[
            result["ART_selection_status"]
            == "Processing_error",
            ["LOG_ID", "error"]
        ].to_string(index=False)
    )

    print(f"\nOutput: {output_path}")

    return result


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