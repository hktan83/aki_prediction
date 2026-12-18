"""MOVER waveform research diagnostics, not the production pipeline.

First investigation: GE_ART rejection audit using the frozen ART registry.
The existing validation module is a temporary dependency until its production
functions are moved into mover_waveform.py. No thresholds are changed.
"""

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from tqdm import tqdm

from config import *

from mover_waveform_validation import (
    load_art_segments_for_screening, assess_ge_art_fragment, extract_ge_art_map_intervals, screen_invp1_coverage
)

from waveform_decode import (standardise_mover_timestamp, parse_mover_filename_timestamp, standardise_surgical_timestamps)


BASE = Path(WAVEFORM_VALIDATION_DIR_M)
REGISTRY = Path(CSV_M_ART_CHANNEL_SELECTION)

STAGES = (
    "01_decoded", "02_intraoperative", "03_valid_fragment",
    "04_no_sentinel", "05_no_saturation", "06_finite_pressure",
    "07_not_near_zero", "08_not_flatline", "09_autocorrelation",
    "10_pressure_plausibility", "11_adapted_jsqi", "12_observed_MAP",
)
REJECTION_STAGE = {
    "Invalid_sampling_rate": 2, "Outside_surgery": 1,
    "Empty_fragment": 1, "Invalid_fragment": 2,
    "Digital_sentinel": 3, "Suspected_saturation": 4,
    "Nonfinite_pressure": 5, "Near_zero": 6, "Flatline": 7,
    "Low_autocorrelation": 8, "Pressure_plausibility": 9,
    "Beat_quality_failure": 10, "Fragment_quality_failure": 10,
    "Nonfinite_MAP": 11,
}
REASONS = tuple(REJECTION_STAGE)


def utc_timestamp(value):
    value = pd.Timestamp(value)
    if pd.isna(value):
        raise ValueError("Missing surgical timestamp")
    if value.tzinfo is None:
        value = value.tz_localize("America/Los_Angeles")
    return value.tz_convert("UTC")


def audit_ge_art(df_segments, in_or, out_or):
    """Count first rejection reasons and cumulative fragment retention.

    Fragment seconds are nominal (samples / declared Hz), not unique time.
    Only the final MAP stage uses the production overlap handling.
    Q1-Q9 failure counts can overlap; None is not assessable.
    """
    in_or, out_or = utc_timestamp(in_or), utc_timestamp(out_or)
    surgery_sec = (out_or - in_or).total_seconds()
    if surgery_sec <= 0:
        raise ValueError("Invalid surgical duration")

    df = df_segments.loc[df_segments["channel"].eq("GE_ART")].sort_values(
        "timestamp", kind="stable"
    )
    counts, seconds = Counter(), Counter()
    reason_counts, reason_seconds = Counter(), Counter()
    q_assessed, q_failed = Counter(), Counter()
    q_assessed_sec, q_failed_sec = Counter(), Counter()
    accepted_complete = accepted_incomplete = 0
    accepted_complete_sec = accepted_incomplete_sec = 0.0

    for row in df.itertuples(index=False):
        fs = float(row.sample_rate_hz)
        raw = np.asarray(row.raw_values, dtype=float)
        valid_fs = np.isfinite(fs) and fs > 0
        duration = len(raw) / fs if valid_fs else 0.0
        start = (row.timestamp - in_or).total_seconds()
        end = start + duration
        reason = None

        # Match the existing production interval eligibility rules.
        if not valid_fs:
            reason = "Invalid_sampling_rate"
        elif start < 0 or end > surgery_sec:
            reason = "Outside_surgery"
        elif end <= start:
            reason = "Empty_fragment"
        else:
            quality = assess_ge_art_fragment(raw, fs, row.gain_corrected, row.offset)
            for i in range(1, 10):
                q = f"Q{i}"
                flag = quality[q]
                if flag is not None:
                    q_assessed[q] += 1
                    q_assessed_sec[q] += duration
                    if bool(flag):
                        q_failed[q] += 1
                        q_failed_sec[q] += duration
            if quality["status"] == "Rejected":
                reason = quality["rejection_reason"]
                if reason not in REJECTION_STAGE:
                    raise ValueError(f"Unexpected rejection reason: {reason}")
            elif not np.isfinite(quality["MAP"]):
                reason = "Nonfinite_MAP"
            elif quality["status"] == "Accepted_complete":
                accepted_complete += 1
                accepted_complete_sec += duration
            elif quality["status"] == "Accepted_incomplete":
                accepted_incomplete += 1
                accepted_incomplete_sec += duration
            else:
                raise ValueError(f"Unexpected SQA status: {quality['status']}")

        if reason is None:
            stop = 11  # all pre-overlap stages passed
        else:
            reason_counts[reason] += 1
            reason_seconds[reason] += duration
            stop = REJECTION_STAGE[reason]
            # Invalid sampling rate cannot establish intraoperative membership.
            if reason == "Invalid_sampling_rate":
                stop = 1
        for stage in STAGES[:stop]:
            counts[stage] += 1
            seconds[stage] += duration

    # Independently reproduce the registry's final observed MAP coverage.
    # This repeats SQA on the sampled procedures, but avoids copying the
    # production interval/overlap algorithm into the test program.
    observed, _, actual_surgery_sec = extract_ge_art_map_intervals(
        df, in_or=in_or, out_or=out_or, max_gap_sec=0.0
    )
    if not np.isclose(surgery_sec, actual_surgery_sec):
        raise ValueError("Surgical duration mismatch")
    counts[STAGES[-1]] = len(observed)
    seconds[STAGES[-1]] = float(observed["duration_sec"].sum())
    observed_sec = seconds[STAGES[-1]]
    if sum(reason_counts.values()) + accepted_complete + accepted_incomplete != len(df):
        raise AssertionError("Fragment accounting mismatch")

    result = {
        "surgery_sec": surgery_sec,
        "observed_MAP_sec": observed_sec,
        "observed_MAP_coverage_pct": 100 * observed_sec / surgery_sec,
        "accepted_complete_fragments": accepted_complete,
        "accepted_incomplete_fragments": accepted_incomplete,
        "accepted_complete_nominal_sec": accepted_complete_sec,
        "accepted_incomplete_nominal_sec": accepted_incomplete_sec,
    }
    for stage in STAGES:
        result[f"{stage}_fragments"] = counts[stage]
        result[f"{stage}_sec"] = seconds[stage]
    for reason in REASONS:
        result[f"reject_{reason}_fragments"] = reason_counts[reason]
        result[f"reject_{reason}_sec"] = reason_seconds[reason]
    for i in range(1, 10):
        q = f"Q{i}"
        result[f"{q}_assessed"] = q_assessed[q]
        result[f"{q}_failed"] = q_failed[q]
        result[f"{q}_assessed_sec"] = q_assessed_sec[q]
        result[f"{q}_failed_sec"] = q_failed_sec[q]
    return result


def atomic_csv(df, path):
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def summarize(df, output_dir):
    valid = df.loc[df["audit_status"].eq("Completed")]
    stage_rows, reason_rows, q_rows = [], [], []
    for group, g in valid.groupby("group", sort=False):
        base_n = g[f"{STAGES[0]}_fragments"].sum()
        base_s = g[f"{STAGES[0]}_sec"].sum()
        for stage in STAGES:
            n = g[f"{stage}_fragments"].sum()
            sec = g[f"{stage}_sec"].sum()
            stage_rows.append({
                "group": group, "stage": stage, "audited_LOG_IDs": len(g),
                "LOG_IDs_remaining": int(g[f"{stage}_fragments"].gt(0).sum()),
                "fragments_or_intervals": int(n), "duration_min": sec / 60,
                "fragment_retention_pct": 100 * n / base_n if base_n else np.nan,
                "duration_retention_pct": 100 * sec / base_s if base_s else np.nan,
                "duration_type": "unique_MAP" if stage == STAGES[-1] else "nominal_fragment",
            })
        for reason in REASONS:
            n = g[f"reject_{reason}_fragments"].sum()
            sec = g[f"reject_{reason}_sec"].sum()
            reason_rows.append({
                "group": group, "reason": reason,
                "LOG_IDs_affected": int(g[f"reject_{reason}_fragments"].gt(0).sum()),
                "rejected_fragments": int(n), "rejected_nominal_min": sec / 60,
                "pct_all_decoded_fragments": 100 * n / base_n if base_n else np.nan,
            })
        for i in range(1, 10):
            q = f"Q{i}"
            assessed = g[f"{q}_assessed"].sum()
            failed = g[f"{q}_failed"].sum()
            q_rows.append({
                "group": group, "criterion": q,
                "assessed_fragments": int(assessed), "failed_fragments": int(failed),
                "failed_pct_of_assessed": 100 * failed / assessed if assessed else np.nan,
                "LOG_IDs_affected": int(g[f"{q}_failed"].gt(0).sum()),
                "failed_nominal_min": g[f"{q}_failed_sec"].sum() / 60,
            })
    for name, rows in [("stage_summary", stage_rows), ("rejection_summary", reason_rows), ("jsqi_summary", q_rows)]:
        table = pd.DataFrame(rows)
        atomic_csv(table, output_dir / f"GE_ART_{name}.csv")
        print(f"\n{name}:\n{table.round(3).to_string(index=False)}")
    print("\nAudit status:\n", df.groupby(["group", "audit_status"]).size().to_string())
    if not valid.empty:
        print("\nRegistry agreement:\n", valid.groupby(["group", "registry_match"]).size().to_string())


def investigate_ge_art_rejection(n_failed=100, n_passed=20, random_state=42):
    registry = pd.read_csv(REGISTRY, dtype={"LOG_ID": str})
    if registry["LOG_ID"].duplicated().any():
        raise ValueError("Duplicate LOG_IDs in ART registry")
    samples = []
    for status, n in [("No_valid_MAP", n_failed), ("Pass", n_passed)]:
        pool = registry.loc[registry["GE_ART_status"].eq(status)].sort_values("LOG_ID")
        if len(pool) < n:
            raise ValueError(f"Only {len(pool)} candidates for {status}; requested {n}")
        print(f"{status}: {len(pool):,} candidates; sampling {n}")
        samples.append(pool.sample(n=n, random_state=random_state).assign(group=status))
    sample = pd.concat(samples, ignore_index=True)
    output_dir = BASE / "GE_ART_rejection_audit" / f"failed{n_failed}_passed{n_passed}_seed{random_state}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "GE_ART_procedure_audit.csv"
    records = {}
    if output_path.exists():
        old = pd.read_csv(output_path, dtype={"LOG_ID": str})
        if old["LOG_ID"].duplicated().any():
            raise ValueError("Duplicate checkpoint IDs")
        if not set(old["LOG_ID"]).issubset(set(sample["LOG_ID"])):
            raise ValueError("Checkpoint does not match sampled cohort")
        records = {r["LOG_ID"]: r for r in old.to_dict("records")}

    aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    aligned = aligned.loc[aligned["LOG_ID"].notna()].copy()
    aligned["LOG_ID"] = aligned["LOG_ID"].astype(str)
    grouped = aligned.groupby("LOG_ID", sort=False)
    pending = sample.loc[~sample["LOG_ID"].isin(records)]
    print(f"Resuming: {len(records)} completed, {len(pending)} pending")

    try:
        for row in tqdm(pending.itertuples(index=False), total=len(pending), desc="GE_ART rejection audit", unit="procedure"):
            record = {"LOG_ID": row.LOG_ID, "group": row.group,
                      "recording_type": row.recording_type,
                      "registry_GE_ART_observed_sec": row.GE_ART_observed_sec,
                      "registry_GE_ART_coverage_pct": row.GE_ART_coverage_pct,
                      "audit_status": "Error", "error": None}
            try:
                files = grouped.get_group(row.LOG_ID)
                timestamps = []
                for col in ("IN_OR_DTTM", "OUT_OR_DTTM"):
                    values = pd.to_datetime(files[col], errors="coerce").dropna().unique()
                    if len(values) != 1:
                        raise ValueError(f"Inconsistent {col}")
                    timestamps.append(utc_timestamp(values[0]))
                segments = load_art_segments_for_screening(files)
                record.update(audit_ge_art(segments, *timestamps))
                record["registry_match"] = bool(np.isclose(
                    record["observed_MAP_sec"], row.GE_ART_observed_sec,
                    rtol=0, atol=1e-6
                ))
                record["audit_status"] = "Completed"
                if not record["registry_match"]:
                    tqdm.write(f"Registry mismatch: {row.LOG_ID}")
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                tqdm.write(f"Error {row.LOG_ID}: {record['error']}")
            records[row.LOG_ID] = record
            atomic_csv(pd.DataFrame(records.values()), output_path)
    finally:
        if records:
            atomic_csv(pd.DataFrame(records.values()), output_path)
    result = pd.DataFrame(records.values())
    if not result.empty:
        summarize(result, output_dir)
    print(f"\nOutput: {output_dir}")
    return result


def inspect_ge_art_surgical_alignment():

    ################################
    # 1. Load previous audit cohort
    ################################

    audit_dir = (
        BASE
        / "GE_ART_rejection_audit"
        / "failed100_passed20_seed42"
    )

    df_audit = pd.read_csv(
        audit_dir / "GE_ART_procedure_audit.csv",
        dtype={"LOG_ID": str}
    )

    df_audit = df_audit.loc[
        df_audit["audit_status"] == "Completed"
    ].copy()

    output_dir = (
        BASE / "GE_ART_surgical_alignment"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    grouped = df_aligned.groupby("LOG_ID")

    records = []
    archive_records = []

    categories = [
        "Before_surgery",
        "After_surgery",
        "Overlap_IN_OR",
        "Overlap_OUT_OR",
        "Overlap_both",
        "Within_surgery"
    ]

    ################################
    # 2. Inspect each procedure
    ################################

    for row in tqdm(
        df_audit.itertuples(index=False),
        total=len(df_audit),
        desc="GE_ART surgical alignment",
        unit="procedure"
    ):

        log_id = row.LOG_ID

        try:

            df_files = grouped.get_group(
                log_id
            ).copy()

            timestamps = []

            for col in [
                "IN_OR_DTTM",
                "OUT_OR_DTTM"
            ]:

                values = (
                    pd.to_datetime(df_files[col])
                    .dropna()
                    .unique()
                )

                if len(values) != 1:

                    raise ValueError(
                        f"Inconsistent {col}"
                    )

                timestamps.append(
                    utc_timestamp(values[0])
                )

            in_or, out_or = timestamps

            surgery_sec = (
                out_or - in_or
            ).total_seconds()

            if surgery_sec <= 0:

                raise ValueError(
                    "Invalid surgical duration"
                )

            ################################
            # 3. Decode original GE_ART
            ################################

            df = load_art_segments_for_screening(
                df_files
            )

            df = df.loc[
                df["channel"] == "GE_ART"
            ].copy()

            if df.empty:

                raise ValueError(
                    "No GE_ART fragments"
                )

            df["duration_sec"] = (
                df["raw_values"].map(len)
                / df["sample_rate_hz"]
            )

            df = df.loc[
                np.isfinite(df["duration_sec"])
                & (df["duration_sec"] > 0)
                & (df["sample_rate_hz"] > 0)
            ].copy()

            if df.empty:

                raise ValueError(
                    "No valid fragment durations"
                )

            ################################
            # 4. Determine fragment intervals
            ################################

            df["start_sec"] = (
                df["timestamp"] - in_or
            ).dt.total_seconds()

            df["end_sec"] = (
                df["start_sec"]
                + df["duration_sec"]
            )

            df["end_timestamp"] = (
                df["timestamp"]
                + pd.to_timedelta(
                    df["duration_sec"],
                    unit="s"
                )
            )

            ################################
            # 5. Classify surgical alignment
            ################################

            conditions = [

                # Entire fragment before surgery
                df["end_sec"] <= 0,

                # Entire fragment after surgery
                df["start_sec"] >= surgery_sec,

                # Crosses both surgical boundaries
                (df["start_sec"] < 0)
                & (df["end_sec"] > surgery_sec),

                # Crosses IN_OR boundary
                (df["start_sec"] < 0)
                & (df["end_sec"] > 0),

                # Crosses OUT_OR boundary
                (df["start_sec"] < surgery_sec)
                & (df["end_sec"] > surgery_sec)
            ]

            df["alignment"] = np.select(
                conditions,
                [
                    "Before_surgery",
                    "After_surgery",
                    "Overlap_both",
                    "Overlap_IN_OR",
                    "Overlap_OUT_OR"
                ],
                default="Within_surgery"
            )

            ################################
            # 6. Quantify excluded durations
            ################################

            df["outside_sec"] = (
                np.maximum(
                    0,
                    np.minimum(df["end_sec"], 0)
                    - df["start_sec"]
                )
                +
                np.maximum(
                    0,
                    df["end_sec"]
                    - np.maximum(
                        df["start_sec"],
                        surgery_sec
                    )
                )
            )

            df["inside_sec"] = (
                np.maximum(
                    0,
                    np.minimum(
                        df["end_sec"],
                        surgery_sec
                    )
                    - np.maximum(
                        df["start_sec"],
                        0
                    )
                )
            )

            ################################
            # 7. Procedure-level summary
            ################################

            excluded = df.loc[
                df["alignment"] != "Within_surgery"
            ]

            record = {
                "LOG_ID": log_id,
                "group": row.group,

                "IN_OR_UTC": in_or,
                "OUT_OR_UTC": out_or,

                "surgery_minutes":
                    surgery_sec / 60,

                "earliest_XML_timestamp":
                    df["timestamp"].min(),

                "latest_XML_end_timestamp":
                    df["end_timestamp"].max(),

                "earliest_XML_relative_min":
                    df["start_sec"].min() / 60,

                "latest_XML_relative_OUT_OR_min":
                    (
                        df["end_sec"].max()
                        - surgery_sec
                    ) / 60,

                "total_fragments": len(df),

                "total_nominal_min":
                    df["duration_sec"].sum() / 60,

                "outside_surgery_fragments":
                    len(excluded),

                "excluded_nominal_min":
                    excluded["duration_sec"].sum()
                    / 60,

                "actual_outside_nominal_min":
                    df["outside_sec"].sum() / 60,

                "recoverable_boundary_nominal_sec":
                    excluded["inside_sec"].sum(),

                "previous_rejected_fragments":
                    row.reject_Outside_surgery_fragments,

                "audit_match":
                    len(excluded)
                    == row.reject_Outside_surgery_fragments,

                "status": "Completed",
                "error": None
            }

            for category in categories:

                subset = df.loc[
                    df["alignment"] == category
                ]

                record[
                    f"{category}_fragments"
                ] = len(subset)

                record[
                    f"{category}_minutes"
                ] = (
                    subset["duration_sec"].sum()
                    / 60
                )

            ################################
            # 8. Archive timestamp comparison
            ################################

            local_archive_records = []

            for filename, subset in df.groupby(
                "filename"
            ):

                metadata = df_files.loc[
                    df_files["filename"] == filename
                ]

                archive_start = pd.to_datetime(
                    metadata["waveform_start"].iloc[0]
                )

                archive_end = pd.to_datetime(
                    metadata["waveform_end"].iloc[0]
                )

                xml_start = (
                    subset["timestamp"].min()
                )

                xml_end = (
                    subset["end_timestamp"].max()
                )

                local_archive_records.append({

                    "LOG_ID": log_id,

                    "group": row.group,

                    "filename": filename,

                    "archive_start": archive_start,
                    "archive_end": archive_end,

                    "XML_start": xml_start,
                    "XML_end": xml_end,

                    "start_difference_sec":
                        (
                            xml_start - archive_start
                        ).total_seconds(),

                    "end_difference_sec":
                        (
                            xml_end - archive_end
                        ).total_seconds(),

                    "archive_relative_IN_OR_min":
                        (
                            archive_start - in_or
                        ).total_seconds() / 60,

                    "archive_relative_OUT_OR_min":
                        (
                            archive_end - out_or
                        ).total_seconds() / 60,

                    "XML_before_surgery_min":
                        subset.loc[
                            subset["alignment"]
                            == "Before_surgery",
                            "duration_sec"
                        ].sum() / 60,

                    "XML_after_surgery_min":
                        subset.loc[
                            subset["alignment"]
                            == "After_surgery",
                            "duration_sec"
                        ].sum() / 60
                })

            archive_records.extend(
                local_archive_records
            )

            records.append(record)

        except Exception as e:

            records.append({
                "LOG_ID": log_id,
                "group": row.group,
                "status": "Error",
                "error": f"{type(e).__name__}: {e}"
            })

            tqdm.write(
                f"Error {log_id}: {e}"
            )

    ################################
    # 9. Generate summary
    ################################

    df_details = pd.DataFrame(records)

    df_archives = pd.DataFrame(
        archive_records
    )

    valid = df_details.loc[
        df_details["status"] == "Completed"
    ]

    summary_records = []

    for group, subset in valid.groupby("group"):

        total = subset["total_fragments"].sum()

        for category in categories:

            n = subset[
                f"{category}_fragments"
            ].sum()

            duration = subset[
                f"{category}_minutes"
            ].sum()

            summary_records.append({

                "group": group,

                "alignment": category,

                "LOG_IDs_affected":
                    subset[
                        f"{category}_fragments"
                    ].gt(0).sum(),

                "fragments": n,

                "duration_min": duration,

                "fragment_pct":
                    100 * n / total
                    if total else np.nan
            })

    df_summary = pd.DataFrame(
        summary_records
    )

    ################################
    # 10. Export diagnostic results
    ################################

    atomic_csv(
        df_details,
        output_dir / "GE_ART_alignment_details.csv"
    )

    atomic_csv(
        df_archives,
        output_dir / "GE_ART_archive_timestamps.csv"
    )

    atomic_csv(
        df_summary,
        output_dir / "GE_ART_alignment_summary.csv"
    )

    print("\nSurgical alignment summary:")

    print(
        df_summary.round(3).to_string(index=False)
    )

    print("\nInvestigation status:")

    print(
        df_details.groupby(
            ["group", "status"]
        ).size()
    )

    if not valid.empty:

        print("\nAgreement with previous audit:")

        print(
            valid.groupby(
                ["group", "audit_match"]
            ).size()
        )

        print("\nExcluded duration per procedure:")

        print(
            valid.groupby("group")[
                [
                    "excluded_nominal_min",
                    "actual_outside_nominal_min",
                    "recoverable_boundary_nominal_sec"
                ]
            ].describe().round(3).to_string()
        )

    if not df_archives.empty:

        print("\nArchive and XML timestamp differences:")

        print(
            df_archives[
                [
                    "start_difference_sec",
                    "end_difference_sec"
                ]
            ].describe().round(3)
        )

        print("\nLargest absolute start discrepancies:")

        indices = (
            df_archives["start_difference_sec"]
            .abs()
            .nlargest(10)
            .index
        )

        print(
            df_archives.loc[
                indices,
                [
                    "LOG_ID",
                    "filename",
                    "start_difference_sec",
                    "end_difference_sec"
                ]
            ].round(3).to_string(index=False)
        )

    print(f"\nOutput: {output_dir}")

    return df_details, df_archives, df_summary



def inspect_archive_timezone():

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    columns = [
        "IN_OR_DTTM",
        "OUT_OR_DTTM",
        "waveform_start",
        "waveform_end"
    ]

    print("\nTimestamp data types:")

    print(df[columns].dtypes)

    ################################
    # Compare aligned archive timestamp
    # against original filename timestamp
    ################################

    df = df.drop_duplicates("filename").copy()

    df["filename_timestamp"] = pd.to_datetime(
        df["filename"].str.extract(
            r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{3}Z)"
        )[0],
        format="%Y-%m-%d-%H-%M-%S-%fZ",
        utc=True,
        errors="coerce"
    )

    ################################
    # Interpretation A: stored as UTC
    ################################

    df["archive_as_utc"] = pd.to_datetime(
        df["waveform_start"],
        utc=True
    )

    ################################
    # Interpretation B: stored as Pacific
    ################################

    archive_local = pd.to_datetime(
        df["waveform_start"]
    )

    if archive_local.dt.tz is None:

        df["archive_as_pacific"] = (
            archive_local
            .dt.tz_localize(
                "America/Los_Angeles",
                ambiguous="NaT",
                nonexistent="NaT"
            )
            .dt.tz_convert("UTC")
        )

    else:

        df["archive_as_pacific"] = (
            archive_local.dt.tz_convert("UTC")
        )

    ################################
    # Compare both interpretations
    ################################

    df["difference_utc_sec"] = (
        df["filename_timestamp"]
        - df["archive_as_utc"]
    ).dt.total_seconds()

    df["difference_pacific_sec"] = (
        df["filename_timestamp"]
        - df["archive_as_pacific"]
    ).dt.total_seconds()

    print("\nTimestamp interpretation comparison:")

    print(
        df[
            [
                "difference_utc_sec",
                "difference_pacific_sec"
            ]
        ].describe().round(3)
    )

    print("\nMost frequent UTC discrepancies:")

    print(
        df["difference_utc_sec"]
        .round(3)
        .value_counts(dropna=False)
        .head(10)
    )

    print("\nMost frequent Pacific discrepancies:")

    print(
        df["difference_pacific_sec"]
        .round(3)
        .value_counts(dropna=False)
        .head(10)
    )

    print("\nExamples:")

    print(
        df[
            [
                "filename",
                "waveform_start",
                "filename_timestamp",
                "difference_utc_sec",
                "difference_pacific_sec"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nUnresolved daylight saving timestamps:")

    unresolved = df.loc[
        df["difference_pacific_sec"].isna()
    ]

    print(
        unresolved[
            [
                "filename",
                "waveform_start",
                "waveform_end",
                "filename_timestamp"
            ]
        ].to_string(index=False)
    )


def inspect_timestamp_standardisation():

    ################################
    # 1. Load aligned waveform data
    ################################

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df = df.drop_duplicates("filename").copy()

    ################################
    # 2. Extract original UTC timestamps
    ################################

    df["filename_timestamp_utc"] = (
        parse_mover_filename_timestamp(
            df["filename"]
        )
    )

    ################################
    # 3. Standardise timestamps
    ################################

    df["filename_standardised"] = (
        standardise_mover_timestamp(
            df["filename_timestamp_utc"],
            source="UTC"
        )
    )

    columns = [
        "IN_OR_DTTM",
        "OUT_OR_DTTM",
        "waveform_start",
        "waveform_end"
    ]

    for col in columns:

        df[f"{col}_standardised"] = (
            standardise_mover_timestamp(
                df[col],
                source="Pacific"
            )
        )

    ################################
    # 4. Verify timestamp agreement
    ################################

    df["difference_sec"] = (
        df["filename_standardised"]
        - df["waveform_start_standardised"]
    ).dt.total_seconds()

    print("\nStandardised timestamp data types:")

    print(
        df[
            [
                "filename_standardised",
                "IN_OR_DTTM_standardised",
                "OUT_OR_DTTM_standardised",
                "waveform_start_standardised",
                "waveform_end_standardised"
            ]
        ].dtypes
    )

    print("\nTimestamp agreement:")

    print(
        df["difference_sec"]
        .value_counts(dropna=False)
    )

    print("\nTimestamp difference statistics:")

    print(
        df["difference_sec"].describe()
    )

    ################################
    # 5. Verify daylight saving cases
    ################################

    dst_cases = df.loc[
        df["filename"].str.startswith(
            "c89041c1aead8ee6"
        )
    ]

    print("\nDaylight saving transition cases:")

    print(
        dst_cases[
            [
                "filename",
                "filename_timestamp_utc",
                "filename_standardised",
                "waveform_start_standardised",
                "difference_sec"
            ]
        ].to_string(index=False)
    )

    ################################
    # 6. Overall validation
    ################################

    total = len(df)

    matched = (
        df["difference_sec"] == 0
    ).sum()

    print("\nValidation summary:")

    print(f"Total archives: {total:,}")

    print(f"Matched archives: {matched:,}")

    print(
        f"Agreement: {100 * matched / total:.6f}%"
    )

    print(
        f"Unmatched archives: {total - matched:,}"
    )


def inspect_fragment_timestamp_standardisation():

    ################################
    # 1. Load previous audit cohort
    ################################

    audit_dir = (
        BASE
        / "GE_ART_rejection_audit"
        / "failed100_passed20_seed42"
    )

    df_audit = pd.read_csv(
        audit_dir / "GE_ART_procedure_audit.csv",
        dtype={"LOG_ID": str}
    )

    df_audit = df_audit.loc[
        df_audit["audit_status"] == "Completed"
    ].copy()

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    grouped = df_aligned.groupby("LOG_ID")

    records = []

    ################################
    # 2. Process each LOG_ID
    ################################

    for row in tqdm(
        df_audit.itertuples(index=False),
        total=len(df_audit),
        desc="Fragment timestamp standardisation",
        unit="procedure"
    ):

        log_id = row.LOG_ID

        try:

            df_files = grouped.get_group(
                log_id
            ).copy()

            ################################
            # 3. Surgical timestamps
            ################################

            boundaries = []

            for col in [
                "IN_OR_DTTM",
                "OUT_OR_DTTM"
            ]:

                values = (
                    pd.to_datetime(df_files[col])
                    .dropna()
                    .unique()
                )

                if len(values) != 1:

                    raise ValueError(
                        f"Inconsistent {col}"
                    )

                boundaries.append(values[0])

            in_or_local, out_or_local = (
                standardise_mover_timestamp(
                    pd.Series(boundaries),
                    source="Pacific"
                )
            )

            in_or_utc = (
                in_or_local
                .tz_localize(TIMEZONE_M)
                .tz_convert("UTC")
            )

            out_or_utc = (
                out_or_local
                .tz_localize(TIMEZONE_M)
                .tz_convert("UTC")
            )

            surgery_sec_utc = (
                out_or_utc - in_or_utc
            ).total_seconds()

            surgery_sec_local = (
                out_or_local - in_or_local
            ).total_seconds()

            if surgery_sec_utc <= 0:

                raise ValueError(
                    "Invalid surgical duration"
                )

            ################################
            # 4. Decode GE_ART fragments
            ################################

            df = load_art_segments_for_screening(
                df_files
            )

            df = df.loc[
                df["channel"] == "GE_ART"
            ].copy()

            if df.empty:

                raise ValueError(
                    "No GE_ART fragments"
                )

            total_fragments = len(df)

            ################################
            # 5. Original UTC timestamps
            ################################

            df["timestamp_utc"] = pd.to_datetime(
                df["timestamp"],
                format="ISO8601",
                utc=True,
                errors="raise"
            )

            if df["timestamp_utc"].isna().any():

                raise ValueError(
                    "Missing XML timestamps"
                )

            ################################
            # 6. Standardised timestamps
            ################################

            df["timestamp_local"] = (
                standardise_mover_timestamp(
                    df["timestamp_utc"],
                    source="UTC"
                )
            )

            ################################
            # 7. Fragment duration
            ################################

            fs = pd.to_numeric(
                df["sample_rate_hz"],
                errors="coerce"
            )

            valid_fs = (
                np.isfinite(fs) & (fs > 0)
            )

            df["duration_sec"] = (
                df["raw_values"].map(len)
                / fs.where(valid_fs)
            )

            valid = (
                valid_fs
                & np.isfinite(df["duration_sec"])
                & (df["duration_sec"] > 0)
            )

            invalid_fragments = int(
                (~valid).sum()
            )

            df = df.loc[valid].copy()

            if df.empty:

                raise ValueError(
                    "No valid fragment durations"
                )

            ################################
            # 8. Existing UTC approach
            ################################

            df["start_utc_sec"] = (
                df["timestamp_utc"] - in_or_utc
            ).dt.total_seconds()

            df["end_utc_sec"] = (
                df["start_utc_sec"]
                + df["duration_sec"]
            )

            df["within_surgery_utc"] = (
                (df["start_utc_sec"] >= 0)
                & (
                    df["end_utc_sec"]
                    <= surgery_sec_utc
                )
            )

            ################################
            # 9. New standardised approach
            ################################

            df["start_local_sec"] = (
                df["timestamp_local"]
                - in_or_local
            ).dt.total_seconds()

            df["end_local_sec"] = (
                df["start_local_sec"]
                + df["duration_sec"]
            )

            df["within_surgery_local"] = (
                (df["start_local_sec"] >= 0)
                & (
                    df["end_local_sec"]
                    <= surgery_sec_local
                )
            )

            ################################
            # 10. Compare individual fragments
            ################################

            df["relative_difference_sec"] = (
                df["start_local_sec"]
                - df["start_utc_sec"]
            )

            df["alignment_match"] = (
                df["within_surgery_utc"]
                == df["within_surgery_local"]
            )

            mismatch_count = int(
                (~df["alignment_match"]).sum()
            )

            relative_match = np.isclose(
                df["relative_difference_sec"],
                0,
                rtol=0,
                atol=1e-6
            )

            relative_mismatch_count = int(
                (~relative_match).sum()
            )

            ################################
            # 11. Detect timezone transitions
            ################################

            utc_offsets = (
                df["timestamp_local"]
                - df["timestamp_utc"]
                    .dt.tz_localize(None)
            ).dt.total_seconds()

            boundary_offsets = [

                in_or_utc.utcoffset(),

                out_or_utc.utcoffset()
            ]

            # UTC timestamps have zero offsets.
            # Obtain the actual Pacific offsets.
            boundary_offsets = [

                in_or_utc
                .tz_convert(TIMEZONE_M)
                .utcoffset()
                .total_seconds(),

                out_or_utc
                .tz_convert(TIMEZONE_M)
                .utcoffset()
                .total_seconds()
            ]

            offsets = set(
                utc_offsets.unique()
            ).union(boundary_offsets)

            dst_transition = len(offsets) > 1

            ################################
            # 12. Compare previous audit
            ################################

            outside_utc = int(
                (~df["within_surgery_utc"]).sum()
            )

            outside_local = int(
                (~df["within_surgery_local"]).sum()
            )

            previous_outside = int(
                row.reject_Outside_surgery_fragments
            )

            audit_match = (
                invalid_fragments == 0
                and outside_utc == previous_outside
            )

            ################################
            # 13. Record results
            ################################

            records.append({

                "LOG_ID": log_id,
                "group": row.group,

                "total_fragments":
                    total_fragments,

                "invalid_fragments":
                    invalid_fragments,

                "within_surgery_utc":
                    int(
                        df["within_surgery_utc"].sum()
                    ),

                "within_surgery_local":
                    int(
                        df["within_surgery_local"].sum()
                    ),

                "outside_surgery_utc":
                    outside_utc,

                "outside_surgery_local":
                    outside_local,

                "alignment_mismatch_fragments":
                    mismatch_count,

                "relative_mismatch_fragments":
                    relative_mismatch_count,

                "max_relative_difference_sec":
                    df["relative_difference_sec"]
                    .abs().max(),

                "surgery_sec_utc":
                    surgery_sec_utc,

                "surgery_sec_local":
                    surgery_sec_local,

                "surgery_duration_difference_sec":
                    surgery_sec_local
                    - surgery_sec_utc,

                "dst_transition":
                    dst_transition,

                "previous_outside_surgery":
                    previous_outside,

                "previous_audit_match":
                    audit_match,

                "status": "Completed",
                "error": None
            })

        except Exception as e:

            records.append({

                "LOG_ID": log_id,
                "group": row.group,
                "status": "Error",
                "error": f"{type(e).__name__}: {e}"
            })

            tqdm.write(
                f"Error {log_id}: {e}"
            )

    ################################
    # 14. Summarise validation
    ################################

    df_results = pd.DataFrame(records)

    print("\nInvestigation status:")

    print(
        df_results.groupby(
            ["group", "status"]
        ).size()
    )

    valid = df_results.loc[
        df_results["status"] == "Completed"
    ]

    if valid.empty:

        print("\nNo completed procedures.")

        return df_results

    summary_columns = [
        "total_fragments",
        "invalid_fragments",
        "within_surgery_utc",
        "within_surgery_local",
        "outside_surgery_utc",
        "outside_surgery_local",
        "alignment_mismatch_fragments",
        "relative_mismatch_fragments"
    ]

    print("\nFragment comparison:")

    print(
        valid.groupby("group")[
            summary_columns
        ].sum().T.to_string()
    )

    print("\nAgreement with previous audit:")

    print(
        valid.groupby(
            ["group", "previous_audit_match"]
        ).size()
    )

    print("\nMaximum relative timestamp difference:")

    print(
        valid[
            "max_relative_difference_sec"
        ].describe()
    )

    print("\nSurgical duration differences:")

    print(
        valid[
            "surgery_duration_difference_sec"
        ].value_counts(dropna=False)
    )

    print("\nDaylight saving transitions:")

    print(
        valid["dst_transition"]
        .value_counts(dropna=False)
    )

    ################################
    # 15. Identify exceptional cases
    ################################

    exceptions = valid.loc[
        (valid["alignment_mismatch_fragments"] > 0)
        | (valid["relative_mismatch_fragments"] > 0)
        | (
            valid["surgery_duration_difference_sec"]
            != 0
        )
        | valid["dst_transition"]
        | (~valid["previous_audit_match"])
    ]

    print("\nExceptional procedures:")

    if exceptions.empty:

        print("None")

    else:

        print(
            exceptions.to_string(index=False)
        )

    ################################
    # 16. Export validation results
    ################################

    output_dir = (
        BASE
        / "GE_ART_timestamp_standardisation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    atomic_csv(
        df_results,
        output_dir
        / "GE_ART_timestamp_validation.csv"
    )

    print(f"\nOutput: {output_dir}")

    return df_results


def inspect_daylight_saving_transition(
    pat_id="c89041c1aead8ee6"
):

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df = df.loc[
        df["filename"].str.startswith(
            pat_id, na=False
        )
    ].copy()

    if df.empty:

        print(f"No archives found for {pat_id}")
        return

    ################################
    # 1. Standardise archive timestamps
    ################################

    df["filename_timestamp_utc"] = (
        parse_mover_filename_timestamp(
            df["filename"]
        )
    )

    df["timestamp_local"] = (
        standardise_mover_timestamp(
            df["filename_timestamp_utc"],
            source="UTC"
        )
    )

    df["utc_offset_hours"] = (
        df["timestamp_local"]
        - df["filename_timestamp_utc"]
            .dt.tz_localize(None)
    ).dt.total_seconds() / 3600

    print("\nPAT_ID:", pat_id)

    print(
        f"Unique LOG_IDs: "
        f"{df['LOG_ID'].nunique()}"
    )

    print(
        f"Unique archives: "
        f"{df['filename'].nunique()}"
    )

    ################################
    # 2. Inspect surgical boundaries
    ################################

    for log_id, df_files in df.groupby("LOG_ID"):

        print(f"\nLOG_ID: {log_id}")

        boundaries = []

        for col in ["IN_OR_DTTM", "OUT_OR_DTTM"]:

            values = (
                df_files[col]
                .dropna()
                .unique()
            )

            if len(values) != 1:

                raise ValueError(
                    f"Inconsistent {col}: {log_id}"
                )

            boundaries.append(values[0])

        in_or, out_or = (
            standardise_mover_timestamp(
                pd.Series(boundaries),
                source="Pacific"
            )
        )

        print(f"IN_OR:  {in_or}")
        print(f"OUT_OR: {out_or}")

        local_duration = (
            out_or - in_or
        ).total_seconds()

        print(
            f"Local surgical duration: "
            f"{local_duration / 60:.3f} min"
        )

        try:

            in_or_utc = (
                in_or
                .tz_localize(TIMEZONE_M)
                .tz_convert("UTC")
            )

            out_or_utc = (
                out_or
                .tz_localize(TIMEZONE_M)
                .tz_convert("UTC")
            )

        except Exception as e:

            print(
                "Unresolved surgical boundary:",
                str(e)
            )

            continue

        utc_duration = (
            out_or_utc - in_or_utc
        ).total_seconds()

        print(f"IN_OR UTC:  {in_or_utc}")
        print(f"OUT_OR UTC: {out_or_utc}")

        print(
            f"Actual surgical duration: "
            f"{utc_duration / 60:.3f} min"
        )

        print(
            f"Duration difference: "
            f"{local_duration - utc_duration:.3f} sec"
        )

        ################################
        # 3. Inspect archive chronology
        ################################

        archives = (
            df_files
            .drop_duplicates("filename")
            .sort_values("filename_timestamp_utc")
            .copy()
        )

        archives["recording_type"] = (
            archives["filename"]
            .str.extract(r"^[0-9a-f]{16}(CB|IP)")[0]
        )

        for recording_type, subset in archives.groupby(
            "recording_type"
        ):

            subset = subset.copy()

            subset["utc_gap_sec"] = (
                subset["filename_timestamp_utc"]
                .diff()
                .dt.total_seconds()
            )

            subset["local_gap_sec"] = (
                subset["timestamp_local"]
                .diff()
                .dt.total_seconds()
            )

            subset["gap_difference_sec"] = (
                subset["local_gap_sec"]
                - subset["utc_gap_sec"]
            )

            print(
                f"\nArchive chronology: {recording_type}"
            )

            print(
                subset[
                    [
                        "filename_timestamp_utc",
                        "timestamp_local",
                        "utc_offset_hours",
                        "utc_gap_sec",
                        "local_gap_sec",
                        "gap_difference_sec"
                    ]
                ].to_string(index=False)
            )

        ################################
        # 4. Inspect XML fragments
        ################################

        segments = load_art_segments_for_screening(
            df_files
        )

        if segments.empty:

            print("No ART fragments found.")
            continue

        segments["timestamp_utc"] = pd.to_datetime(
            segments["timestamp"],
            format="ISO8601",
            utc=True,
            errors="raise"
        )

        segments["timestamp_local"] = (
            standardise_mover_timestamp(
                segments["timestamp_utc"],
                source="UTC"
            )
        )

        fs = pd.to_numeric(
            segments["sample_rate_hz"],
            errors="coerce"
        )

        segments["duration_sec"] = (
            segments["raw_values"].map(len)
            / fs.where(np.isfinite(fs) & (fs > 0))
        )

        valid = (
            np.isfinite(segments["duration_sec"])
            & (segments["duration_sec"] > 0)
            & segments["timestamp_utc"].notna()
        )

        print(
            f"\nInvalid fragments: {(~valid).sum():,}"
        )

        segments = segments.loc[valid].copy()

        ################################
        # 5. Compare surgical restriction
        ################################

        segments["relative_utc_sec"] = (
            segments["timestamp_utc"] - in_or_utc
        ).dt.total_seconds()

        segments["relative_local_sec"] = (
            segments["timestamp_local"] - in_or
        ).dt.total_seconds()

        segments["within_utc"] = (
            (segments["relative_utc_sec"] >= 0)
            & (
                segments["relative_utc_sec"]
                + segments["duration_sec"]
                <= utc_duration
            )
        )

        segments["within_local"] = (
            (segments["relative_local_sec"] >= 0)
            & (
                segments["relative_local_sec"]
                + segments["duration_sec"]
                <= local_duration
            )
        )

        segments["alignment_mismatch"] = (
            segments["within_utc"]
            != segments["within_local"]
        )

        segments["relative_difference_sec"] = (
            segments["relative_local_sec"]
            - segments["relative_utc_sec"]
        )

        segments["relative_mismatch"] = (
            ~np.isclose(
                segments["relative_difference_sec"],
                0,
                rtol=0,
                atol=1e-6
            )
        )

        ################################
        # 6. Summary by ART channel
        ################################

        summary = segments.groupby("channel").agg(

            total_fragments=(
                "timestamp_utc", "size"
            ),

            within_surgery_utc=(
                "within_utc", "sum"
            ),

            within_surgery_local=(
                "within_local", "sum"
            ),

            alignment_mismatches=(
                "alignment_mismatch", "sum"
            ),

            relative_timestamp_mismatches=(
                "relative_mismatch", "sum"
            )
        )

        print("\nART surgical alignment comparison:")

        print(summary.to_string())

        print("\nRelative timestamp differences:")

        print(
            segments.groupby("channel")[
                "relative_difference_sec"
            ].value_counts().to_string()
        )



def inspect_procedure_timestamps(
    log_id="29023e85f4d9aec3"
):

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df = df.loc[
        df["LOG_ID"].astype(str) == log_id
    ].copy()

    if df.empty:

        print(f"No records found for {log_id}")
        return

    ################################
    # 1. Surgical timestamps
    ################################

    print(f"\nLOG_ID: {log_id}")

    print("\nOriginal surgical timestamps:")

    print(
        df[
            [
                "IN_OR_DTTM",
                "OUT_OR_DTTM"
            ]
        ].drop_duplicates().to_string(index=False)
    )

    ################################
    # 2. Original archive timestamps
    ################################

    df = df.drop_duplicates("filename").copy()

    df["filename_UTC"] = (
        parse_mover_filename_timestamp(
            df["filename"]
        )
    )

    df["filename_local"] = (
        standardise_mover_timestamp(
            df["filename_UTC"],
            source="UTC"
        )
    )

    df = df.sort_values("filename_UTC")

    print("\nOriginal waveform archive timestamps:")

    print(
        df[
            [
                "filename",
                "filename_UTC",
                "filename_local",
                "waveform_start",
                "waveform_end"
            ]
        ].to_string(index=False)
    )

    ################################
    # 3. Actual XML waveform timestamps
    ################################

    segments = load_art_segments_for_screening(df)

    if segments.empty:

        print("\nNo ART waveform fragments found.")
        return

    segments["XML_timestamp_UTC"] = pd.to_datetime(
        segments["timestamp"],
        format="ISO8601",
        utc=True
    )

    segments["XML_timestamp_local"] = (
        standardise_mover_timestamp(
            segments["XML_timestamp_UTC"],
            source="UTC"
        )
    )

    segments["UTC_offset_hours"] = (
        segments["XML_timestamp_local"]
        - segments["XML_timestamp_UTC"]
            .dt.tz_localize(None)
    ).dt.total_seconds() / 3600

    segments = segments.sort_values(
        "XML_timestamp_UTC"
    )

    ################################
    # 4. Actual XML timestamp range
    #    for each archive and channel
    ################################

    summary = segments.groupby(
        ["filename", "channel"]
    ).agg(

        first_XML_UTC=(
            "XML_timestamp_UTC", "first"
        ),

        last_XML_UTC=(
            "XML_timestamp_UTC", "last"
        ),

        first_XML_local=(
            "XML_timestamp_local", "first"
        ),

        last_XML_local=(
            "XML_timestamp_local", "last"
        ),

        fragments=(
            "XML_timestamp_UTC", "size"
        )

    ).reset_index()

    summary = summary.sort_values(
        "first_XML_UTC"
    )

    print("\nActual XML waveform timestamps:")

    print(summary.to_string(index=False))

    ################################
    # 5. Inspect the repeated hour
    ################################

    repeated_hour = segments.loc[
        (
            segments["XML_timestamp_local"]
            >= pd.Timestamp("2020-11-01 01:00:00")
        )
        &
        (
            segments["XML_timestamp_local"]
            < pd.Timestamp("2020-11-01 02:00:00")
        )
    ]

    print("\nWaveform timestamps during repeated hour:")

    for (channel, offset), subset in repeated_hour.groupby(
        ["channel", "UTC_offset_hours"]
    ):

        print(
            f"\nChannel: {channel}, "
            f"UTC offset: {offset:+.0f} hours"
        )

        print(f"Fragments: {len(subset):,}")

        print(
            subset[
                [
                    "XML_timestamp_UTC",
                    "XML_timestamp_local",
                    "UTC_offset_hours"
                ]
            ].head(5).to_string(index=False)
        )

        print("...")

        print(
            subset[
                [
                    "XML_timestamp_UTC",
                    "XML_timestamp_local",
                    "UTC_offset_hours"
                ]
            ].tail(5).to_string(index=False)
        )


def inspect_full_cohort_daylight_saving():

    ################################
    # 1. Load aligned waveform data
    ################################

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df["LOG_ID"] = df["LOG_ID"].astype(str)

    print("\nFull cohort:")
    print(f"LOG_IDs: {df['LOG_ID'].nunique():,}")
    print(f"Unique archives: {df['filename'].nunique():,}")
    print(f"Archive associations: {len(df):,}")

    ################################
    # 2. Prepare surgical timestamps
    ################################

    columns = [
        "LOG_ID",
        "IN_OR_DTTM",
        "OUT_OR_DTTM"
    ]

    procedures = (
        df[columns]
        .drop_duplicates()
        .copy()
    )

    if procedures["LOG_ID"].duplicated().any():

        raise ValueError(
            "Inconsistent surgical timestamps "
            "within LOG_ID"
        )

    ################################
    # 3. Classify local timestamps
    ################################

    def classify_timestamp(values):

        local = standardise_mover_timestamp(
            values,
            source="Pacific"
        )

        # Interpret ambiguous timestamps as PDT
        daylight = local.dt.tz_localize(
            TIMEZONE_M,
            ambiguous=True,
            nonexistent="NaT"
        )

        # Interpret ambiguous timestamps as PST
        standard = local.dt.tz_localize(
            TIMEZONE_M,
            ambiguous=False,
            nonexistent="NaT"
        )

        ambiguous = (
            daylight.notna()
            & standard.notna()
            & (daylight != standard)
        )

        nonexistent = (
            local.notna()
            & daylight.isna()
            & standard.isna()
        )

        missing = local.isna()

        status = np.select(
            [
                missing,
                ambiguous,
                nonexistent
            ],
            [
                "Missing",
                "Ambiguous",
                "Nonexistent"
            ],
            default="Normal"
        )

        # Do not automatically resolve ambiguity
        utc = daylight.dt.tz_convert("UTC")

        utc = utc.mask(
            ambiguous | nonexistent | missing
        )

        return local, utc, status

    ################################
    # 4. Audit surgical boundaries
    ################################

    for boundary in ["IN_OR", "OUT_OR"]:

        local, utc, status = classify_timestamp(
            procedures[f"{boundary}_DTTM"]
        )

        procedures[f"{boundary}_local"] = local

        procedures[f"{boundary}_UTC"] = utc

        procedures[f"{boundary}_status"] = status

    ################################
    # 5. Compare surgical durations
    ################################

    procedures["local_duration_min"] = (
        procedures["OUT_OR_local"]
        - procedures["IN_OR_local"]
    ).dt.total_seconds() / 60

    procedures["UTC_duration_min"] = (
        procedures["OUT_OR_UTC"]
        - procedures["IN_OR_UTC"]
    ).dt.total_seconds() / 60

    procedures["duration_difference_min"] = (
        procedures["local_duration_min"]
        - procedures["UTC_duration_min"]
    )

    procedures["surgery_crosses_DST"] = (

        procedures["duration_difference_min"]
        .notna()

        &

        procedures["duration_difference_min"]
        .abs().gt(1e-6)
    )

    procedures["surgical_status"] = np.select(

        [
            (
                procedures["IN_OR_status"].eq("Missing")
                | procedures["OUT_OR_status"].eq("Missing")
            ),

            (
                procedures["IN_OR_status"].eq("Nonexistent")
                | procedures["OUT_OR_status"].eq("Nonexistent")
            ),

            (
                procedures["IN_OR_status"].eq("Ambiguous")
                | procedures["OUT_OR_status"].eq("Ambiguous")
            ),

            procedures["UTC_duration_min"].le(0),

            procedures["surgery_crosses_DST"]
        ],

        [
            "Missing_boundary",
            "Nonexistent_boundary",
            "Ambiguous_boundary",
            "Invalid_duration",
            "Crosses_DST"
        ],

        default="Normal"
    )

    ################################
    # 6. Audit unique waveform archives
    ################################

    archives = (
        df[
            [
                "filename",
                "waveform_start",
                "waveform_end"
            ]
        ]
        .drop_duplicates()
        .copy()
    )

    if archives["filename"].duplicated().any():

        raise ValueError(
            "Inconsistent archive metadata"
        )

    archives["recording_type"] = (
        archives["filename"]
        .str.extract(r"^[0-9a-f]{16}(CB|IP)")[0]
    )

    archives["filename_UTC"] = (
        parse_mover_filename_timestamp(
            archives["filename"]
        )
    )

    archives["filename_local"] = (
        standardise_mover_timestamp(
            archives["filename_UTC"],
            source="UTC"
        )
    )

    ################################
    # 7. Classify archive boundaries
    ################################

    for boundary in ["start", "end"]:

        local, utc, status = classify_timestamp(
            archives[f"waveform_{boundary}"]
        )

        archives[f"archive_{boundary}_local"] = local

        archives[f"archive_{boundary}_status"] = status

    archives["start_difference_sec"] = (
        archives["filename_local"]
        - archives["archive_start_local"]
    ).dt.total_seconds()

    ################################
    # 8. Assess nominal archive intervals
    ################################

    # Existing aligned inventory uses approximately
    # 30-minute archive intervals.
    # This is metadata duration, not actual XML coverage.

    archives["nominal_duration_sec"] = (
        archives["archive_end_local"]
        - archives["archive_start_local"]
    ).dt.total_seconds()

    valid_duration = (
        archives["nominal_duration_sec"].notna()
        & archives["nominal_duration_sec"].gt(0)
    )

    archives["estimated_end_UTC"] = (
        archives["filename_UTC"]
        + pd.to_timedelta(
            archives["nominal_duration_sec"].where(
                valid_duration
            ),
            unit="s"
        )
    )

    archives["estimated_end_local"] = (
        standardise_mover_timestamp(
            archives["estimated_end_UTC"],
            source="UTC"
        )
    )

    ################################
    # 9. Detect archive DST transitions
    ################################

    archives["start_offset_hours"] = (

        archives["filename_local"]

        - archives["filename_UTC"]
            .dt.tz_localize(None)

    ).dt.total_seconds() / 3600

    archives["end_offset_hours"] = (

        archives["estimated_end_local"]

        - archives["estimated_end_UTC"]
            .dt.tz_localize(None)

    ).dt.total_seconds() / 3600

    archives["archive_crosses_DST"] = (

        valid_duration

        &

        archives["end_offset_hours"].notna()

        &

        (
            archives["start_offset_hours"]
            != archives["end_offset_hours"]
        )
    )

    archives["end_difference_sec"] = (

        archives["estimated_end_local"]
        - archives["archive_end_local"]

    ).dt.total_seconds()

    archives["archive_affected"] = (

        archives["archive_start_status"].ne("Normal")

        | archives["archive_end_status"].ne("Normal")

        | archives["archive_crosses_DST"]

        | archives["start_difference_sec"].abs().gt(1e-6)

        | archives["end_difference_sec"].abs().gt(1e-6)

        | (~valid_duration)
    )

    ################################
    # 10. Identify affected LOG_IDs
    ################################

    associations = (
        df[["LOG_ID", "filename"]]
        .drop_duplicates()
        .merge(
            archives[
                [
                    "filename",
                    "recording_type",
                    "archive_affected",
                    "start_offset_hours",
                    "end_offset_hours"
                ]
            ],
            on="filename",
            how="left",
            validate="many_to_one"
        )
    )

    associations["minimum_offset"] = (
        associations[
            [
                "start_offset_hours",
                "end_offset_hours"
            ]
        ].min(axis=1)
    )

    associations["maximum_offset"] = (
        associations[
            [
                "start_offset_hours",
                "end_offset_hours"
            ]
        ].max(axis=1)
    )

    archive_summary = associations.groupby(
        "LOG_ID"
    ).agg(

        total_archives=(
            "filename", "size"
        ),

        affected_archives=(
            "archive_affected", "sum"
        ),

        minimum_offset=(
            "minimum_offset", "min"
        ),

        maximum_offset=(
            "maximum_offset", "max"
        )
    ).reset_index()

    archive_summary["recordings_span_DST"] = (

        archive_summary["minimum_offset"]

        != archive_summary["maximum_offset"]
    )

    procedures = procedures.merge(
        archive_summary,
        on="LOG_ID",
        how="left",
        validate="one_to_one"
    )

    procedures["requires_DST_review"] = (

        procedures["surgical_status"].ne("Normal")

        | procedures["affected_archives"].gt(0)

        | procedures["recordings_span_DST"]
    )

    ################################
    # 11. Print surgical summary
    ################################

    print("\nIN_OR timestamp status:")

    print(
        procedures["IN_OR_status"]
        .value_counts(dropna=False)
    )

    print("\nOUT_OR timestamp status:")

    print(
        procedures["OUT_OR_status"]
        .value_counts(dropna=False)
    )

    print("\nSurgical procedure status:")

    print(
        procedures["surgical_status"]
        .value_counts(dropna=False)
    )

    print("\nSurgical duration differences (minutes):")

    print(
        procedures["duration_difference_min"]
        .round(6)
        .value_counts(dropna=False)
    )

    ################################
    # 12. Print archive summary
    ################################

    print("\nArchive start timestamp status:")

    print(
        pd.crosstab(
            archives["recording_type"],
            archives["archive_start_status"]
        )
    )

    print("\nArchive end timestamp status:")

    print(
        pd.crosstab(
            archives["recording_type"],
            archives["archive_end_status"]
        )
    )

    print("\nArchives crossing DST:")

    print(
        pd.crosstab(
            archives["recording_type"],
            archives["archive_crosses_DST"]
        )
    )

    print("\nAffected archives by recording type:")

    print(
        pd.crosstab(
            archives["recording_type"],
            archives["archive_affected"]
        )
    )

    ################################
    # 13. Print affected procedures
    ################################

    affected_procedures = procedures.loc[
        procedures["requires_DST_review"]
    ].copy()

    print("\nProcedures requiring DST review:")

    print(
        affected_procedures[
            [
                "LOG_ID",
                "IN_OR_local",
                "OUT_OR_local",
                "IN_OR_status",
                "OUT_OR_status",
                "local_duration_min",
                "UTC_duration_min",
                "duration_difference_min",
                "affected_archives",
                "recordings_span_DST",
                "surgical_status"
            ]
        ].to_string(index=False)
    )

    ################################
    # 14. Print affected archives
    ################################

    affected_archives = archives.loc[
        archives["archive_affected"]
    ].copy()

    print("\nAffected waveform archives:")

    print(
        affected_archives[
            [
                "filename",
                "recording_type",
                "filename_UTC",
                "archive_start_local",
                "archive_end_local",
                "archive_start_status",
                "archive_end_status",
                "archive_crosses_DST",
                "end_difference_sec"
            ]
        ].sort_values(
            "filename_UTC"
        ).to_string(index=False)
    )

    ################################
    # 15. Overall summary
    ################################

    total_procedures = len(procedures)

    affected_count = len(affected_procedures)

    print("\nOverall DST audit:")

    print(f"Total LOG_IDs: {total_procedures:,}")

    print(f"LOG_IDs requiring review: {affected_count:,}")

    print(
        f"Percentage requiring review: "
        f"{100 * affected_count / total_procedures:.6f}%"
    )

    print(
        f"Total unique archives: "
        f"{len(archives):,}"
    )

    print(
        f"Affected unique archives: "
        f"{len(affected_archives):,}"
    )

    ################################
    # 16. Export diagnostic results
    ################################

    output_dir = BASE / "DST_audit"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    atomic_csv(
        procedures,
        output_dir / "DST_procedure_audit.csv"
    )

    atomic_csv(
        affected_archives,
        output_dir / "DST_affected_archives.csv"
    )

    print(f"\nOutput: {output_dir}")

    return procedures, affected_archives


def verify_timestamp_update():

    ################################
    # 1. Validate surgical timestamps
    ################################

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df["LOG_ID"] = df["LOG_ID"].astype(str)

    procedures = df[
        [
            "LOG_ID",
            "IN_OR_DTTM",
            "OUT_OR_DTTM"
        ]
    ].drop_duplicates()

    results = []

    for row in tqdm(
        procedures.itertuples(index=False),
        total=len(procedures),
        desc="Surgical timestamp validation"
    ):

        try:

            timestamps = standardise_surgical_timestamps(
                row.IN_OR_DTTM,
                row.OUT_OR_DTTM
            )

            status = "Pass"

            duration = timestamps["surgery_minutes"]

        except Exception as e:

            status = str(e)
            duration = np.nan

        results.append({
            "LOG_ID": row.LOG_ID,
            "status": status,
            "surgery_minutes": duration
        })

    df_status = pd.DataFrame(results)

    print("\nSurgical timestamp validation:")

    print(
        df_status["status"]
        .value_counts(dropna=False)
    )

    print("\nExceptional procedures:")

    print(
        df_status.loc[
            df_status["status"] != "Pass"
        ].to_string(index=False)
    )

    ################################
    # 2. Validate previously tested INVP1
    ################################

    log_ids = [
        "b2b13eb7d3f43fad",
        "78efa26cd7ec4d97",
        "3ffd6e623857e62e",
        "abf892cda5d31c22",
        "cb345faed3df90bf",
        "631e20faa2d07fd8",
        "3bbcc06d39b19bde"
    ]

    registry = pd.read_csv(
        REGISTRY,
        dtype={"LOG_ID": str}
    ).set_index("LOG_ID")

    grouped = df.groupby("LOG_ID")

    results = []

    for log_id in tqdm(
        log_ids,
        desc="INVP1 compatibility",
        unit="procedure"
    ):

        try:

            df_files = grouped.get_group(log_id)

            in_or = df_files["IN_OR_DTTM"].iloc[0]
            out_or = df_files["OUT_OR_DTTM"].iloc[0]

            segments = load_art_segments_for_screening(
                df_files
            )

            observed_sec = screen_invp1_coverage(
                segments,
                in_or,
                out_or
            )

            previous_sec = float(
                registry.loc[
                    log_id,
                    "INVP1_observed_sec"
                ]
            )

            results.append({

                "LOG_ID": log_id,

                "previous_observed_sec":
                    previous_sec,

                "current_observed_sec":
                    observed_sec,

                "difference_sec":
                    observed_sec - previous_sec,

                "match": np.isclose(
                    observed_sec,
                    previous_sec,
                    rtol=0,
                    atol=1e-6
                ),

                "status": "Completed"
            })

        except Exception as e:

            results.append({
                "LOG_ID": log_id,
                "status": str(e),
                "match": False
            })

    df_invp1 = pd.DataFrame(results)

    print("\nINVP1 compatibility results:")

    print(df_invp1.to_string(index=False))

    print("\nINVP1 registry agreement:")

    print(
        df_invp1["match"]
        .value_counts(dropna=False)
    )

    return df_status, df_invp1



def investigate_ge_art_without_autocorrelation():

    ################################
    # 1. Prepare comparison cohort
    ################################

    output_dir = (
        BASE / "GE_ART_autocorrelation_comparison"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    audit_path = (
        BASE
        / "GE_ART_rejection_audit"
        / "failed100_passed20_seed42"
        / "GE_ART_procedure_audit.csv"
    )

    cohort = pd.read_csv(
        audit_path,
        dtype={"LOG_ID": str}
    )

    cohort = cohort.loc[cohort["audit_status"] == "Completed"].copy()

    # Temporary: test only one LOG_ID

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)

    df["LOG_ID"] = df["LOG_ID"].astype(str)

    grouped = df.groupby("LOG_ID")

    registry = pd.read_csv(
        REGISTRY,
        dtype={"LOG_ID": str}
    ).set_index("LOG_ID")

    results = []
    rejection_records = []
    errors = []

    examples = {}

    ################################
    # 2. Assess both configurations
    ################################

    for procedure in tqdm(
        cohort.itertuples(index=False),
        total=len(cohort),
        desc="Autocorrelation comparison",
        unit="procedure"
    ):

        log_id = procedure.LOG_ID
        group = procedure.group

        try:

            df_files = grouped.get_group(log_id)

            boundaries = standardise_surgical_timestamps(
                df_files["IN_OR_DTTM"].iloc[0],
                df_files["OUT_OR_DTTM"].iloc[0]
            )

            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]

            surgery_sec = boundaries["surgery_sec"]

            ################################
            # Decode only once
            ################################

            segments = load_art_segments_for_screening(df_files)

            segments = segments.loc[segments["channel"] == "GE_ART"].copy()

            ################################
            # Configuration A
            # Existing autocorrelation threshold
            ################################

            df_baseline, _, _ = extract_ge_art_map_intervals(
                segments,
                in_or,
                out_or,
                max_gap_sec=0.0,
                use_autocorrelation=True
            )

            ################################
            # Configuration B
            # Disable autocorrelation only
            ################################

            df_experimental, _, _ = (
                extract_ge_art_map_intervals(
                    segments,
                    in_or,
                    out_or,
                    max_gap_sec=0.0,
                    use_autocorrelation=False
                )
            )

            baseline_sec = float(
                df_baseline["duration_sec"].sum()
            )

            experimental_sec = float(
                df_experimental["duration_sec"].sum()
            )

            registry_sec = float(
                registry.loc[
                    log_id,
                    "GE_ART_observed_sec"
                ]
            )

            ################################
            # 3. Investigate previously rejected
            #    low autocorrelation fragments
            ################################

            low_autocorrelation = 0

            recovered_fragments = 0

            q9_assessed = 0
            q9_rejected = 0

            for seg in segments.itertuples(
                index=False
            ):

                raw = np.asarray(
                    seg.raw_values,
                    dtype=float
                )

                fs = float(seg.sample_rate_hz)

                if not np.isfinite(fs) or fs <= 0:
                    continue

                start = (
                    seg.timestamp - in_or
                ).total_seconds()

                end = start + len(raw) / fs

                if start < 0 or end > surgery_sec:
                    continue

                if end <= start:
                    continue

                quality_a = assess_ge_art_fragment(
                    raw,
                    fs,
                    seg.gain_corrected,
                    seg.offset,
                    use_autocorrelation=True
                )

                if (
                    quality_a["rejection_reason"]
                    != "Low_autocorrelation"
                ):
                    continue

                low_autocorrelation += 1

                quality_b = assess_ge_art_fragment(
                    raw,
                    fs,
                    seg.gain_corrected,
                    seg.offset,
                    use_autocorrelation=False
                )

                ################################
                # Assess Q9 noise detection
                ################################

                if quality_b["Q9"] is not None:

                    q9_assessed += 1

                    if quality_b["Q9"]:

                        q9_rejected += 1

                accepted = (
                    quality_b["status"] != "Rejected"
                    and np.isfinite(quality_b["MAP"])
                )

                reason = (
                    "Accepted"
                    if accepted
                    else (
                        quality_b["rejection_reason"]
                        or "Nonfinite_MAP"
                    )
                )

                rejection_records.append({

                    "LOG_ID": log_id,
                    "group": group,
                    "reason": reason,
                    "duration_sec": len(raw) / fs

                })

                if not accepted:
                    continue

                recovered_fragments += 1

                ################################
                # Store newly accepted examples
                ################################

                if group not in examples:
                    examples[group] = []

                if (
                    len(examples[group]) < 10
                    and log_id not in {
                        e["LOG_ID"]
                        for e in examples[group]
                    }
                ):

                    pressure = (
                        raw * seg.gain_corrected
                        + seg.offset
                    )

                    lag1 = np.corrcoef(
                        raw[:-1],
                        raw[1:]
                    )[0, 1]

                    lag2 = np.corrcoef(
                        raw[:-2],
                        raw[2:]
                    )[0, 1]

                    examples[group].append({

                        "LOG_ID": log_id,
                        "timestamp": seg.timestamp,
                        "pressure": pressure.copy(),
                        "fs": fs,
                        "lag1": lag1,
                        "lag2": lag2,
                        "MAP": quality_b["MAP"],
                        "MAP_method":
                            quality_b["MAP_method"],
                        "Q9": quality_b["Q9"]

                    })

            ################################
            # 4. Procedure level comparison
            ################################

            results.append({

                "LOG_ID": log_id,
                "group": group,

                "surgery_sec": surgery_sec,

                "registry_observed_sec":
                    registry_sec,

                "baseline_observed_sec":
                    baseline_sec,

                "experimental_observed_sec":
                    experimental_sec,

                "additional_observed_sec":
                    experimental_sec - baseline_sec,

                "baseline_coverage_pct":
                    100 * baseline_sec / surgery_sec,

                "experimental_coverage_pct":
                    100 * experimental_sec / surgery_sec,

                "coverage_gain_pp":
                    100 * (
                        experimental_sec - baseline_sec
                    ) / surgery_sec,

                "baseline_pass":
                    baseline_sec > 0,

                "experimental_pass":
                    experimental_sec > 0,

                "recovered_LOG_ID":
                    baseline_sec == 0
                    and experimental_sec > 0,

                "registry_match":
                    np.isclose(
                        registry_sec,
                        baseline_sec,
                        rtol=0,
                        atol=1e-6
                    ),

                "low_autocorrelation_fragments":
                    low_autocorrelation,

                "recovered_fragments":
                    recovered_fragments,

                "Q9_assessed":
                    q9_assessed,

                "Q9_rejected":
                    q9_rejected

            })

        except Exception as e:

            errors.append({
                "LOG_ID": log_id,
                "error": str(e)
            })

    ################################
    # 5. Summarise MAP recovery
    ################################

    comparison = pd.DataFrame(results)

    if comparison.empty:

        print("No completed procedures.")
        print(pd.DataFrame(errors))
        return

    summary = comparison.groupby(
        "group"
    ).agg(

        completed_LOG_IDs=(
            "LOG_ID", "nunique"
        ),

        baseline_pass=(
            "baseline_pass", "sum"
        ),

        experimental_pass=(
            "experimental_pass", "sum"
        ),

        recovered_LOG_IDs=(
            "recovered_LOG_ID", "sum"
        ),

        baseline_observed_sec=(
            "baseline_observed_sec", "sum"
        ),

        experimental_observed_sec=(
            "experimental_observed_sec", "sum"
        ),

        additional_observed_sec=(
            "additional_observed_sec", "sum"
        ),

        median_coverage_gain_pp=(
            "coverage_gain_pp", "median"
        ),

        low_autocorrelation_fragments=(
            "low_autocorrelation_fragments", "sum"
        ),

        recovered_fragments=(
            "recovered_fragments", "sum"
        ),

        Q9_assessed=(
            "Q9_assessed", "sum"
        ),

        Q9_rejected=(
            "Q9_rejected", "sum"
        ),

        registry_matches=(
            "registry_match", "sum"
        )

    ).reset_index()

    summary["Q9_rejection_pct"] = (

        100 * summary["Q9_rejected"]

        / summary["Q9_assessed"].replace(0, np.nan)
    )

    summary["fragment_recovery_pct"] = (

        100 * summary["recovered_fragments"]

        / summary[
            "low_autocorrelation_fragments"
        ].replace(0, np.nan)
    )

    print("\nAutocorrelation comparison:")

    print(
        summary.round(4).to_string(index=False)
    )

    ################################
    # 6. Rejection reasons after disabling
    #    autocorrelation
    ################################

    rejection_df = pd.DataFrame(rejection_records)

    if not rejection_df.empty:

        # Exclude partially processed procedures
        rejection_df = rejection_df.loc[
            rejection_df["LOG_ID"].isin(
                comparison["LOG_ID"]
            )
        ]

        rejection_summary = rejection_df.groupby(
            ["group", "reason"]
        ).agg(

            fragments=("LOG_ID", "size"),

            LOG_IDs=("LOG_ID", "nunique"),

            duration_sec=("duration_sec", "sum")

        ).reset_index()

        rejection_summary["percentage"] = (

            100 * rejection_summary["fragments"]

            / rejection_summary.groupby("group")[
                "fragments"
            ].transform("sum")
        )

    else:

        rejection_summary = pd.DataFrame()

    print(
        "\nOutcome of previously rejected "
        "low autocorrelation fragments:"
    )

    print(
        rejection_summary.round(4)
        .to_string(index=False)
    )

    ################################
    # 7. Plot newly accepted waveforms
    ################################

    for group, samples in examples.items():

        samples = [
            e for e in samples
            if e["LOG_ID"] in set(comparison["LOG_ID"])
        ]

        if not samples:
            continue

        fig, axes = plt.subplots(
            len(samples),
            1,
            figsize=(12, 3 * len(samples)),
            squeeze=False
        )

        for ax, example in zip(
            axes[:, 0],
            samples
        ):

            pressure = example["pressure"]

            time = (
                np.arange(len(pressure))
                / example["fs"]
            )

            ax.plot(
                time,
                pressure,
                linewidth=0.9
            )

            ax.axhline(
                example["MAP"],
                linestyle="--",
                label=f"MAP={example['MAP']:.2f}"
            )

            ax.set_title(

                f"{example['LOG_ID']} | "

                f"lag1={example['lag1']:.3f} | "

                f"lag2={example['lag2']:.3f} | "

                f"Q9={example['Q9']} | "

                f"{example['MAP_method']}"
            )

            ax.set_xlabel("Seconds")
            ax.set_ylabel("Pressure (mmHg)")

            ax.legend()
            ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir
            / f"{group}_recovered_waveforms.png",
            dpi=150
        )

        plt.close(fig)

    ################################
    # 8. Export diagnostic summaries
    ################################

    print(f"\nErrors: {len(errors)}")

    if errors:

        print(
            pd.DataFrame(errors).to_string(index=False)
        )

    print(f"\nOutput: {output_dir}")

    return comparison, summary, rejection_summary


def investigate_ge_art_pressure_plausibility():

    ################################
    # 1. Prepare cohort
    ################################

    output_dir = BASE / "GE_ART_pressure_plausibility"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cohort = pd.read_csv(
        BASE
        / "GE_ART_rejection_audit"
        / "failed100_passed20_seed42"
        / "GE_ART_procedure_audit.csv",
        dtype={"LOG_ID": str}
    )

    cohort = cohort.loc[
        cohort["audit_status"] == "Completed"
    ].copy()

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df["LOG_ID"] = df["LOG_ID"].astype(str)

    grouped = df.groupby("LOG_ID")

    records = []
    combinations = []
    distributions = []
    errors = []

    criteria = [
        "Mean_pressure_below_30",
        "Mean_pressure_above_200",
        "Pressure_range_below_10",
        "Pressure_range_above_200",
        "Minimum_pressure_below_0",
        "Maximum_pressure_above_300"
    ]

    ################################
    # 2. Investigate each LOG_ID
    ################################

    for procedure in tqdm(
        cohort.itertuples(index=False),
        total=len(cohort),
        desc="Pressure plausibility audit",
        unit="procedure"
    ):

        log_id = procedure.LOG_ID
        group = procedure.group

        try:

            df_files = grouped.get_group(log_id)

            boundaries = standardise_surgical_timestamps(
                df_files["IN_OR_DTTM"].iloc[0],
                df_files["OUT_OR_DTTM"].iloc[0]
            )

            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]

            segments = load_art_segments_for_screening(
                df_files
            )

            segments = segments.loc[
                segments["channel"] == "GE_ART"
            ]

            counts = Counter()
            exclusive = Counter()
            patterns = Counter()

            pressure_records = []

            ################################
            # 3. Identify pressure failures
            ################################

            for seg in segments.itertuples(index=False):

                raw = np.asarray(
                    seg.raw_values,
                    dtype=float
                )

                fs = float(seg.sample_rate_hz)

                if not np.isfinite(fs) or fs <= 0:
                    continue

                start = seg.timestamp

                end = start + pd.Timedelta(
                    seconds=len(raw) / fs
                )

                if start < in_or or end > out_or:
                    continue

                if end <= start:
                    continue

                quality = assess_ge_art_fragment(
                    raw,
                    fs,
                    seg.gain_corrected,
                    seg.offset,
                    use_autocorrelation=False
                )

                if (
                    quality["rejection_reason"]
                    != "Pressure_plausibility"
                ):
                    continue

                ################################
                # 4. Calculate pressure statistics
                ################################

                pressure = (
                    raw * seg.gain_corrected
                    + seg.offset
                )

                mean_pressure = np.mean(pressure)

                p5, p95 = np.percentile(
                    pressure,
                    [5, 95]
                )

                pulse_range = p95 - p5

                min_pressure = np.min(pressure)
                max_pressure = np.max(pressure)

                ################################
                # 5. Separate rejection criteria
                ################################

                failures = {

                    "Mean_pressure_below_30":
                        mean_pressure < 30,

                    "Mean_pressure_above_200":
                        mean_pressure > 200,

                    "Pressure_range_below_10":
                        pulse_range < 10,

                    "Pressure_range_above_200":
                        pulse_range > 200,

                    "Minimum_pressure_below_0":
                        min_pressure < 0,

                    "Maximum_pressure_above_300":
                        max_pressure > 300
                }

                failed = [
                    name
                    for name, flag in failures.items()
                    if flag
                ]

                if not failed:

                    raise ValueError(
                        "Pressure rejection mismatch"
                    )

                counts["total"] += 1

                for name in failed:
                    counts[name] += 1

                # Failed only one particular criterion
                if len(failed) == 1:
                    exclusive[failed[0]] += 1

                # Identify overlapping failures
                combination = " + ".join(failed)

                patterns[combination] += 1

                pressure_records.append({

                    "mean_pressure": mean_pressure,
                    "pressure_range": pulse_range,
                    "min_pressure": min_pressure,
                    "max_pressure": max_pressure,
                    "p5": p5,
                    "p95": p95

                })

            ################################
            # 6. Procedure level results
            ################################

            for criterion in criteria:

                records.append({

                    "LOG_ID": log_id,
                    "group": group,

                    "criterion": criterion,

                    "total_rejected_fragments":
                        counts["total"],

                    "failed_fragments":
                        counts[criterion],

                    "exclusive_failures":
                        exclusive[criterion]

                })

            for combination, count in patterns.items():

                combinations.append({

                    "LOG_ID": log_id,
                    "group": group,
                    "combination": combination,
                    "fragments": count

                })

            if pressure_records:

                pressure_df = pd.DataFrame(
                    pressure_records
                )

                for column in pressure_df.columns:

                    values = pressure_df[column]

                    distributions.append({

                        "LOG_ID": log_id,
                        "group": group,
                        "parameter": column,

                        "fragments": len(values),

                        "min": values.min(),
                        "p5": values.quantile(0.05),
                        "p25": values.quantile(0.25),
                        "median": values.median(),
                        "p75": values.quantile(0.75),
                        "p95": values.quantile(0.95),
                        "max": values.max()

                    })

        except Exception as e:

            errors.append({

                "LOG_ID": log_id,
                "error": str(e)

            })

            tqdm.write(f"Error {log_id}: {e}")

    ################################
    # 7. Summarise individual failures
    ################################

    details = pd.DataFrame(records)

    if details.empty:

        print("No completed procedures.")
        print(pd.DataFrame(errors))
        return

    summary = details.groupby(
        ["group", "criterion"]
    ).agg(

        total_rejected_fragments=(
            "total_rejected_fragments", "sum"
        ),

        failed_fragments=(
            "failed_fragments", "sum"
        ),

        exclusive_failures=(
            "exclusive_failures", "sum"
        ),

        LOG_IDs_affected=(
            "failed_fragments",
            lambda x: (x > 0).sum()
        )

    ).reset_index()

    summary["failure_pct"] = (

        100 * summary["failed_fragments"]

        / summary["total_rejected_fragments"]
            .replace(0, np.nan)

    )

    summary["exclusive_failure_pct"] = (

        100 * summary["exclusive_failures"]

        / summary["total_rejected_fragments"]
            .replace(0, np.nan)

    )

    print("\nIndividual pressure plausibility failures:")

    print(
        summary.round(4).to_string(index=False)
    )

    ################################
    # 8. Summarise overlapping failures
    ################################

    combination_df = pd.DataFrame(combinations)

    if not combination_df.empty:

        combination_summary = combination_df.groupby(
            ["group", "combination"]
        ).agg(

            fragments=("fragments", "sum"),

            LOG_IDs=("LOG_ID", "nunique")

        ).reset_index()

        combination_summary["percentage"] = (

            100 * combination_summary["fragments"]

            / combination_summary.groupby("group")[
                "fragments"
            ].transform("sum")

        )

        combination_summary = (
            combination_summary.sort_values(
                ["group", "fragments"],
                ascending=[True, False]
            )
        )

    else:

        combination_summary = pd.DataFrame()

    print("\nOverlapping rejection conditions:")

    print(
        combination_summary.round(4)
        .to_string(index=False)
    )

    ################################
    # 9. Summarise pressure distributions
    ################################

    distribution_df = pd.DataFrame(distributions)

    if not distribution_df.empty:

        print("\nPressure distribution across LOG_IDs:")

        print(
            distribution_df.groupby(
                ["group", "parameter"]
            )["median"]
            .describe()
            .round(3)
            .to_string()
        )

    ################################
    # 10. Export diagnostic results
    ################################

    atomic_csv(
        details,
        output_dir / "pressure_failure_details.csv"
    )

    atomic_csv(
        summary,
        output_dir / "pressure_failure_summary.csv"
    )

    atomic_csv(
        combination_summary,
        output_dir / "pressure_failure_combinations.csv"
    )

    atomic_csv(
        distribution_df,
        output_dir / "pressure_distributions.csv"
    )

    print(f"\nErrors: {len(errors)}")

    if errors:

        print(
            pd.DataFrame(errors).to_string(index=False)
        )

    print(f"\nOutput: {output_dir}")

    return summary, combination_summary


################################
# Main
################################
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--test",
        choices=[
            "rejection",
            "alignment",
            "timezone",
            "standardisation",
            "fragment_timestamp",
            "daylight_saving",
            "procedure_timestamp",
            "dst_audit",
            "verify_timestamp",
            "without_autocorrelation",
            "pressure_plausibility"
        ],
        default="pressure_plausibility"
    )

    parser.add_argument(
        "--failed",
        type=int,
        default=100
    )

    parser.add_argument(
        "--passed",
        type=int,
        default=20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.failed < 1 or args.passed < 1:
        parser.error("Both sample sizes must be positive")

    if args.test == "rejection":
        investigate_ge_art_rejection(
            args.failed,
            args.passed,
            args.seed
        )

    elif args.test == "alignment":
        inspect_ge_art_surgical_alignment()

    elif args.test == "timezone":
        inspect_archive_timezone()

    elif args.test == "standardisation":
        inspect_timestamp_standardisation()

    elif args.test == "fragment_timestamp":
        inspect_fragment_timestamp_standardisation()

    elif args.test == "daylight_saving":
        inspect_daylight_saving_transition()

    elif args.test == "procedure_timestamp":
        inspect_procedure_timestamps()

    elif args.test == "dst_audit":
        inspect_full_cohort_daylight_saving()

    elif args.test == "verify_timestamp":
        verify_timestamp_update()

    elif args.test == "without_autocorrelation":
        investigate_ge_art_without_autocorrelation()

    elif args.test == "pressure_plausibility":
        investigate_ge_art_pressure_plausibility()