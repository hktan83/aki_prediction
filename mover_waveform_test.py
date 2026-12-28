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



def inspect_art_raw_quality(n_per_group=20, random_state=42):
    """
    Investigate original intraoperative ART waveform availability,
    blank signals, near-zero pressure, flatlines and low amplitude.

    No SQA, interpolation or waveform feature extraction is applied.

    Keyword arguments:
    n_per_group: Number of procedures per channel and SQA group.
    random_state: Random seed for reproducible cohort selection.
    """

    import matplotlib.pyplot as plt

    ################################
    # 1. Prepare investigation cohort
    ################################

    output_dir = BASE / "ART_raw_quality"
    output_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(
        BASE / "ART_final_v3" / "ART_features.csv",
        dtype={"LOG_ID": str}
    )

    df_files = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files["LOG_ID"] = df_files["LOG_ID"].astype(str)
    grouped = df_files.groupby("LOG_ID")

    cohorts = []

    for channel in ["INVP1", "GE_ART"]:

        available = registry.loc[
            registry[f"{channel}_available"]
            .astype(str)
            .str.lower()
            .eq("true")
        ].copy()

        for group in ["Pass", "Fail"]:

            if group == "Pass":
                candidates = available.loc[
                    available[f"{channel}_observed_sec"] > 0
                ]
            else:
                candidates = available.loc[
                    available[f"{channel}_observed_sec"] == 0
                ]

            print(
                f"{channel} | {group}: "
                f"{len(candidates):,} candidate LOG_IDs"
            )

            sample = candidates.sample(
                n=min(n_per_group, len(candidates)),
                random_state=random_state
            ).copy()

            sample["channel"] = channel
            sample["group"] = group

            cohorts.append(
                sample[["LOG_ID", "channel", "group"]]
            )

    cohort = pd.concat(cohorts, ignore_index=True)

    categories = [
        "blank_invalid",
        "partly_invalid",
        "near_zero",
        "flatline",
        "low_amplitude",
        "adequate_amplitude",
        "too_short"
    ]

    results = []
    errors = []

    ################################
    # 2. Decode and inspect waveforms
    ################################

    for log_id, targets in tqdm(
        cohort.groupby("LOG_ID"),
        total=cohort["LOG_ID"].nunique(),
        desc="ART raw quality inspection",
        unit="procedure"
    ):

        try:

            files = grouped.get_group(log_id)

            boundaries = standardise_surgical_timestamps(
                files["IN_OR_DTTM"].iloc[0],
                files["OUT_OR_DTTM"].iloc[0]
            )

            in_or = boundaries["IN_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            segments = load_art_segments_for_screening(files)

            for target in targets.itertuples(index=False):

                channel = target.channel
                group = target.group

                df_channel = segments.loc[
                    segments["channel"] == channel
                ].sort_values("timestamp", kind="stable")

                counts = dict.fromkeys(categories, 0)
                durations = dict.fromkeys(categories, 0.0)

                last_end = 0.0
                overlap_sec = 0.0
                invalid_metadata = 0

                for row in df_channel.itertuples(index=False):

                    fs = float(row.sample_rate_hz)

                    raw = np.asarray(
                        row.raw_values,
                        dtype=float
                    )

                    if (
                        not np.isfinite(fs)
                        or fs <= 0
                        or len(raw) == 0
                    ):
                        invalid_metadata += 1
                        continue

                    timestamp = pd.Timestamp(row.timestamp)

                    if timestamp.tzinfo is None:
                        raise ValueError(
                            "Expected timezone-aware waveform timestamp"
                        )

                    start = (timestamp - in_or).total_seconds()

                    end = start + len(raw) / fs

                    ################################
                    # Restrict to surgical duration
                    ################################

                    start_clip = max(start, 0.0)
                    end_clip = min(end, surgery_sec)

                    if end_clip <= start_clip:
                        continue

                    ################################
                    # Prevent overlapping duration
                    # from being counted twice
                    ################################

                    if start_clip < last_end:

                        overlap_sec += max(
                            0.0,
                            min(last_end, end_clip)
                            - start_clip
                        )

                        start_clip = max(
                            start_clip, last_end
                        )

                    if end_clip <= start_clip:
                        continue

                    a = max(
                        0,
                        int(np.floor(
                            (start_clip - start) * fs
                        ))
                    )

                    b = min(
                        len(raw),
                        int(np.ceil(
                            (end_clip - start) * fs
                        ))
                    )

                    raw = raw[a:b]

                    if len(raw) == 0:
                        continue

                    duration = end_clip - start_clip
                    last_end = end_clip

                    ################################
                    # Digital integrity
                    ################################

                    invalid = (
                        ~np.isfinite(raw)
                        | np.isin(raw, [-32767, -32768])
                    )

                    pressure = (
                        raw * row.gain_corrected
                        + row.offset
                    )

                    invalid |= ~np.isfinite(pressure)

                    ################################
                    # Classify original waveform
                    ################################

                    if invalid.mean() >= 0.95:

                        category = "blank_invalid"

                    elif invalid.any():

                        category = "partly_invalid"

                    elif duration < 0.5:

                        category = "too_short"

                    elif np.mean(np.abs(pressure) < 5) >= 0.95:

                        category = "near_zero"

                    elif np.ptp(pressure) <= 1e-8:

                        category = "flatline"

                    else:

                        p5, p95 = np.percentile(
                            pressure, [5, 95]
                        )

                        amplitude = p95 - p5

                        if amplitude < 10:

                            category = "low_amplitude"

                        else:

                            category = "adequate_amplitude"

                    counts[category] += 1
                    durations[category] += duration

                ################################
                # Procedure-level summary
                ################################

                recorded_sec = sum(durations.values())

                no_recording_sec = max(
                    0.0,
                    surgery_sec - recorded_sec
                )

                result = {
                    "LOG_ID": log_id,
                    "channel": channel,
                    "group": group,
                    "surgery_sec": surgery_sec,
                    "recorded_sec": recorded_sec,
                    "no_recording_sec": no_recording_sec,
                    "recorded_pct":
                        100 * recorded_sec / surgery_sec,
                    "no_recording_pct":
                        100 * no_recording_sec / surgery_sec,
                    "overlap_sec": overlap_sec,
                    "invalid_metadata_fragments":
                        invalid_metadata
                }

                for category in categories:

                    result[f"{category}_fragments"] = (
                        counts[category]
                    )

                    result[f"{category}_sec"] = (
                        durations[category]
                    )

                    result[f"{category}_pct"] = (
                        100 * durations[category]
                        / surgery_sec
                    )

                poor_signal_sec = sum(
                    durations[c] for c in [
                        "blank_invalid",
                        "partly_invalid",
                        "near_zero",
                        "flatline",
                        "low_amplitude"
                    ]
                )

                result["poor_signal_pct_of_recorded"] = (
                    100 * poor_signal_sec / recorded_sec
                    if recorded_sec > 0 else np.nan
                )

                results.append(result)

        except Exception as e:

            errors.append({
                "LOG_ID": log_id,
                "error": str(e)
            })

    ################################
    # 3. Generate summary
    ################################

    df_result = pd.DataFrame(results)

    if df_result.empty:
        print("No completed procedures.")
        print(pd.DataFrame(errors))
        return

    summary_rows = []

    for (channel, group), data in df_result.groupby(
        ["channel", "group"]
    ):

        summary = {
            "channel": channel,
            "group": group,
            "LOG_IDs": len(data),
            "no_recording_LOG_IDs":
                (data["recorded_sec"] == 0).sum(),
            "recorded_pct_median":
                data["recorded_pct"].median(),
            "poor_signal_pct_median":
                data["poor_signal_pct_of_recorded"].median(),
            "majority_poor_signal_LOG_IDs": (
                data["poor_signal_pct_of_recorded"] >= 50
            ).sum()
        }

        for category in categories:

            summary[f"{category}_LOG_IDs"] = (
                data[f"{category}_sec"] > 0
            ).sum()

            summary[f"{category}_fragments"] = (
                data[f"{category}_fragments"].sum()
            )

            summary[f"{category}_pct"] = (
                100 * data[f"{category}_sec"].sum()
                / data["surgery_sec"].sum()
            )

        summary["no_recording_pct"] = (
            100 * data["no_recording_sec"].sum()
            / data["surgery_sec"].sum()
        )

        summary_rows.append(summary)

    df_summary = pd.DataFrame(summary_rows)

    print("\nART original waveform quality summary:")

    print(
        df_summary[[
            "channel",
            "group",
            "LOG_IDs",
            "no_recording_LOG_IDs",
            "recorded_pct_median",
            "poor_signal_pct_median",
            "majority_poor_signal_LOG_IDs"
        ]].round(3).to_string(index=False)
    )

    print("\nLOG_IDs containing each waveform condition:")

    print(
        df_summary[
            ["channel", "group", "LOG_IDs"]
            + [f"{c}_LOG_IDs" for c in categories]
        ].to_string(index=False)
    )

    print("\nFragment counts:")

    print(
        df_summary[
            ["channel", "group"]
            + [f"{c}_fragments" for c in categories]
        ].to_string(index=False)
    )

    print("\nPercentage of total surgical duration:")

    print(
        df_summary[
            ["channel", "group", "no_recording_pct"]
            + [f"{c}_pct" for c in categories]
        ].round(3).to_string(index=False)
    )

    ################################
    # 4. Plot waveform quality
    ################################

    plot_columns = [
        "adequate_amplitude_pct",
        "low_amplitude_pct",
        "flatline_pct",
        "near_zero_pct",
        "blank_invalid_pct",
        "partly_invalid_pct",
        "too_short_pct",
        "no_recording_pct"
    ]

    labels = [
        "Adequate amplitude",
        "Low amplitude",
        "Flatline",
        "Near zero",
        "Blank / invalid",
        "Partly invalid",
        "Too short",
        "No recording"
    ]

    colours = [
        "#2E8B57",
        "#F4A261",
        "#E76F51",
        "#D62828",
        "#780000",
        "#9467BD",
        "#A0A0A0",
        "#D9D9D9"
    ]

    plot_df = df_summary.copy()

    plot_df["label"] = (
        plot_df["channel"]
        + " | "
        + plot_df["group"]
    )

    plot_df = plot_df.set_index("label")

    ax = plot_df[plot_columns].plot(
        kind="barh",
        stacked=True,
        figsize=(13, 5),
        color=colours,
        width=0.65
    )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of total surgical duration (%)")
    ax.set_ylabel("")
    ax.set_title("Original intraoperative ART waveform quality")

    ax.legend(
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=False
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "ART_raw_quality_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    ################################
    # 5. Export compact summaries
    ################################

    df_result.to_csv(
        output_dir / "ART_raw_quality_procedures.csv",
        index=False
    )

    df_summary.to_csv(
        output_dir / "ART_raw_quality_summary.csv",
        index=False
    )

    print(f"\nErrors: {len(errors)}")

    if errors:
        print(pd.DataFrame(errors).to_string(index=False))

    print(f"\nOutput: {output_dir}")

    return df_result, df_summary



def investigate_ge_art_failed_waveforms(n_examples=5):
    """
    Investigate near-zero and adequate-amplitude GE_ART fragments
    from the previously selected failed procedures.

    Keyword arguments:
    n_examples: Maximum number of representative procedures
        plotted for each waveform condition.
    """

    import matplotlib.pyplot as plt

    ################################
    # 1. Configuration
    ################################

    output_dir = BASE / "GE_ART_failed_waveforms"
    output_dir.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(
        BASE / "ART_raw_quality" / "ART_raw_quality_procedures.csv",
        dtype={"LOG_ID": str}
    )

    cohort = cohort.loc[
        (cohort["channel"] == "GE_ART")
        & (cohort["group"] == "Fail")
    ].copy()

    print("\nInvestigation cohort:")
    print(f"LOG_IDs: {len(cohort):,}")

    conditions = [
        "near_zero",
        "adequate_amplitude"
    ]

    example_ids = {}

    for condition in conditions:

        column = f"{condition}_sec"

        example_ids[condition] = set(
            cohort.loc[cohort[column] > 0]
            .nlargest(n_examples, column)["LOG_ID"]
        )

    df_files = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files["LOG_ID"] = df_files["LOG_ID"].astype(str)

    grouped = df_files.groupby("LOG_ID")

    records = []
    errors = []

    examples = {
        condition: []
        for condition in conditions
    }

    ################################
    # 2. Investigate raw fragments
    ################################

    for log_id in tqdm(
        cohort["LOG_ID"],
        desc="GE_ART failed waveform investigation",
        unit="procedure"
    ):

        try:

            files = grouped.get_group(log_id)

            boundaries = standardise_surgical_timestamps(
                files["IN_OR_DTTM"].iloc[0],
                files["OUT_OR_DTTM"].iloc[0]
            )

            in_or = boundaries["IN_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            segments = load_art_segments_for_screening(files)

            df_art = segments.loc[
                segments["channel"] == "GE_ART"
            ].copy()

            df_art = df_art.sort_values(
                "timestamp", kind="stable"
            ).reset_index(drop=True)

            procedure_records = []

            ################################
            # 3. Fragment-level assessment
            ################################

            for row in df_art.itertuples(index=False):

                fs = float(row.sample_rate_hz)

                raw = np.asarray(
                    row.raw_values,
                    dtype=float
                )

                if (
                    not np.isfinite(fs)
                    or fs <= 0
                    or len(raw) == 0
                ):
                    continue

                timestamp = pd.Timestamp(row.timestamp)

                if timestamp.tzinfo is None:
                    raise ValueError(
                        "Expected timezone-aware timestamp"
                    )

                start = (
                    timestamp - in_or
                ).total_seconds()

                duration = len(raw) / fs
                end = start + duration

                # Match production GE_ART eligibility:
                # complete fragments within surgery.

                if start < 0 or end > surgery_sec:
                    continue

                if duration < 0.5:
                    continue

                gain = float(row.gain_corrected)
                offset = float(row.offset)

                pressure = raw * gain + offset

                invalid = (
                    ~np.isfinite(raw)
                    | np.isin(raw, [-32767, -32768])
                    | ~np.isfinite(pressure)
                )

                if invalid.any():
                    continue

                ################################
                # 4. Classify waveform condition
                ################################

                p5, p95 = np.percentile(
                    pressure, [5, 95]
                )

                amplitude = p95 - p5

                near_zero_fraction = np.mean(
                    np.abs(pressure) < 5
                )

                if near_zero_fraction >= 0.95:

                    condition = "near_zero"

                elif amplitude >= 10:

                    condition = "adequate_amplitude"

                else:

                    continue

                ################################
                # 5. Original pressure statistics
                ################################

                mean_pressure = np.mean(pressure)
                min_pressure = np.min(pressure)
                max_pressure = np.max(pressure)

                raw_values, raw_counts = np.unique(
                    raw, return_counts=True
                )

                dominant_index = np.argmax(raw_counts)

                dominant_raw = raw_values[dominant_index]

                dominant_raw_pct = (
                    100 * raw_counts[dominant_index]
                    / len(raw)
                )

                ################################
                # 6. Actual v3 SQA
                ################################

                quality = assess_ge_art_fragment(
                    raw,
                    fs,
                    gain,
                    offset,
                    use_autocorrelation=False
                )

                if quality["status"] == "Rejected":

                    reason = quality["rejection_reason"]

                else:

                    reason = "Accepted"

                ################################
                # 7. Record independent failures
                ################################

                result = {
                    "LOG_ID": log_id,
                    "condition": condition,
                    "fragment_index": row.Index
                        if hasattr(row, "Index") else None,
                    "start_sec": start,
                    "duration_sec": duration,
                    "sampling_rate": fs,

                    "gain_original": getattr(
                        row, "gain_original", np.nan
                    ),

                    "gain_corrected": gain,
                    "offset": offset,

                    "raw_min": np.min(raw),
                    "raw_max": np.max(raw),
                    "raw_median": np.median(raw),
                    "dominant_raw": dominant_raw,
                    "dominant_raw_pct": dominant_raw_pct,
                    "raw_zero_pct": 100 * np.mean(raw == 0),

                    "mean_pressure": mean_pressure,
                    "min_pressure": min_pressure,
                    "max_pressure": max_pressure,
                    "pressure_p5": p5,
                    "pressure_p95": p95,
                    "pressure_amplitude": amplitude,

                    "near_zero_pct":
                        100 * near_zero_fraction,

                    "digital_saturation": np.isin(
                        raw, [-2048, 2047]
                    ).any(),

                    "mean_below_30":
                        mean_pressure < 30,

                    "mean_above_200":
                        mean_pressure > 200,

                    "minimum_below_0":
                        min_pressure < 0,

                    "maximum_above_300":
                        max_pressure > 300,

                    "amplitude_below_10":
                        amplitude < 10,

                    "amplitude_above_200":
                        amplitude > 200,

                    "SQA_status": quality["status"],
                    "rejection_reason": reason
                }

                for q in range(1, 10):

                    result[f"Q{q}"] = quality.get(
                        f"Q{q}"
                    )

                procedure_records.append(result)

            records.extend(procedure_records)

            ################################
            # 8. Select representative windows
            ################################

            df_procedure = pd.DataFrame(
                procedure_records
            )

            if df_procedure.empty:
                continue

            for condition in conditions:

                if log_id not in example_ids[condition]:
                    continue

                candidates = df_procedure.loc[
                    df_procedure["condition"] == condition
                ]

                if candidates.empty:
                    continue

                median_pressure = candidates[
                    "mean_pressure"
                ].median()

                representative_idx = (
                    candidates["mean_pressure"]
                    .sub(median_pressure)
                    .abs()
                    .idxmin()
                )

                representative = candidates.loc[
                    representative_idx
                ]

                centre = (
                    representative["start_sec"]
                    + representative["duration_sec"] / 2
                )

                window_start = max(0, centre - 5)
                window_end = min(
                    surgery_sec,
                    centre + 5
                )

                plot_segments = []

                for row in df_art.itertuples(index=False):

                    fs = float(row.sample_rate_hz)

                    if not np.isfinite(fs) or fs <= 0:
                        continue

                    start = (
                        pd.Timestamp(row.timestamp) - in_or
                    ).total_seconds()

                    raw = np.asarray(
                        row.raw_values, dtype=float
                    )

                    end = start + len(raw) / fs

                    if (
                        end <= window_start
                        or start >= window_end
                    ):
                        continue

                    t = start + np.arange(len(raw)) / fs

                    pressure = (
                        raw * row.gain_corrected
                        + row.offset
                    )

                    mask = (
                        (t >= window_start)
                        & (t < window_end)
                    )

                    plot_segments.append({
                        "t": t[mask] - window_start,
                        "raw": raw[mask],
                        "pressure": pressure[mask]
                    })

                examples[condition].append({
                    "LOG_ID": log_id,
                    "segments": plot_segments,
                    "representative": representative,
                    "window_start": window_start
                })

        except Exception as e:

            errors.append({
                "LOG_ID": log_id,
                "error": str(e)
            })

    ################################
    # 9. Summarise results
    ################################

    df_result = pd.DataFrame(records)

    if df_result.empty:
        print("No fragments available.")
        print(pd.DataFrame(errors))
        return

    summary = (
        df_result.groupby("condition")
        .agg(
            LOG_IDs=("LOG_ID", "nunique"),
            fragments=("LOG_ID", "size"),
            duration_sec=("duration_sec", "sum"),
            mean_pressure_median=("mean_pressure", "median"),
            amplitude_median=("pressure_amplitude", "median"),
            dominant_raw_pct_median=("dominant_raw_pct", "median"),
            raw_zero_pct_median=("raw_zero_pct", "median")
        )
    )

    print("\nGE_ART waveform condition summary:")
    print(summary.round(3).to_string())

    ################################
    # 10. Actual rejection reasons
    ################################

    reasons = (
        df_result.groupby([
            "condition",
            "rejection_reason"
        ])
        .agg(
            fragments=("LOG_ID", "size"),
            LOG_IDs=("LOG_ID", "nunique"),
            duration_sec=("duration_sec", "sum")
        )
        .reset_index()
    )

    reasons["percentage"] = (
        100 * reasons["fragments"]
        / reasons.groupby("condition")[
            "fragments"
        ].transform("sum")
    )

    print("\nActual v3 SQA rejection reasons:")

    print(
        reasons.sort_values(
            ["condition", "fragments"],
            ascending=[True, False]
        ).round(3).to_string(index=False)
    )

    ################################
    # 11. Independent pressure failures
    ################################

    criteria = [
        "digital_saturation",
        "mean_below_30",
        "mean_above_200",
        "minimum_below_0",
        "maximum_above_300",
        "amplitude_below_10",
        "amplitude_above_200"
    ]

    failure_pct = (
        df_result.groupby("condition")[criteria]
        .mean() * 100
    )

    print("\nIndependent criterion failure percentages:")
    print(failure_pct.T.round(3).to_string())

    ################################
    # 12. Pressure distributions
    ################################

    parameters = [
        "mean_pressure",
        "min_pressure",
        "max_pressure",
        "pressure_amplitude",
        "raw_min",
        "raw_max",
        "raw_median",
        "dominant_raw_pct",
        "raw_zero_pct"
    ]

    for condition in conditions:

        data = df_result.loc[
            df_result["condition"] == condition
        ]

        if data.empty:
            continue

        print(f"\nPressure distribution: {condition}")

        print(
            data[parameters].describe(
                percentiles=[0.05, 0.5, 0.95]
            ).T.round(3).to_string()
        )

    ################################
    # 13. Verify gain and offset
    ################################

    calibration = (
        df_result.groupby(
            [
                "condition",
                "sampling_rate",
                "gain_original",
                "gain_corrected",
                "offset"
            ],
            dropna=False
        )
        .agg(
            LOG_IDs=("LOG_ID", "nunique"),
            fragments=("LOG_ID", "size")
        )
        .reset_index()
    )

    print("\nWaveform calibration summary:")
    print(calibration.to_string(index=False))

    ################################
    # 14. Common near-zero digital values
    ################################

    near_zero = df_result.loc[
        df_result["condition"] == "near_zero"
    ]

    digital_summary = (
        near_zero.groupby(
            [
                "dominant_raw",
                "gain_corrected",
                "offset"
            ],
            dropna=False
        )
        .agg(
            fragments=("LOG_ID", "size"),
            LOG_IDs=("LOG_ID", "nunique"),
            dominant_raw_pct_median=(
                "dominant_raw_pct", "median"
            )
        )
        .sort_values("fragments", ascending=False)
    )

    print("\nMost common dominant near-zero digital values:")

    print(
        digital_summary.head(15)
        .round(3).to_string()
    )

    ################################
    # 15. Plot representative waveforms
    ################################

    for condition in conditions:

        selected = examples[condition]

        if not selected:
            continue

        fig, axes = plt.subplots(
            len(selected),
            2,
            figsize=(15, 3.2 * len(selected)),
            squeeze=False
        )

        for i, example in enumerate(selected):

            representative = example[
                "representative"
            ]

            for segment in example["segments"]:

                # Plot fragments separately to
                # preserve original recording gaps.

                axes[i, 0].plot(
                    segment["t"],
                    segment["raw"],
                    color="tab:blue",
                    linewidth=0.8
                )

                axes[i, 1].plot(
                    segment["t"],
                    segment["pressure"],
                    color="tab:red",
                    linewidth=0.8
                )

            axes[i, 0].set_ylabel(
                "Digital samples"
            )

            axes[i, 1].set_ylabel(
                "Pressure (mmHg)"
            )

            axes[i, 0].set_title(
                f"{example['LOG_ID']} | Original digital"
            )

            axes[i, 1].set_title(
                f"Calibrated | "
                f"{representative['rejection_reason']}"
            )

            axes[i, 1].axhline(
                0, color="black",
                linestyle=":", alpha=0.6
            )

            axes[i, 1].axhline(
                30, color="orange",
                linestyle="--", alpha=0.6
            )

            for ax in axes[i]:

                ax.set_xlabel(
                    "Elapsed window time (s)"
                )

                ax.grid(alpha=0.2)

        fig.suptitle(
            f"Rejected GE_ART: {condition.replace('_', ' ')}",
            fontsize=14
        )

        plt.tight_layout()

        plt.savefig(
            output_dir / f"GE_ART_{condition}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    ################################
    # 16. Export compact summaries only
    ################################

    reasons.to_csv(
        output_dir / "GE_ART_rejection_reasons.csv",
        index=False
    )

    print(f"\nErrors: {len(errors)}")

    if errors:
        print(
            pd.DataFrame(errors)
            .to_string(index=False)
        )

    print(f"\nOutput: {output_dir}")

    return df_result, reasons



def inspect_ge_art_passed_waveforms(n_examples=5):
    """
    Generate representative waveform plots from accepted
    GE_ART procedures.

    Keyword arguments:
    n_examples: Number of accepted procedures to inspect.
    """

    import matplotlib.pyplot as plt

    output_dir = BASE / "GE_ART_passed_waveforms"
    output_dir.mkdir(parents=True, exist_ok=True)

    ################################
    # 1. Select accepted procedures
    ################################

    cohort = pd.read_csv(
        BASE / "ART_raw_quality" / "ART_raw_quality_procedures.csv",
        dtype={"LOG_ID": str}
    )

    cohort = cohort.loc[
        (cohort["channel"] == "GE_ART")
        & (cohort["group"] == "Pass")
    ].nlargest(n_examples, "adequate_amplitude_sec")

    df_files = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files["LOG_ID"] = df_files["LOG_ID"].astype(str)

    grouped = df_files.groupby("LOG_ID")

    fig, axes = plt.subplots(
        len(cohort),
        2,
        figsize=(15, 3.2 * len(cohort)),
        squeeze=False
    )

    results = []
    errors = []

    ################################
    # 2. Inspect accepted waveforms
    ################################

    for i, log_id in enumerate(tqdm(
        cohort["LOG_ID"],
        desc="GE_ART passed waveform inspection"
    )):

        try:

            files = grouped.get_group(log_id)

            boundaries = standardise_surgical_timestamps(
                files["IN_OR_DTTM"].iloc[0],
                files["OUT_OR_DTTM"].iloc[0]
            )

            in_or = boundaries["IN_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            segments = load_art_segments_for_screening(files)

            df_art = segments.loc[
                segments["channel"] == "GE_ART"
            ].sort_values("timestamp").copy()

            df_art = df_art.reset_index(drop=True)

            ################################
            # 3. Find an accepted fragment
            ################################

            accepted = None

            # Search near the middle of surgery.

            df_art["start_sec"] = (
                df_art["timestamp"] - in_or
            ).dt.total_seconds()

            df_art["distance_from_middle"] = (
                df_art["start_sec"] - surgery_sec / 2
            ).abs()

            candidates = df_art.sort_values(
                "distance_from_middle"
            )

            for row in candidates.itertuples(index=False):

                fs = float(row.sample_rate_hz)

                raw = np.asarray(
                    row.raw_values, dtype=float
                )

                if (
                    not np.isfinite(fs)
                    or fs <= 0
                    or len(raw) == 0
                ):
                    continue

                start = row.start_sec
                end = start + len(raw) / fs

                if start < 0 or end > surgery_sec:
                    continue

                quality = assess_ge_art_fragment(
                    raw,
                    fs,
                    row.gain_corrected,
                    row.offset,
                    use_autocorrelation=False
                )

                if quality["status"] in [
                    "Accepted_complete",
                    "Accepted_incomplete"
                ]:

                    accepted = {
                        "start": start,
                        "end": end,
                        "MAP": quality["MAP"],
                        "status": quality["status"],
                        "MAP_method": quality["MAP_method"],
                        "fs": fs
                    }

                    break

            if accepted is None:
                raise ValueError("No accepted fragment found")

            ################################
            # 4. Prepare 10-second window
            ################################

            centre = (
                accepted["start"] + accepted["end"]
            ) / 2

            window_start = max(0, centre - 5)
            window_end = min(
                surgery_sec, window_start + 10
            )

            window = df_art.loc[
                (df_art["start_sec"] >= window_start - 2)
                & (df_art["start_sec"] < window_end)
            ]

            ################################
            # 5. Plot original fragments
            ################################

            for row in window.itertuples(index=False):

                fs = float(row.sample_rate_hz)

                if not np.isfinite(fs) or fs <= 0:
                    continue

                raw = np.asarray(
                    row.raw_values, dtype=float
                )

                t = (
                    row.start_sec
                    + np.arange(len(raw)) / fs
                )

                pressure = (
                    raw * row.gain_corrected
                    + row.offset
                )

                mask = (
                    (t >= window_start)
                    & (t < window_end)
                )

                t = t[mask] - window_start

                axes[i, 0].plot(
                    t,
                    raw[mask],
                    color="tab:blue",
                    linewidth=0.8
                )

                axes[i, 1].plot(
                    t,
                    pressure[mask],
                    color="tab:red",
                    linewidth=0.8
                )

            ################################
            # 6. Reference lines
            ################################

            axes[i, 1].axhline(
                0,
                color="black",
                linestyle=":",
                alpha=0.6
            )

            axes[i, 1].axhline(
                30,
                color="orange",
                linestyle="--",
                alpha=0.6
            )

            ################################
            # 7. Highlight accepted fragment
            ################################

            for ax in axes[i]:

                ax.set_xlabel(
                    "Elapsed window time (s)"
                )

                ax.grid(alpha=0.2)

            axes[i, 0].set_ylabel(
                "Digital samples"
            )

            axes[i, 1].set_ylabel(
                "Pressure (mmHg)"
            )

            axes[i, 0].set_title(
                f"{log_id} | Original digital"
            )

            axes[i, 1].set_title(
                f"Calibrated | {accepted['status']} | "
                f"MAP = {accepted['MAP']:.2f} mmHg"
            )

            results.append({
                "LOG_ID": log_id,
                "sampling_rate": accepted["fs"],
                "SQA_status": accepted["status"],
                "MAP_method": accepted["MAP_method"],
                "MAP": accepted["MAP"]
            })

        except Exception as e:

            errors.append({
                "LOG_ID": log_id,
                "error": str(e)
            })

            for ax in axes[i]:
                ax.set_title(f"{log_id} | Error")

    ################################
    # 8. Export comparison plot
    ################################

    fig.suptitle(
        "Accepted GE_ART waveforms",
        fontsize=14
    )

    plt.tight_layout()

    output_file = (
        output_dir / "GE_ART_passed_waveforms.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    ################################
    # 9. Print summary
    ################################

    print("\nAccepted GE_ART waveform examples:")

    print(
        pd.DataFrame(results)
        .round(3)
        .to_string(index=False)
    )

    print(f"\nErrors: {len(errors)}")

    if errors:
        print(
            pd.DataFrame(errors)
            .to_string(index=False)
        )

    print(f"\nExported: {output_file}")

    return pd.DataFrame(results)


def inspect_art_sqa_retention():

    raw_quality = pd.read_csv(
        BASE / "ART_raw_quality" / "ART_raw_quality_procedures.csv",
        dtype={"LOG_ID": str}
    )

    registry = pd.read_csv(
        BASE / "ART_final_v3" / "ART_features.csv",
        dtype={"LOG_ID": str}
    )

    df = raw_quality.merge(
        registry[[
            "LOG_ID",
            "INVP1_observed_sec",
            "GE_ART_observed_sec"
        ]],
        on="LOG_ID",
        validate="many_to_one"
    )

    df["observed_MAP_sec"] = np.where(
        df["channel"] == "INVP1",
        df["INVP1_observed_sec"],
        df["GE_ART_observed_sec"]
    )

    df["retained_pct"] = (
        100 * df["observed_MAP_sec"]
        / df["recorded_sec"].replace(0, np.nan)
    )

    df["not_retained_pct"] = (
        100 - df["retained_pct"]
    )

    print("\nIndividual LOG_ID retention:")

    print(
        df[[
            "LOG_ID",
            "channel",
            "group",
            "recorded_sec",
            "observed_MAP_sec",
            "retained_pct",
            "not_retained_pct"
        ]]
        .sort_values(["channel", "group", "retained_pct"])
        .round(3)
        .to_string(index=False)
    )

    print("\nMAP retention summary:")

    print(
        df.groupby(["channel", "group"])[
            ["retained_pct", "not_retained_pct"]
        ]
        .describe()
        .round(3)
        .to_string()
    )

    return df



def audit_art_stage_loss(n_per_group=20):

    import os
    import contextlib
    import tempfile

    from collections import Counter
    from unittest.mock import patch

    import mover_waveform_validation as wv

    from waveform_decode import standardise_surgical_timestamps

    registry = pd.read_csv(
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v3"
        / "ART_features.csv"
    )

    inventory = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    inventory["LOG_ID"] = inventory["LOG_ID"].astype(str)
    grouped = inventory.groupby("LOG_ID", sort=False)

    ################################
    # 1. Select validation cohort
    ################################

    cohort = []

    for channel in ["INVP1", "GE_ART"]:

        available = registry.loc[
            registry[f"{channel}_available"]
            .astype(str).str.lower().eq("true")
            & registry[f"{channel}_observed_sec"].notna()
        ]

        for group in ["Pass", "Fail"]:

            candidates = available.loc[
                available[f"{channel}_observed_sec"].gt(0)
                if group == "Pass"
                else available[f"{channel}_observed_sec"].eq(0)
            ]

            selected = candidates.sample(
                n=min(n_per_group, len(candidates)),
                random_state=42
            )

            for log_id in selected["LOG_ID"]:

                cohort.append((str(log_id), channel, group))

    ################################
    # 2. Preserve original functions
    ################################

    original_beats = wv.extract_abp_beat_features
    original_jsqi = wv.assess_abp_jsqi
    original_postprocess = wv.postprocess_abp_blocks
    original_map = wv.consolidate_abp_map_timeseries
    original_fragment = wv.assess_ge_art_fragment

    records = []
    errors = []

    with (
        tempfile.TemporaryDirectory() as temp_dir,
        open(os.devnull, "w") as quiet
    ):

        for log_id, channel, group in tqdm(
            cohort,
            desc="ART stage loss audit"
        ):

            counts = Counter()

            ################################
            # 3. INVP1 diagnostic wrappers
            ################################

            def inspect_beats(signal, fs):

                valid = np.isfinite(signal)

                counts["finite_signal_sec"] += valid.sum() / fs

                edges = np.diff(
                    np.r_[False, valid, False].astype(int)
                )

                lengths = (
                    np.flatnonzero(edges == -1)
                    - np.flatnonzero(edges == 1)
                )

                counts["short_run_sec"] += (
                    lengths[lengths < np.ceil(8 * fs)].sum()
                    / fs
                )

                return original_beats(signal, fs)

            def inspect_jsqi(beats):

                quality = original_jsqi(beats)

                if not quality.empty:

                    counts["candidate_beats"] += len(quality)

                    counts["physiological_pass"] += (
                        ~quality["Combined_bad"]
                    ).sum()

                    counts["onset_only_rejection"] += (
                        ~quality["Combined_bad"]
                        & ~quality["Isolated_good_beat"]
                        & quality["Insufficient_onsets"]
                    ).sum()

                    counts["isolated_good_rejection"] += (
                        quality["Isolated_good_beat"]
                    ).sum()

                    counts["final_accepted_beats"] += (
                        ~quality["Final_bad"]
                    ).sum()

                return quality

            def inspect_postprocess(blocks):

                counts["before_postprocess_sec"] += sum(
                    np.isfinite(b["filtered"]).sum() / b["fs"]
                    for b in blocks
                )

                processed = original_postprocess(blocks)

                counts["after_postprocess_sec"] += sum(
                    np.isfinite(b["filtered"]).sum() / b["fs"]
                    for b in processed
                )

                return processed

            def inspect_map(
                blocks,
                min_coverage=0.90,
                allowed_channels=("INVP1",)
            ):

                baseline = original_map(
                    blocks,
                    min_coverage=min_coverage,
                    allowed_channels=allowed_channels
                )

                comparison = original_map(
                    blocks,
                    min_coverage=0.0,
                    allowed_channels=allowed_channels
                )

                counts["MAP_bins_before_90pct"] += (
                    comparison["MAP"].notna().sum()
                )

                counts["MAP_bins_after_90pct"] += (
                    baseline["MAP"].notna().sum()
                )

                return baseline

            ################################
            # 4. GE_ART diagnostic wrapper
            ################################

            def inspect_fragment(*args, **kwargs):

                result = original_fragment(*args, **kwargs)

                counts["total_fragments"] += 1
                counts["complete_cycles"] += result["complete_cycles"]
                counts["accepted_cycles"] += result["accepted_cycles"]

                if result["status"] == "Rejected":

                    counts["rejected_fragments"] += 1

                    reason = result["rejection_reason"]

                    counts[f"rejected_{reason}"] += 1

                    if result["accepted_cycles"] > 0:

                        counts["partially_valid_fragments"] += 1

                        counts["discarded_valid_cycles"] += (
                            result["accepted_cycles"]
                        )

                return result

            ################################
            # 5. Run unchanged V3 pipeline
            ################################

            try:

                files = grouped.get_group(log_id)

                boundaries = standardise_surgical_timestamps(
                    files["IN_OR_DTTM"].iloc[0],
                    files["OUT_OR_DTTM"].iloc[0]
                )

                in_or = boundaries["IN_OR_UTC"]
                out_or = boundaries["OUT_OR_UTC"]

                with (
                    contextlib.redirect_stdout(quiet),
                    contextlib.redirect_stderr(quiet)
                ):

                    segments = wv.load_art_segments_for_screening(
                        files
                    )

                    if channel == "INVP1":

                        with (
                            patch.object(wv, "OUTPUT_DIR", temp_dir),
                            patch.object(
                                wv, "extract_abp_beat_features",
                                inspect_beats
                            ),
                            patch.object(
                                wv, "assess_abp_jsqi",
                                inspect_jsqi
                            ),
                            patch.object(
                                wv, "postprocess_abp_blocks",
                                inspect_postprocess
                            ),
                            patch.object(
                                wv, "consolidate_abp_map_timeseries",
                                inspect_map
                            )
                        ):

                            intervals = wv.screen_invp1_coverage(
                                segments.loc[
                                    segments["channel"] == "INVP1"
                                ],
                                in_or,
                                out_or,
                                return_intervals=True
                            )

                    else:

                        with patch.object(
                            wv,
                            "assess_ge_art_fragment",
                            inspect_fragment
                        ):

                            intervals, _, _ = (
                                wv.extract_ge_art_map_intervals(
                                    segments,
                                    in_or,
                                    out_or,
                                    max_gap_sec=0.0,
                                    use_autocorrelation=False
                                )
                            )

                counts["observed_MAP_sec"] = (
                    intervals["duration_sec"].sum()
                    if not intervals.empty else 0.0
                )

                records.append({
                    "LOG_ID": log_id,
                    "channel": channel,
                    "group": group,
                    **dict(counts)
                })

            except Exception as e:

                errors.append({
                    "LOG_ID": log_id,
                    "channel": channel,
                    "error": str(e)
                })

    ################################
    # 6. Summarise results
    ################################

    result = pd.DataFrame(records)

    if result.empty:

        print("No completed procedures.")
        print(pd.DataFrame(errors))
        return result

    invp1 = result.loc[result["channel"] == "INVP1"]
    ge_art = result.loc[result["channel"] == "GE_ART"]

    print("\nINVP1 stage loss summary:")

    invp1_columns = [
        "finite_signal_sec",
        "short_run_sec",
        "candidate_beats",
        "physiological_pass",
        "onset_only_rejection",
        "isolated_good_rejection",
        "final_accepted_beats",
        "before_postprocess_sec",
        "after_postprocess_sec",
        "MAP_bins_before_90pct",
        "MAP_bins_after_90pct",
        "observed_MAP_sec"
    ]

    print(
        invp1.reindex(
            columns=["group"] + invp1_columns
        )
        .groupby("group")
        .sum()
        .T.round(3)
    )

    print("\nGE_ART stage loss summary:")

    ge_art_columns = [
        "total_fragments",
        "rejected_fragments",
        "complete_cycles",
        "accepted_cycles",
        "partially_valid_fragments",
        "discarded_valid_cycles",
        "observed_MAP_sec"
    ]

    ge_art_columns += [
        c for c in ge_art.columns
        if c.startswith("rejected_")
        and c != "rejected_fragments"
    ]

    print(
        ge_art.reindex(
            columns=["group"] + ge_art_columns
        )
        .groupby("group")
        .sum()
        .T.round(3)
    )

    print(f"\nCompleted: {len(result)}")
    print(f"Errors: {len(errors)}")

    if errors:
        print(pd.DataFrame(errors).to_string(index=False))

    return result



def inspect_ge_art_event_assessability(n_per_group=10):

    import os
    import contextlib

    from waveform_decode import standardise_surgical_timestamps

    from mover_waveform_validation import (
        load_art_segments_for_screening,
        extract_ge_art_map_intervals
    )

    MIN_EVENT_SEC = 60.0
    GAP_TOLERANCE_SEC = 1e-6

    ################################
    # 1. Load existing ART results
    ################################

    registry = pd.read_csv(
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v3"
        / "ART_features.csv",
        dtype={"LOG_ID": str}
    )

    candidates = registry.loc[
        registry["ART_selected_channel"] == "GE_ART"
    ].copy()

    print(f"\nGE_ART selected LOG_IDs: {len(candidates):,}")

    ################################
    # 2. Select validation cohort
    ################################

    high_coverage = candidates.nlargest(
        n_per_group,
        "ART_observed_coverage_pct"
    ).copy()

    high_coverage["group"] = "High_coverage"

    remaining = candidates.loc[
        ~candidates["LOG_ID"].isin(high_coverage["LOG_ID"])
    ]

    random_sample = remaining.sample(
        n=min(n_per_group, len(remaining)),
        random_state=42
    ).copy()

    random_sample["group"] = "Random"

    cohort = pd.concat(
        [high_coverage, random_sample],
        ignore_index=True
    )

    ################################
    # 3. Load waveform inventory
    ################################

    inventory = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    inventory["LOG_ID"] = inventory["LOG_ID"].astype(str)

    grouped = inventory.groupby("LOG_ID", sort=False)

    records = []
    errors = []

    ################################
    # 4. Inspect continuous MAP runs
    ################################

    with open(os.devnull, "w") as quiet:

        for row in tqdm(
            cohort.itertuples(index=False),
            total=len(cohort),
            desc="GE_ART event assessability"
        ):

            try:

                files = grouped.get_group(row.LOG_ID)

                boundaries = standardise_surgical_timestamps(
                    files["IN_OR_DTTM"].iloc[0],
                    files["OUT_OR_DTTM"].iloc[0]
                )

                in_or = boundaries["IN_OR_UTC"]
                out_or = boundaries["OUT_OR_UTC"]

                with (
                    contextlib.redirect_stdout(quiet),
                    contextlib.redirect_stderr(quiet)
                ):

                    segments = load_art_segments_for_screening(
                        files
                    )

                    intervals, _, surgery_sec = (
                        extract_ge_art_map_intervals(
                            segments,
                            in_or,
                            out_or,
                            max_gap_sec=0.0,
                            use_autocorrelation=False
                        )
                    )

                intervals = intervals.sort_values(
                    "start_sec"
                ).reset_index(drop=True)

                starts = intervals["start_sec"].to_numpy()
                ends = intervals["end_sec"].to_numpy()

                ################################
                # Identify continuous MAP runs
                ################################

                if len(intervals) > 0:

                    gaps = starts[1:] - ends[:-1]

                    breaks = np.flatnonzero(
                        gaps > GAP_TOLERANCE_SEC
                    ) + 1

                    run_start_indices = np.r_[0, breaks]

                    run_end_indices = np.r_[
                        breaks - 1,
                        len(intervals) - 1
                    ]

                    run_durations = (
                        ends[run_end_indices]
                        - starts[run_start_indices]
                    )

                else:

                    gaps = np.array([])
                    run_durations = np.array([])

                qualifying_runs = run_durations[
                    run_durations >= MIN_EVENT_SEC
                ]

                observed_sec = (
                    intervals["duration_sec"].sum()
                    if not intervals.empty else 0.0
                )

                positive_gaps = gaps[
                    gaps > GAP_TOLERANCE_SEC
                ]

                ################################
                # Record assessability
                ################################

                records.append({

                    "LOG_ID": row.LOG_ID,
                    "group": row.group,

                    "surgery_minutes": surgery_sec / 60,

                    "MAP_coverage_pct":
                        100 * observed_sec / surgery_sec,

                    "observed_MAP_sec": observed_sec,

                    "registry_match": np.isclose(
                        observed_sec,
                        row.GE_ART_observed_sec,
                        atol=1e-6,
                        rtol=0
                    ),

                    "continuous_runs": len(run_durations),

                    "median_run_sec":
                        np.median(run_durations)
                        if len(run_durations) else np.nan,

                    "longest_run_sec":
                        np.max(run_durations)
                        if len(run_durations) else 0.0,

                    "median_gap_sec":
                        np.median(positive_gaps)
                        if len(positive_gaps) else np.nan,

                    "runs_ge_60sec":
                        len(qualifying_runs),

                    "assessable_duration_sec":
                        qualifying_runs.sum(),

                    "assessable_coverage_pct":
                        100 * qualifying_runs.sum() / surgery_sec,

                    "event_assessable":
                        len(qualifying_runs) > 0,

                    "hypo_dur_65": row.hypo_dur_65,

                    "num_hypo_events_65":
                        row.num_hypo_events_65,

                    "hypo_dur_55": row.hypo_dur_55,

                    "num_hypo_events_55":
                        row.num_hypo_events_55

                })

            except Exception as e:

                errors.append({
                    "LOG_ID": row.LOG_ID,
                    "error": str(e)
                })

    ################################
    # 5. Display results
    ################################

    result = pd.DataFrame(records)

    if result.empty:

        print("No completed procedures.")
        print(pd.DataFrame(errors))
        return result

    print("\nIndividual GE_ART event assessability:")

    print(
        result.round(3).to_string(index=False)
    )

    print("\nEvent assessability summary:")

    print(
        result.groupby("group").agg(

            LOG_IDs=("LOG_ID", "nunique"),

            registry_matches=("registry_match", "sum"),

            coverage_median_pct=(
                "MAP_coverage_pct", "median"
            ),

            longest_run_median_sec=(
                "longest_run_sec", "median"
            ),

            longest_run_max_sec=(
                "longest_run_sec", "max"
            ),

            median_gap_sec=(
                "median_gap_sec", "median"
            ),

            total_runs_ge_60sec=(
                "runs_ge_60sec", "sum"
            ),

            assessable_LOG_IDs=(
                "event_assessable", "sum"
            ),

            assessable_coverage_median_pct=(
                "assessable_coverage_pct", "median"
            )

        ).round(3).to_string()
    )

    print("\nOverall event assessability:")

    print(result["event_assessable"].value_counts())

    print(f"\nCompleted: {len(result)}")
    print(f"Errors: {len(errors)}")

    if errors:

        print(pd.DataFrame(errors).to_string(index=False))

    return result


def inspect_art_arterial_line_availability():

    registry = pd.read_csv(
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v3"
        / "ART_features.csv",
        dtype={"LOG_ID": str}
    )

    lda = pd.read_csv(
        CSV_M_LDA,
        low_memory=False
    )

    lda.columns = lda.columns.str.upper()
    lda["LOG_ID"] = lda["LOG_ID"].astype(str)

    ################################
    # 1. Identify arterial line records
    ################################

    text_columns = [
        c for c in [
            "FLO_MEAS_NAME",
            "DESCRIPTION",
            "LINE_GROUP_NAME"
        ]
        if c in lda.columns
    ]

    text = (
        lda[text_columns]
        .fillna("")
        .astype(str)
        .agg(" | ".join, axis=1)
    )

    arterial_mask = text.str.contains(
        r"\barterial\s+line\b"
        r"|\barterial\s+catheter\b"
        r"|\ba[- ]line\b",
        case=False,
        regex=True,
        na=False
    )

    arterial = lda.loc[arterial_mask].copy()

    print("\nIdentified arterial line device names:")

    print(
        arterial["FLO_MEAS_NAME"]
        .value_counts()
        .to_string()
    )

    arterial_ids = set(arterial["LOG_ID"])

    registry["arterial_line_documented"] = (
        registry["LOG_ID"].isin(arterial_ids)
    )

    ################################
    # 2. Compare with ART SQA results
    ################################

    print("\nArterial line documentation by ART status:")

    print(
        pd.crosstab(
            registry["ART_selection_status"],
            registry["arterial_line_documented"],
            margins=True
        )
    )

    records = []

    for channel in ["INVP1", "GE_ART"]:

        available = registry.loc[
            registry[f"{channel}_available"]
            .astype(str).str.lower().eq("true")
            & registry[f"{channel}_observed_sec"].notna()
        ].copy()

        available["SQA_status"] = np.where(
            available[f"{channel}_observed_sec"] > 0,
            "Pass",
            "Fail"
        )

        for group, data in available.groupby("SQA_status"):

            documented = data["arterial_line_documented"].sum()

            records.append({

                "channel": channel,
                "SQA_status": group,

                "LOG_IDs": len(data),

                "arterial_line_documented":
                    documented,

                "no_arterial_line_documented":
                    len(data) - documented,

                "documented_pct":
                    100 * documented / len(data)

            })

    summary = pd.DataFrame(records)

    print("\nART SQA versus arterial line documentation:")

    print(
        summary.round(3).to_string(index=False)
    )

    return summary



def compare_art_v3_v4():

    base = Path(WAVEFORM_VALIDATION_DIR_M)

    v3 = pd.read_csv(
        base / "ART_final_v3" / "ART_features.csv",
        dtype={"LOG_ID": str}
    )

    v4 = pd.read_csv(
        base / "ART_final_v4" / "ART_features_test.csv",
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

    for df in [v3, v4]:

        df["available_features"] = (
            df[ART_FEATURES].notna().sum(axis=1)
        )

    ################################
    # Match identical LOG_IDs
    ################################

    comparison = v3.merge(
        v4,
        on="LOG_ID",
        suffixes=("_v3", "_v4"),
        how="inner",
        validate="one_to_one"
    )

    if len(comparison) != len(v4):

        raise ValueError(
            "V3 and V4 cohort mismatch"
        )

    ################################
    # Feature recovery and loss
    ################################

    comparison["recovered"] = (

        comparison["available_features_v3"].eq(0)

        & comparison["available_features_v4"].gt(0)

    )

    comparison["lost"] = (

        comparison["available_features_v3"].gt(0)

        & comparison["available_features_v4"].eq(0)

    )

    comparison["feature_gain"] = (

        comparison["available_features_v4"]

        - comparison["available_features_v3"]

    )

    comparison["coverage_change_pp"] = (

        comparison["ART_observed_coverage_pct_v4"]

        - comparison["ART_observed_coverage_pct_v3"]

    )

    comparison["INVP1_coverage_change_pp"] = (

        comparison["INVP1_coverage_pct_v4"]

        - comparison["INVP1_coverage_pct_v3"]

    )

    comparison["GE_ART_coverage_change_pp"] = (

        comparison["GE_ART_coverage_pct_v4"]

        - comparison["GE_ART_coverage_pct_v3"]

    )

    ################################
    # Individual LOG_ID comparison
    ################################

    columns = [
        "LOG_ID",
        "ART_selection_status_v3",
        "ART_selection_status_v4",
        "ART_selected_channel_v3",
        "ART_selected_channel_v4",
        "ART_observed_coverage_pct_v3",
        "ART_observed_coverage_pct_v4",
        "coverage_change_pp",
        "available_features_v3",
        "available_features_v4",
        "feature_gain"
    ]

    print("\nIndividual LOG_ID comparison:")

    print(
        comparison[columns]
        .round(3)
        .to_string(index=False)
    )

    ################################
    # Status transition
    ################################

    print("\nART selection status transition:")

    print(
        pd.crosstab(
            comparison["ART_selection_status_v3"],
            comparison["ART_selection_status_v4"],
            margins=True
        )
    )

    ################################
    # Availability summary
    ################################

    summary = pd.DataFrame({

        "Metric": [
            "Total LOG_IDs",
            "Usable LOG_IDs",
            "No available predictors",
            "Processing errors",
            "Total available predictor values"
        ],

        "V3": [
            len(comparison),

            comparison[
                "available_features_v3"
            ].gt(0).sum(),

            comparison[
                "available_features_v3"
            ].eq(0).sum(),

            comparison[
                "ART_selection_status_v3"
            ].eq("Processing_error").sum(),

            comparison[
                "available_features_v3"
            ].sum()
        ],

        "V4": [
            len(comparison),

            comparison[
                "available_features_v4"
            ].gt(0).sum(),

            comparison[
                "available_features_v4"
            ].eq(0).sum(),

            comparison[
                "ART_selection_status_v4"
            ].eq("Processing_error").sum(),

            comparison[
                "available_features_v4"
            ].sum()
        ]

    })

    summary["Difference"] = (
        summary["V4"] - summary["V3"]
    )

    print("\nV3 versus V4 availability:")

    print(
        summary.to_string(index=False)
    )

    ################################
    # Recovered and lost procedures
    ################################

    print(
        f"\nRecovered LOG_IDs: "
        f"{comparison['recovered'].sum()}"
    )

    print(
        comparison.loc[
            comparison["recovered"],
            columns
        ].round(3).to_string(index=False)
    )

    print(
        f"\nLost LOG_IDs: "
        f"{comparison['lost'].sum()}"
    )

    print(
        comparison.loc[
            comparison["lost"],
            columns
        ].round(3).to_string(index=False)
    )

    ################################
    # Channel-specific coverage changes
    ################################

    print("\nChannel-specific coverage changes:")

    print(

        comparison[
            [
                "INVP1_coverage_change_pp",
                "GE_ART_coverage_change_pp",
                "coverage_change_pp"
            ]
        ].describe().round(3)

    )

    ################################
    # Feature value agreement
    ################################

    same_channel = comparison.loc[

        comparison["ART_selected_channel_v3"].notna()

        & comparison["ART_selected_channel_v3"].eq(
            comparison["ART_selected_channel_v4"]
        )

    ]

    records = []

    for feature in ART_FEATURES:

        difference = (

            same_channel[f"{feature}_v4"]

            - same_channel[f"{feature}_v3"]

        ).dropna()

        records.append({

            "feature": feature,
            "comparable_LOG_IDs": len(difference),
            "mean_change": difference.mean(),
            "median_change": difference.median(),
            "max_absolute_change": difference.abs().max()
        })

    print("\nFeature value comparison (same selected channel):")

    print(
        pd.DataFrame(records)
        .round(4)
        .to_string(index=False)
    )

    return comparison



def test_ge_art_partial_cycle_retention():

    from unittest.mock import patch

    import mover_waveform_validation as wv

    from waveform_decode import standardise_surgical_timestamps

    ################################
    # 1. Validation cohort
    ################################

    fail_ids = [
        "032659bd2ae22186",
        "0dd4ef896617aa58",
        "18abdac79b497bf7",
        "1bf1cd015fa7ac6c",
        "3563cfadb75f60ad",
        "3d04812db98cf947",
        "72a579bc00553db1",
        "7fcefd5ca7626f8e",
        "803da2d92f477381",
        "9983f83f0ddafe54",
        "9f175e312933c73f",
        "a085c1d851f00fc7",
        "aa15b469b82d5e0e",
        "b1260321a0096e45",
        "b39d00ed6d6c52ef",
        "c25bc784bc720663",
        "c3a6d4612d09df2b",
        "cb4acbf804392441",
        "d6c3cbb7667a79c2",
        "ec539739205b16cb"
    ]

    pass_ids = [
        "4a174a0d5e629946",
        "eb4713f5f37e901b",
        "6170a928b2b5a9b3",
        "d4bb139f08a8311d",
        "530394011b96eb7d",
        "39be5f283236073f",
        "120e9d749240b279",
        "f252537d1b78d3c0",
        "0b08dfa7a06e5079",
        "a57df6ec9e2b25b9",
        "7f57f3f92c305be4",
        "f73631d321f822b3",
        "34fb57fb38f9bf46",
        "bb2fa1beb4af945e",
        "b191521efda8f629",
        "b4832cace65ca6de",
        "34478924fcc46247",
        "914d52b107e7245f",
        "105d2ec4f97a1150",
        "e244f02f7aa9bcd8"
    ]

    cohort = pd.DataFrame({

        "LOG_ID": fail_ids + pass_ids,

        "group": (
            ["Fail"] * len(fail_ids)
            + ["Pass"] * len(pass_ids)
        )
    })

    ################################
    # 2. Load aligned inventory
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    grouped = df_aligned.groupby("LOG_ID")

    ################################
    # 3. Reproduce previous SQA
    ################################

    updated_sqa = wv.assess_ge_art_fragment

    def baseline_sqa(*args, **kwargs):

        result = updated_sqa(*args, **kwargs)

        # Reproduce the previous conservative policy:
        # reject partially valid fragments entirely.
        if result["status"] == "Accepted_partial":

            result["status"] = "Rejected"
            result["MAP"] = np.nan
            result["MAP_method"] = None

            result["rejection_reason"] = (
                "Beat_quality_failure"
            )

        return result

    ################################
    # 4. Compare both methodologies
    ################################

    records = []
    errors = []

    for row in tqdm(
        cohort.itertuples(index=False),
        total=len(cohort),
        desc="GE_ART partial cycle retention",
        unit="procedure"
    ):

        try:

            files = grouped.get_group(row.LOG_ID)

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

            boundaries = standardise_surgical_timestamps(
                in_values[0],
                out_values[0]
            )

            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            ################################
            # Decode waveform only once
            ################################

            segments = wv.load_art_segments_for_screening(
                files
            )

            segments = segments.loc[
                segments["channel"] == "GE_ART"
            ].copy()

            if segments.empty:

                raise ValueError("No GE_ART fragments")

            ################################
            # Previous conservative methodology
            ################################

            with patch.object(
                wv,
                "assess_ge_art_fragment",
                baseline_sqa
            ):

                baseline, _, _ = (
                    wv.extract_ge_art_map_intervals(
                        segments,
                        in_or=in_or,
                        out_or=out_or,
                        max_gap_sec=0.0,
                        use_autocorrelation=False
                    )
                )

            ################################
            # Updated partial-cycle methodology
            ################################

            updated, _, _ = (
                wv.extract_ge_art_map_intervals(
                    segments,
                    in_or=in_or,
                    out_or=out_or,
                    max_gap_sec=0.0,
                    use_autocorrelation=False
                )
            )

            baseline_sec = float(
                baseline["duration_sec"].sum()
            )

            updated_sec = float(
                updated["duration_sec"].sum()
            )

            partial = updated.loc[
                updated["SQA_status"] == "Accepted_partial"
            ]

            partial_sec = float(
                partial["duration_sec"].sum()
            )

            ################################
            # Extract ART predictors
            ################################

            features_baseline = (
                wv.extract_ge_art_interval_features(
                    baseline,
                    surgery_sec=surgery_sec
                )
            )

            features_updated = (
                wv.extract_ge_art_interval_features(
                    updated,
                    surgery_sec=surgery_sec
                )
            )

            # Preserve the previous GE_ART policy:
            # event-based predictors are not validated
            # because of structural recording gaps.
            event_features = [
                "num_hypo_events_65",
                "len_hypo_event_avg_65",
                "num_hypo_events_55",
                "len_hypo_event_avg_55"
            ]

            for feature in event_features:

                features_baseline[feature] = np.nan
                features_updated[feature] = np.nan

            available_baseline = sum(
                np.isfinite(value)
                for value in features_baseline.values()
            )

            available_updated = sum(
                np.isfinite(value)
                for value in features_updated.values()
            )

            ################################
            # Store comparison results
            ################################

            records.append({

                "LOG_ID": row.LOG_ID,

                "group": row.group,

                "surgery_minutes": surgery_sec / 60,

                "baseline_observed_sec": baseline_sec,

                "updated_observed_sec": updated_sec,

                "additional_observed_sec": (
                    updated_sec - baseline_sec
                ),

                "baseline_coverage_pct": (
                    100 * baseline_sec / surgery_sec
                ),

                "updated_coverage_pct": (
                    100 * updated_sec / surgery_sec
                ),

                "coverage_gain_pp": (
                    100
                    * (updated_sec - baseline_sec)
                    / surgery_sec
                ),

                "retained_partial_cycles": len(partial),

                "partial_cycle_sec": partial_sec,

                "baseline_pass": baseline_sec > 0,

                "updated_pass": updated_sec > 0,

                "recovered_LOG_ID": (
                    baseline_sec == 0
                    and updated_sec > 0
                ),

                "lost_LOG_ID": (
                    baseline_sec > 0
                    and updated_sec == 0
                ),

                "available_features_baseline": (
                    available_baseline
                ),

                "available_features_updated": (
                    available_updated
                )
            })

        except Exception as e:

            errors.append({

                "LOG_ID": row.LOG_ID,

                "error": str(e)
            })

    ################################
    # 5. Individual comparison
    ################################

    result = pd.DataFrame(records)

    if result.empty:

        print("No completed procedures.")
        print(pd.DataFrame(errors))

        return result

    print("\nIndividual GE_ART comparison:")

    print(
        result.round(3).to_string(index=False)
    )

    ################################
    # 6. Summary
    ################################

    summary = result.groupby("group").agg(

        LOG_IDs=("LOG_ID", "count"),

        baseline_pass=("baseline_pass", "sum"),

        updated_pass=("updated_pass", "sum"),

        recovered_LOG_IDs=("recovered_LOG_ID", "sum"),

        lost_LOG_IDs=("lost_LOG_ID", "sum"),

        baseline_observed_sec=(
            "baseline_observed_sec", "sum"
        ),

        updated_observed_sec=(
            "updated_observed_sec", "sum"
        ),

        additional_observed_sec=(
            "additional_observed_sec", "sum"
        ),

        retained_partial_cycles=(
            "retained_partial_cycles", "sum"
        ),

        partial_cycle_sec=("partial_cycle_sec", "sum"),

        coverage_gain_median_pp=(
            "coverage_gain_pp", "median"
        ),

        coverage_gain_max_pp=(
            "coverage_gain_pp", "max"
        )
    )

    print("\nGE_ART partial cycle retention summary:")

    print(
        summary.T.round(3).to_string()
    )

    ################################
    # 7. Feature availability
    ################################

    print("\nAvailable predictors comparison:")

    print(
        result.groupby("group")[
            [
                "available_features_baseline",
                "available_features_updated"
            ]
        ].sum().to_string()
    )

    ################################
    # 8. Check for unexpected coverage loss
    ################################

    coverage_loss = result.loc[
        result["additional_observed_sec"] < -1e-6
    ]

    print("\nLOG_IDs with reduced MAP coverage:")

    if coverage_loss.empty:

        print("None")

    else:

        print(
            coverage_loss.round(3)
            .to_string(index=False)
        )

    print(f"\nCompleted: {len(result)}")
    print(f"Errors: {len(errors)}")

    if errors:

        print(
            pd.DataFrame(errors)
            .to_string(index=False)
        )

    return result




def plot_rejected_ge_art_full_surgery():

    from pathlib import Path
    from zoneinfo import ZoneInfo

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    import mover_waveform_validation as wv

    from waveform_decode import standardise_surgical_timestamps

    ################################
    # 1. Select rejected procedures
    ################################

    log_ids = [
        "0dd4ef896617aa58",
        "803da2d92f477381",
        "9f175e312933c73f"
    ]

    LOCAL_TZ = ZoneInfo("America/Los_Angeles")

    OUTPUT_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "GE_ART_full_surgery_rejected"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ################################
    # 2. Load aligned inventory
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    ################################
    # SQA colours
    ################################

    colours = {

        "Near_zero": "#808080",

        "Pressure_plausibility": "#d62728",

        "Suspected_saturation": "#9467bd",

        "Beat_quality_failure": "#ff7f0e",

        "Fragment_quality_failure": "#8c564b",

        "Flatline": "#17becf",

        "Digital_sentinel": "#111111",

        "Nonfinite_pressure": "#e377c2",

        "Accepted_complete": "#2ca02c",

        "Accepted_incomplete": "#66aa55",

        "Accepted_partial": "#bcbd22",

        "Boundary_fragment": "#aaaaaa"
    }

    ################################
    # 3. Process selected procedures
    ################################

    for log_id in tqdm(
        log_ids,
        desc="GE_ART full surgery inspection"
    ):

        try:

            files = df_aligned.loc[
                df_aligned["LOG_ID"] == log_id
            ].copy()

            if files.empty:

                print(f"No recording: {log_id}")

                continue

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

            boundaries = (
                standardise_surgical_timestamps(
                    in_values[0],
                    out_values[0]
                )
            )

            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]

            surgery_sec = boundaries["surgery_sec"]

            ################################
            # 4. Decode original waveform
            ################################

            segments = (
                wv.load_art_segments_for_screening(
                    files
                )
            )

            segments = segments.loc[
                segments["channel"] == "GE_ART"
            ].sort_values("timestamp")

            if segments.empty:

                print(f"No GE_ART waveform: {log_id}")

                continue

            records = []

            ################################
            # 5. Evaluate every fragment
            ################################

            for row in segments.itertuples(
                index=False
            ):

                fs = float(row.sample_rate_hz)

                raw = np.asarray(
                    row.raw_values,
                    dtype=float
                )

                if (
                    len(raw) == 0
                    or not np.isfinite(fs)
                    or fs <= 0
                ):

                    continue

                start = pd.Timestamp(row.timestamp)

                end = start + pd.Timedelta(
                    seconds=len(raw) / fs
                )

                ################################
                # Exclude outside-surgery waveform
                ################################

                if end <= in_or or start >= out_or:
                    continue

                pressure = (
                    raw * row.gain_corrected
                    + row.offset
                )

                ################################
                # Apply existing GE_ART SQA
                ################################

                if start < in_or or end > out_or:

                    reason = "Boundary_fragment"

                else:

                    quality = (
                        wv.assess_ge_art_fragment(
                            raw=raw,
                            fs=fs,
                            gain=row.gain_corrected,
                            offset=row.offset,
                            use_autocorrelation=False
                        )
                    )

                    if quality["status"] == "Rejected":

                        reason = quality[
                            "rejection_reason"
                        ]

                    else:

                        reason = quality["status"]

                ################################
                # Clip waveform to surgical duration
                ################################

                sample_offsets = (
                    np.arange(len(pressure)) / fs
                )

                sample_times = (
                    start
                    + pd.to_timedelta(
                        sample_offsets,
                        unit="s"
                    )
                )

                inside = (
                    (sample_times >= in_or)
                    & (sample_times < out_or)
                )

                pressure_inside = pressure[inside]

                if len(pressure_inside) == 0:
                    continue

                finite = np.isfinite(
                    pressure_inside
                )

                if not finite.any():
                    continue

                valid = pressure_inside[finite]

                clipped_start = max(start, in_or)

                clipped_end = min(end, out_or)

                midpoint = (
                    clipped_start
                    + (clipped_end - clipped_start) / 2
                )

                records.append({

                    "start": clipped_start,

                    "end": clipped_end,

                    "midpoint": midpoint,

                    "duration_sec": (
                        clipped_end - clipped_start
                    ).total_seconds(),

                    "minimum_pressure": np.min(valid),

                    "maximum_pressure": np.max(valid),

                    "mean_pressure": np.mean(valid),

                    "reason": reason,

                    "original_start": start,

                    "sampling_rate": fs,

                    "pressure": pressure
                })

            df_plot = pd.DataFrame(records)

            if df_plot.empty:

                print(
                    f"No finite intraoperative "
                    f"waveform: {log_id}"
                )

                continue

            ################################
            # 6. Print rejection summary
            ################################

            summary = (
                df_plot.groupby("reason")
                .agg(
                    fragments=("reason", "size"),

                    duration_sec=(
                        "duration_sec", "sum"
                    ),

                    median_mean_pressure=(
                        "mean_pressure", "median"
                    ),

                    median_min_pressure=(
                        "minimum_pressure", "median"
                    ),

                    median_max_pressure=(
                        "maximum_pressure", "median"
                    )
                )
                .sort_values(
                    "fragments",
                    ascending=False
                )
            )

            summary["fragment_pct"] = (
                100
                * summary["fragments"]
                / summary["fragments"].sum()
            )

            print(f"\nLOG_ID: {log_id}")

            print(
                "IN_OR_DTTM: ",
                in_or.tz_convert(LOCAL_TZ)
            )

            print(
                "OUT_OR_DTTM:",
                out_or.tz_convert(LOCAL_TZ)
            )

            print(
                f"Surgical duration: "
                f"{surgery_sec / 60:.2f} min"
            )

            print("\nFragment SQA summary:")

            print(
                summary.round(3).to_string()
            )

            ################################
            # 7. Prepare full-surgery plot
            ################################

            fig, axes = plt.subplots(
                3,
                1,
                figsize=(19, 12),
                gridspec_kw={
                    "height_ratios": [1.4, 1, 1]
                }
            )

            ################################
            # Panel A: Entire waveform envelope
            ################################

            for reason, group in df_plot.groupby(
                "reason"
            ):

                colour = colours.get(
                    reason,
                    "#555555"
                )

                x = mdates.date2num(
                    group["midpoint"]
                    .dt.to_pydatetime()
                )

                axes[0].vlines(
                    x,
                    group["minimum_pressure"],
                    group["maximum_pressure"],
                    color=(
                        "d62728"
                        if channel == "GE_ART"
                        else "#1f77b4"
                    ),
                    linewidth=0.5,
                    alpha=0.65

                )

            axes[0].set_title(
                "A. Entire intraoperative waveform "
                "— fragment pressure envelope"
            )

            axes[0].set_ylabel(
                "Pressure (mmHg)"
            )

            ################################
            # Panel B: Fragment mean pressure
            ################################

            for reason, group in df_plot.groupby(
                "reason"
            ):

                colour = colours.get(
                    reason,
                    "#555555"
                )

                axes[1].scatter(

                    group["midpoint"],

                    group["mean_pressure"],

                    s=2,

                    color=colour,

                    alpha=0.7
                )

            axes[1].set_title(
                "B. Calibrated fragment mean pressure"
            )

            axes[1].set_ylabel(
                "Mean pressure (mmHg)"
            )

            axes[1].axhline(
                30,
                color="orange",
                linestyle="--",
                linewidth=1.2
            )

            axes[1].axhline(
                200,
                color="orange",
                linestyle="--",
                linewidth=1.2
            )

            ################################
            # 8. Select representative rejected window
            ################################

            rejected = df_plot.loc[
                ~df_plot["reason"]
                .str.startswith("Accepted")
                & df_plot["reason"].ne(
                    "Boundary_fragment"
                )
            ]

            if rejected.empty:

                representative = df_plot.iloc[
                    len(df_plot) // 2
                ]

            else:

                dominant_reason = (
                    rejected["reason"]
                    .value_counts()
                    .idxmax()
                )

                dominant = rejected.loc[
                    rejected["reason"] == dominant_reason
                ]

                representative = dominant.iloc[
                    len(dominant) // 2
                ]

            centre = representative["midpoint"]

            window_start = max(
                in_or,
                centre - pd.Timedelta(seconds=5)
            )

            window_end = min(
                out_or,
                window_start + pd.Timedelta(seconds=10)
            )

            ################################
            # Panel C: Original waveform samples
            ################################

            window = df_plot.loc[
                (df_plot["end"] > window_start)
                & (df_plot["start"] < window_end)
            ]

            for fragment in window.itertuples(
                index=False
            ):

                pressure = fragment.pressure

                sample_offsets = (
                    np.arange(len(pressure))
                    / fragment.sampling_rate
                )

                timestamps = (
                    fragment.original_start
                    + pd.to_timedelta(
                        sample_offsets,
                        unit="s"
                    )
                )

                inside = (
                    (timestamps >= window_start)
                    & (timestamps < window_end)
                )

                # Plot fragments separately.
                # Never connect across recording gaps.

                axes[2].plot(

                    timestamps[inside],

                    pressure[inside],

                    color=colours.get(
                        fragment.reason,
                        "#555555"
                    ),

                    linewidth=1
                )

            axes[2].set_title(
                "C. Representative 10-second "
                "original calibrated waveform"
                f" | {representative['reason']}"
            )

            axes[2].set_ylabel(
                "Pressure (mmHg)"
            )

            ################################
            # 9. Format actual surgical timestamps
            ################################

            for ax in axes[:2]:

                ax.set_xlim(
                    in_or,
                    out_or
                )

                ax.xaxis.set_major_locator(
                    mdates.AutoDateLocator(
                        minticks=5,
                        maxticks=12,
                        tz=LOCAL_TZ
                    )
                )

                ax.xaxis.set_major_formatter(
                    mdates.DateFormatter(
                        "%d %b\n%H:%M",
                        tz=LOCAL_TZ
                    )
                )

            axes[2].set_xlim(
                window_start,
                window_end
            )

            axes[2].xaxis.set_major_locator(
                mdates.SecondLocator(
                    interval=2,
                    tz=LOCAL_TZ
                )
            )

            axes[2].xaxis.set_major_formatter(
                mdates.DateFormatter(
                    "%H:%M:%S",
                    tz=LOCAL_TZ
                )
            )

            for ax in axes:

                ax.set_xlabel(
                    "Actual surgical time (MOVER local time)"
                )

                ax.axhline(
                    0,
                    color="black",
                    linestyle=":",
                    linewidth=0.8
                )

                ax.grid(
                    True,
                    alpha=0.2
                )

            axes[0].legend(
                loc="upper right",
                fontsize=9
            )

            ################################
            # 10. Plot title
            ################################

            in_local = in_or.tz_convert(LOCAL_TZ)

            out_local = out_or.tz_convert(LOCAL_TZ)

            fig.suptitle(

                f"GE_ART full surgery inspection | {log_id}\n"
                f"IN_OR: {in_local:%Y-%m-%d %H:%M:%S} | "
                f"OUT_OR: {out_local:%Y-%m-%d %H:%M:%S} | "
                f"Duration: {surgery_sec / 60:.1f} min",

                fontsize=15
            )

            fig.tight_layout(
                rect=[0, 0, 1, 0.94]
            )

            ################################
            # 11. Export PNG
            ################################

            output_file = (
                OUTPUT_DIR
                / f"{log_id}_GE_ART_full_surgery.png"
            )

            fig.savefig(
                output_file,
                dpi=180,
                bbox_inches="tight"
            )

            plt.close(fig)

            print(f"\nExported: {output_file}")

        except Exception as e:

            print(
                f"\nERROR: {log_id}: "
                f"{type(e).__name__}: {e}"
            )

    print(f"\nOutput directory: {OUTPUT_DIR}")


def plot_art_dual_channel_investigation():

    from pathlib import Path
    from zoneinfo import ZoneInfo

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    import mover_waveform_validation as wv

    from waveform_decode import standardise_surgical_timestamps

    ################################
    # 1. Configuration
    ################################

    LOCAL_TZ = ZoneInfo("America/Los_Angeles")

    OUTPUT_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_dual_channel_investigation"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ################################
    # 2. Validation cohort
    ################################

    groups = {

        "A_GE_ART_fail_INVP1_unavailable": [

            "0dd4ef896617aa58",
            "803da2d92f477381",
            "9f175e312933c73f"
        ],

        "B_GE_ART_fail_INVP1_pass": [

            "8d447311e11c053a",
            "2217717bda34ae5b",
            "149cd2e4da33d825"
        ],

        "C_both_channels_fail": [

            "729126afa36eb32e",
            "e4f8752e7e0a481d",
            "f7334e76b472cbea"
        ]
    }

    cohort = [

        (group, log_id)

        for group, log_ids in groups.items()
        for log_id in log_ids
    ]

    ################################
    # Channel and SQA colours
    ################################

    colours = {

        "Near_zero": "#808080",

        "Pressure_plausibility": "#d62728",

        "Suspected_saturation": "#9467bd",

        "Beat_quality_failure": "#ff7f0e",

        "Fragment_quality_failure": "#8c564b",

        "Flatline": "#17becf",

        "Digital_sentinel": "#111111",

        "Nonfinite_pressure": "#e377c2",

        "Accepted_complete": "#2ca02c",

        "Accepted_incomplete": "#66aa55",

        "Accepted_partial": "#bcbd22",

        "Boundary_fragment": "#aaaaaa",

        "Original_INVP1": "#1f77b4"
    }

    ################################
    # 3. Load aligned inventory
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    ################################
    # 4. Load previous ART results
    ################################

    registry_path = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ART_final_v3"
        / "ART_features.csv"
    )

    registry = pd.read_csv(
        registry_path,
        dtype={"LOG_ID": str}
    ).set_index("LOG_ID")

    ################################
    # 5. Prepare waveform fragments
    ################################

    def prepare_channel(
        segments,
        channel,
        in_or,
        out_or
    ):

        records = []

        subset = segments.loc[
            segments["channel"] == channel
        ].sort_values("timestamp")

        for row in subset.itertuples(
            index=False
        ):

            fs = float(row.sample_rate_hz)

            raw = np.asarray(
                row.raw_values,
                dtype=float
            )

            if (
                len(raw) == 0
                or not np.isfinite(fs)
                or fs <= 0
            ):

                continue

            start = pd.Timestamp(row.timestamp)

            end = start + pd.Timedelta(
                seconds=len(raw) / fs
            )

            ################################
            # Exclude outside-surgery fragments
            ################################

            if end <= in_or or start >= out_or:
                continue

            ################################
            # Calibrate original digital values
            ################################

            pressure = (
                raw * row.gain_corrected
                + row.offset
            )

            ################################
            # Treat digital missing-value
            # sentinels as missing
            ################################

            pressure = np.asarray(
                pressure,
                dtype=float
            )

            pressure[
                np.isin(
                    raw,
                    [-32767, -32768]
                )
            ] = np.nan

            ################################
            # Determine GE_ART SQA condition
            ################################

            if channel == "GE_ART":

                if start < in_or or end > out_or:

                    reason = "Boundary_fragment"

                else:

                    quality = (
                        wv.assess_ge_art_fragment(
                            raw=raw,
                            fs=fs,
                            gain=row.gain_corrected,
                            offset=row.offset,
                            use_autocorrelation=False
                        )
                    )

                    if quality["status"] == "Rejected":

                        reason = quality[
                            "rejection_reason"
                        ]

                    else:

                        reason = quality["status"]

            else:

                # INVP1 is shown before beat-level SQA.
                reason = "Original_INVP1"

            ################################
            # Restrict to intraoperative samples
            ################################

            lower = max(

                0,

                int(np.ceil(
                    (in_or - start).total_seconds()
                    * fs
                ))
            )

            upper = min(

                len(pressure),

                int(np.ceil(
                    (out_or - start).total_seconds()
                    * fs
                ))
            )

            if upper <= lower:
                continue

            inside = pressure[lower:upper]

            finite = np.isfinite(inside)

            clipped_start = (
                start + pd.Timedelta(
                    seconds=lower / fs
                )
            )

            clipped_end = min(

                out_or,

                start + pd.Timedelta(
                    seconds=upper / fs
                )
            )

            midpoint = (
                clipped_start
                + (clipped_end - clipped_start) / 2
            )

            if finite.any():

                minimum = np.min(inside[finite])
                maximum = np.max(inside[finite])
                mean = np.mean(inside[finite])

            else:

                minimum = np.nan
                maximum = np.nan
                mean = np.nan

            records.append({

                "start": clipped_start,

                "end": clipped_end,

                "midpoint": midpoint,

                "original_start": start,

                "minimum": minimum,

                "maximum": maximum,

                "mean": mean,

                "sampling_rate": fs,

                "reason": reason,

                "finite_samples": int(finite.sum()),

                "total_samples": len(inside),

                "pressure": pressure
            })

        return pd.DataFrame(records)

    ################################
    # 6. Select simultaneous zoom window
    ################################

    def select_zoom_window(
        ge_art,
        invp1,
        in_or,
        out_or
    ):

        if ge_art.empty:

            centre = (
                in_or + (out_or - in_or) / 2
            )

            return (

                max(
                    in_or,
                    centre - pd.Timedelta(seconds=5)
                ),

                min(
                    out_or,
                    centre + pd.Timedelta(seconds=5)
                ),

                False
            )

        ge_valid = ge_art.loc[
            ge_art["finite_samples"] > 0
        ].copy()

        if ge_valid.empty:
            ge_valid = ge_art.copy()

        ################################
        # Prefer rejected GE_ART fragments
        ################################

        rejected = ge_valid.loc[
            ~ge_valid["reason"]
            .str.startswith("Accepted")
        ]

        if not rejected.empty:
            ge_valid = rejected.copy()

        centre = ge_valid.iloc[
            len(ge_valid) // 2
        ]["midpoint"]

        overlap_found = False

        ################################
        # Find overlapping fragments
        ################################

        if not invp1.empty:

            inv_valid = invp1.loc[
                invp1["finite_samples"] > 0
            ].copy()

            plausible = inv_valid.loc[

                inv_valid["mean"].between(30, 200)

                & (inv_valid["minimum"] >= 0)

                & (inv_valid["maximum"] <= 300)
            ]

            if not plausible.empty:
                inv_valid = plausible.copy()

            if not inv_valid.empty:

                left = ge_valid[

                    [
                        "midpoint",
                        "start",
                        "end"
                    ]

                ].copy()

                right = inv_valid[

                    [
                        "midpoint",
                        "start",
                        "end"
                    ]

                ].copy()

                ################################
                # Standardise timestamp precision
                ################################

                for column in [
                    "midpoint",
                    "start",
                    "end"
                ]:

                    left[column] = pd.to_datetime(
                        left[column],
                        utc=True
                    ).astype("datetime64[ns, UTC]")

                    right[column] = pd.to_datetime(
                        right[column],
                        utc=True
                    ).astype("datetime64[ns, UTC]")

                left = left.sort_values(
                    "midpoint"
                )

                right = right.sort_values(
                    "midpoint"
                )

                ################################
                # Match timestamps
                ################################

                matched = pd.merge_asof(

                    left,

                    right,

                    on="midpoint",

                    direction="nearest",

                    tolerance=pd.Timedelta(
                        seconds=2
                    ),

                    suffixes=(
                        "_GE_ART",
                        "_INVP1"
                    )
                )

                matched = matched.dropna(
                    subset=[
                        "start_INVP1",
                        "end_INVP1"
                    ]
                )

                ################################
                # Confirm actual temporal overlap
                ################################

                overlap = matched.loc[

                    (
                        matched["start_GE_ART"]
                        < matched["end_INVP1"]
                    )

                    & (

                        matched["start_INVP1"]
                        < matched["end_GE_ART"]
                    )
                ]

                if not overlap.empty:

                    selected = overlap.iloc[
                        len(overlap) // 2
                    ]

                    overlap_start = max(

                        selected["start_GE_ART"],

                        selected["start_INVP1"]
                    )

                    overlap_end = min(

                        selected["end_GE_ART"],

                        selected["end_INVP1"]
                    )

                    centre = (

                        overlap_start

                        + (
                            overlap_end
                            - overlap_start
                        ) / 2
                    )

                    overlap_found = True

        ################################
        # Define common 10-second window
        ################################

        window_start = max(

            in_or,

            centre - pd.Timedelta(seconds=5)
        )

        window_end = min(

            out_or,

            window_start
            + pd.Timedelta(seconds=10)
        )

        return (

            window_start,

            window_end,

            overlap_found
        )

        ################################
        # Prefer rejected GE_ART fragments
        ################################

        rejected = ge_valid.loc[
            ~ge_valid["reason"]
            .str.startswith("Accepted")
        ]

        if not rejected.empty:
            ge_valid = rejected.copy()

        centre = ge_valid.iloc[
            len(ge_valid) // 2
        ]["midpoint"]

        overlap_found = False

        ################################
        # Find temporally overlapping fragments
        ################################

        if not invp1.empty:

            inv_valid = invp1.loc[
                invp1["finite_samples"] > 0
            ].copy()

            # Prefer a physiologically plausible
            # pressure range for visual comparison.
            # This is not a substitute for jSQI.
            plausible = inv_valid.loc[

                inv_valid["mean"].between(30, 200)

                & (inv_valid["minimum"] >= 0)

                & (inv_valid["maximum"] <= 300)
            ]

            if not plausible.empty:
                inv_valid = plausible.copy()

            if not inv_valid.empty:

                left = ge_valid[

                    [
                        "midpoint",
                        "start",
                        "end"
                    ]

                ].sort_values("midpoint")

                right = inv_valid[

                    [
                        "midpoint",
                        "start",
                        "end"
                    ]

                ].sort_values("midpoint")

                matched = pd.merge_asof(

                    left,

                    right,

                    on="midpoint",

                    direction="nearest",

                    tolerance=pd.Timedelta(
                        seconds=2
                    ),

                    suffixes=("_GE_ART", "_INVP1")
                )

                matched = matched.dropna(
                    subset=[
                        "start_INVP1",
                        "end_INVP1"
                    ]
                )

                overlap = matched.loc[

                    (
                        matched["start_GE_ART"]
                        < matched["end_INVP1"]
                    )

                    & (

                        matched["start_INVP1"]
                        < matched["end_GE_ART"]
                    )
                ]

                if not overlap.empty:

                    selected = overlap.iloc[
                        len(overlap) // 2
                    ]

                    overlap_start = max(

                        selected["start_GE_ART"],

                        selected["start_INVP1"]
                    )

                    overlap_end = min(

                        selected["end_GE_ART"],

                        selected["end_INVP1"]
                    )

                    centre = (

                        overlap_start

                        + (
                            overlap_end
                            - overlap_start
                        ) / 2
                    )

                    overlap_found = True

        window_start = max(

            in_or,

            centre - pd.Timedelta(seconds=5)
        )

        window_end = min(

            out_or,

            window_start + pd.Timedelta(seconds=10)
        )

        return (
            window_start,
            window_end,
            overlap_found
        )

    ################################
    # 7. Plot a single channel
    ################################
    def plot_channel(
        axes,
        data,
        channel,
        in_or,
        out_or,
        window_start,
        window_end
    ):

        ################################
        # 1. Channel colour
        ################################

        CHANNEL_COLOUR = (
            "#d62728"
            if channel == "GE_ART"
            else "#1f77b4"
        )

        pressure_min = np.nan
        pressure_max = np.nan

        ################################
        # 2. Handle unavailable channels
        ################################

        if data.empty:

            for ax in axes:

                ax.text(
                    0.5,
                    0.5,
                    f"{channel} not available",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=13
                )

        else:

            finite_data = data.loc[
                data["finite_samples"] > 0
            ]

            if finite_data.empty:

                for ax in axes:

                    ax.text(
                        0.5,
                        0.5,
                        "Recorded samples contain "
                        "no finite pressure",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=12
                    )

            else:

                ################################
                # 3. Entire surgery pressure range
                ################################

                pressure_min = float(
                    finite_data["minimum"].min()
                )

                pressure_max = float(
                    finite_data["maximum"].max()
                )

                print(
                    f"{channel} full-surgery pressure "
                    f"range: {pressure_min:.3f} "
                    f"to {pressure_max:.3f} mmHg"
                )

                ################################
                # 4. Entire surgery waveform envelope
                ################################

                x = mdates.date2num(
                    finite_data["midpoint"]
                    .dt.to_pydatetime()
                )

                axes[0].vlines(

                    x,

                    finite_data["minimum"],

                    finite_data["maximum"],

                    color=CHANNEL_COLOUR,

                    linewidth=0.5,

                    alpha=1.0
                )

                ################################
                # 5. Fragment mean pressure
                ################################

                axes[1].scatter(

                    finite_data["midpoint"],

                    finite_data["mean"],

                    color=CHANNEL_COLOUR,

                    s=2,

                    alpha=1.0
                )

                ################################
                # 6. Original waveform zoom
                ################################

                window = data.loc[

                    (data["end"] > window_start)

                    & (data["start"] < window_end)
                ]

                finite_window = False

                for fragment in window.itertuples(
                    index=False
                ):

                    pressure = fragment.pressure

                    offsets = (

                        np.arange(len(pressure))

                        / fragment.sampling_rate
                    )

                    timestamps = (

                        fragment.original_start

                        + pd.to_timedelta(
                            offsets,
                            unit="s"
                        )
                    )

                    inside = (

                        (timestamps >= window_start)

                        & (timestamps < window_end)
                    )

                    if not inside.any():
                        continue

                    if np.isfinite(
                        pressure[inside]
                    ).any():

                        finite_window = True

                    axes[2].plot(

                        timestamps[inside],

                        pressure[inside],

                        color=CHANNEL_COLOUR,

                        linewidth=1,

                        alpha=1.0
                    )

                if not finite_window:

                    axes[2].text(

                        0.5,
                        0.5,

                        "No finite waveform "
                        "in this time window",

                        ha="center",

                        va="center",

                        transform=axes[2].transAxes
                    )

        ################################
        # 7. Titles
        ################################

        if (
            np.isfinite(pressure_min)
            and np.isfinite(pressure_max)
        ):

            axes[0].set_title(

                f"{channel} | Entire surgery waveform envelope\n"

                f"Range: {pressure_min:.1f} "
                f"to {pressure_max:.1f} mmHg"
            )

        else:

            axes[0].set_title(
                f"{channel} | Entire surgery waveform envelope"
            )

        axes[1].set_title(
            f"{channel} | Fragment mean pressure"
        )

        axes[2].set_title(
            f"{channel} | Original digital samples "
            "converted to mmHg"
        )

        ################################
        # 8. Axis labels
        ################################

        axes[0].set_ylabel(
            "Pressure (mmHg)"
        )

        axes[1].set_ylabel(
            "Mean pressure (mmHg)"
        )

        axes[2].set_ylabel(
            "Pressure (mmHg)"
        )

        ################################
        # 9. Pressure reference thresholds
        ################################

        if np.isfinite(pressure_min):

            axes[1].axhline(
                30,
                color="orange",
                linestyle="--",
                linewidth=1
            )

            axes[1].axhline(
                200,
                color="orange",
                linestyle="--",
                linewidth=1
            )

        ################################
        # 10. Actual surgical timestamps
        ################################

        for ax in axes[:2]:

            ax.set_xlim(
                in_or,
                out_or
            )

            ax.xaxis.set_major_locator(

                mdates.AutoDateLocator(

                    minticks=5,

                    maxticks=10,

                    tz=LOCAL_TZ
                )
            )

            ax.xaxis.set_major_formatter(

                mdates.DateFormatter(

                    "%d %b\n%H:%M",

                    tz=LOCAL_TZ
                )
            )

        axes[2].set_xlim(
            window_start,
            window_end
        )

        axes[2].xaxis.set_major_locator(

            mdates.SecondLocator(

                interval=2,

                tz=LOCAL_TZ
            )
        )

        axes[2].xaxis.set_major_formatter(

            mdates.DateFormatter(

                "%H:%M:%S",

                tz=LOCAL_TZ
            )
        )

        for ax in axes:

            ax.set_xlabel(
                "Actual surgical time"
            )

            if np.isfinite(pressure_min):

                ax.axhline(

                    0,

                    color="black",

                    linestyle=":",

                    linewidth=0.8
                )

            ax.grid(
                True,
                alpha=0.2
            )

        ################################
        # 11. Explicit y-axis limits
        ################################

        if (
            np.isfinite(pressure_min)
            and np.isfinite(pressure_max)
        ):

            lower = min(
                pressure_min,
                0.0
            )

            upper = max(
                pressure_max,
                0.0
            )

            margin = max(
                1.0,
                0.05 * (upper - lower)
            )

            axes[0].set_ylim(

                lower - margin,

                upper + margin
            )

        else:

            axes[0].set_ylim(-1, 1)

    ################################
    # 8. Process all nine procedures
    ################################

    completed = 0

    errors = []

    for group, log_id in tqdm(

        cohort,

        desc="ART dual-channel investigation",

        unit="procedure"
    ):

        try:

            files = df_aligned.loc[
                df_aligned["LOG_ID"] == log_id
            ]

            if files.empty:

                raise ValueError(
                    "No associated waveform archives"
                )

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

            boundaries = (
                standardise_surgical_timestamps(

                    in_values[0],

                    out_values[0]
                )
            )

            in_or = boundaries["IN_OR_UTC"]

            out_or = boundaries["OUT_OR_UTC"]

            surgery_sec = boundaries["surgery_sec"]

            ################################
            # Decode both channels only once
            ################################

            segments = (
                wv.load_art_segments_for_screening(
                    files
                )
            )

            ge_art = prepare_channel(

                segments,

                "GE_ART",

                in_or,

                out_or
            )

            invp1 = prepare_channel(

                segments,

                "INVP1",

                in_or,

                out_or
            )

            ################################
            # Select identical zoom period
            ################################

            (
                window_start,

                window_end,

                overlap_found

            ) = select_zoom_window(

                ge_art,

                invp1,

                in_or,

                out_or
            )

            ################################
            # Previous observed MAP coverage
            ################################

            previous = registry.loc[log_id]

            ge_coverage = float(
                previous["GE_ART_coverage_pct"]
            )

            invp1_coverage = float(
                previous["INVP1_coverage_pct"]
            )

            ################################
            # 9. Print individual summary
            ################################

            print(f"\nLOG_ID: {log_id}")

            print(f"Group: {group}")

            print(
                f"GE_ART fragments: {len(ge_art):,}"
            )

            print(
                f"INVP1 fragments: {len(invp1):,}"
            )

            print(
                f"GE_ART previous MAP coverage: "
                f"{ge_coverage:.3f}%"
            )

            print(
                f"INVP1 previous MAP coverage: "
                f"{invp1_coverage:.3f}%"
            )

            print(
                f"Overlapping finite-fragment "
                f"zoom found: {overlap_found}"
            )

            if not ge_art.empty:

                print("\nGE_ART SQA conditions:")

                print(
                    ge_art["reason"]
                    .value_counts()
                    .to_string()
                )

            if not invp1.empty:

                total = (
                    invp1["total_samples"].sum()
                )

                finite = (
                    invp1["finite_samples"].sum()
                )

                print(
                    f"\nINVP1 finite samples: "
                    f"{100 * finite / total:.3f}%"
                )

            ################################
            # 10. Plot both channels
            ################################

            fig, axes = plt.subplots(

                3,

                2,

                figsize=(22, 13),

                sharex="row",

                gridspec_kw={

                    "height_ratios": [
                        1.3,
                        1,
                        1
                    ]
                }
            )

            plot_channel(

                axes[:, 0],

                ge_art,

                "GE_ART",

                in_or,

                out_or,

                window_start,

                window_end
            )

            plot_channel(

                axes[:, 1],

                invp1,

                "INVP1",

                in_or,

                out_or,

                window_start,

                window_end
            )

            in_local = in_or.tz_convert(
                LOCAL_TZ
            )

            out_local = out_or.tz_convert(
                LOCAL_TZ
            )

            fig.suptitle(

                f"ART waveform comparison | {log_id}\n"

                f"{group}\n"

                f"IN_OR: {in_local:%Y-%m-%d %H:%M:%S} | "

                f"OUT_OR: {out_local:%Y-%m-%d %H:%M:%S} | "

                f"Duration: {surgery_sec / 60:.1f} min\n"

                f"Previous MAP coverage — "

                f"GE_ART: {ge_coverage:.2f}% | "

                f"INVP1: {invp1_coverage:.2f}%",

                fontsize=14
            )

            fig.tight_layout(

                rect=[
                    0,
                    0,
                    1,
                    0.89
                ]
            )

            ################################
            # 11. Export PNG only
            ################################

            output_file = (

                OUTPUT_DIR

                / f"{group}_{log_id}.png"
            )

            fig.savefig(

                output_file,

                dpi=180,

                bbox_inches="tight"
            )

            plt.close(fig)

            completed += 1

            print(f"Exported: {output_file}")

        except Exception as e:

            errors.append({

                "LOG_ID": log_id,

                "error": str(e)
            })

            plt.close("all")

            print(f"ERROR: {log_id}: {e}")

    ################################
    # 12. Final summary
    ################################

    print(f"\nCompleted: {completed}/{len(cohort)}")

    print(f"Errors: {len(errors)}")

    if errors:

        print(
            pd.DataFrame(errors)
            .to_string(index=False)
        )

    print(f"\nOutput: {OUTPUT_DIR}")



def investigate_invp1_reconstruction_loss():

    import contextlib
    import io

    from unittest.mock import patch

    import numpy as np
    import pandas as pd

    import mover_waveform_validation as wv

    from waveform_decode import standardise_surgical_timestamps

    ################################
    # 1. Validation cohort
    ################################

    log_ids = [

        "23cb3cfb8e200e1e",

        "907cf38260bf93d1",

        "e60aa5a5e7a0d6b1",

        "a2022b239bc2831e",

        "9880c6e0e8dfc011",

        "2ab8ecd48591140b"
    ]

    ################################
    # 2. Load aligned inventory
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    grouped = df_aligned.groupby("LOG_ID")

    stage_records = []
    gap_records = []
    gap_distribution = []
    errors = []

    ################################
    # 3. Investigate timestamp gaps
    ################################

    def inspect_fragment_gaps(
        segments,
        log_id,
        in_or,
        out_or
    ):

        df = segments.copy()

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            utc=True
        ).astype("datetime64[ns, UTC]")

        df["sample_count"] = (
            df["raw_values"].apply(len)
        )

        df["duration_sec"] = (
            df["sample_count"]
            / df["sample_rate_hz"]
        )

        df["end_timestamp"] = (

            df["timestamp"]

            + pd.to_timedelta(
                df["duration_sec"],
                unit="s"
            )
        )

        ################################
        # Restrict to intraoperative recordings
        ################################

        df = df.loc[

            (df["end_timestamp"] > in_or)

            & (df["timestamp"] < out_or)

            & (df["sample_rate_hz"] > 0)

            & (df["sample_count"] > 0)
        ].copy()

        df = df.sort_values(

            [
                "filename",
                "sample_rate_hz",
                "timestamp"
            ]
        )

        ################################
        # Compare consecutive fragments
        # within the same recording archive
        ################################

        previous_end = df.groupby(

            [
                "filename",
                "sample_rate_hz"
            ]

        )["end_timestamp"].shift(1)

        df["gap_ms"] = (

            df["timestamp"] - previous_end

        ).dt.total_seconds() * 1000

        df = df.loc[
            df["gap_ms"].notna()
        ].copy()

        if df.empty:
            return

        gaps = df["gap_ms"].to_numpy()

        nominal_sample_ms = (

            1000 / df["sample_rate_hz"].to_numpy()
        )

        ################################
        # Estimate gap in native sample units
        ################################

        df["gap_samples"] = np.rint(

            gaps / nominal_sample_ms

        ).astype(int)

        ################################
        # Individual procedure summary
        ################################

        gap_records.append({

            "LOG_ID": log_id,

            "fragment_pairs": len(df),

            "median_gap_ms": np.median(gaps),

            "p5_gap_ms": np.percentile(
                gaps, 5
            ),

            "p95_gap_ms": np.percentile(
                gaps, 95
            ),

            "min_gap_ms": gaps.min(),

            "max_gap_ms": gaps.max(),

            "negative_gap_pct": (
                100 * np.mean(gaps < 0)
            ),

            "exact_zero_gap_pct": (
                100 * np.mean(gaps == 0)
            ),

            "positive_gap_pct": (
                100 * np.mean(gaps > 0)
            ),

            "within_5ms_pct": (
                100 * np.mean(
                    np.abs(gaps) <= 5
                )
            ),

            "within_10ms_pct": (
                100 * np.mean(
                    np.abs(gaps) <= 10
                )
            ),

            "rounded_overlap_pairs": (
                df["gap_samples"] < 0
            ).sum(),

            "rounded_contiguous_pairs": (
                df["gap_samples"] == 0
            ).sum(),

            "rounded_gap_pairs": (
                df["gap_samples"] > 0
            ).sum()
        })

        ################################
        # Distribution of timing discrepancies
        ################################

        bins = [

            -np.inf,

            -100,

            -50,

            -20,

            -10,

            -5,

            5,

            10,

            20,

            50,

            100,

            np.inf
        ]

        labels = [

            "< -100 ms",

            "-100 to -50 ms",

            "-50 to -20 ms",

            "-20 to -10 ms",

            "-10 to -5 ms",

            "-5 to +5 ms",

            "+5 to +10 ms",

            "+10 to +20 ms",

            "+20 to +50 ms",

            "+50 to +100 ms",

            "> +100 ms"
        ]

        categories = pd.cut(

            df["gap_ms"],

            bins=bins,

            labels=labels,

            include_lowest=True
        )

        counts = categories.value_counts(
            sort=False
        )

        for category, count in counts.items():

            gap_distribution.append({

                "LOG_ID": log_id,

                "gap_group": str(category),

                "fragment_pairs": int(count),

                "percentage": (
                    100 * count / len(df)
                )
            })

    ################################
    # 4. Summarise reconstructed blocks
    ################################

    def summarise_blocks(blocks):

        block_durations = []

        finite_runs = []

        total_finite_sec = 0.0

        total_signal_sec = 0.0

        for block in blocks:

            signal = np.asarray(
                block["signal"],
                dtype=float
            )

            fs = float(
                block["fs"]
            )

            if len(signal) == 0 or fs <= 0:
                continue

            block_duration = (
                len(signal) / fs
            )

            block_durations.append(
                block_duration
            )

            total_signal_sec += block_duration

            finite = np.isfinite(signal)

            total_finite_sec += (
                finite.sum() / fs
            )

            ################################
            # Identify uninterrupted finite runs
            ################################

            transitions = np.diff(

                np.r_[
                    False,
                    finite,
                    False
                ].astype(np.int8)
            )

            starts = np.flatnonzero(
                transitions == 1
            )

            ends = np.flatnonzero(
                transitions == -1
            )

            durations = (
                ends - starts
            ) / fs

            finite_runs.extend(
                durations.tolist()
            )

        block_durations = np.asarray(
            block_durations
        )

        finite_runs = np.asarray(
            finite_runs
        )

        short_runs = (
            finite_runs < 8
        )

        eligible_runs = (
            finite_runs >= 8
        )

        return {

            "blocks": len(block_durations),

            "signal_duration_sec": (
                total_signal_sec
            ),

            "finite_signal_sec": (
                total_finite_sec
            ),

            "median_block_sec": (
                np.median(block_durations)
                if len(block_durations)
                else 0
            ),

            "longest_block_sec": (
                block_durations.max()
                if len(block_durations)
                else 0
            ),

            "finite_runs": len(finite_runs),

            "median_finite_run_sec": (
                np.median(finite_runs)
                if len(finite_runs)
                else 0
            ),

            "longest_finite_run_sec": (
                finite_runs.max()
                if len(finite_runs)
                else 0
            ),

            "runs_lt_8sec": (
                short_runs.sum()
            ),

            "runs_ge_8sec": (
                eligible_runs.sum()
            ),

            "short_run_duration_sec": (
                finite_runs[short_runs].sum()
            ),

            "eligible_run_duration_sec": (
                finite_runs[eligible_runs].sum()
            )
        }

    ################################
    # 5. Capture existing pipeline stages
    ################################

    original_restrict = (
        wv.restrict_waveform_to_surgery
    )

    original_extract = (
        wv.extract_abp_beat_features
    )

    original_quality = (
        wv.assess_abp_jsqi
    )

    def evaluate_method(
        segments,
        log_id,
        in_or,
        out_or,
        surgery_sec,
        timestamp_aligned
    ):

        method = (

            "V4_timestamp_aligned"

            if timestamp_aligned

            else "V3_sequential"
        )

        metrics = {

            "LOG_ID": log_id,

            "method": method,

            "surgery_minutes": (
                surgery_sec / 60
            ),

            **summarise_blocks([]),

            "candidate_beats": 0,

            "accepted_beats": 0,

            "rejected_beats": 0,

            "observed_MAP_sec": 0.0,

            "MAP_coverage_pct": 0.0
        }

        ################################
        # Capture intraoperative blocks
        ################################

        def capture_restrict(
            *args,
            **kwargs
        ):

            blocks, surgery_minutes = (
                original_restrict(
                    *args,
                    **kwargs
                )
            )

            metrics.update(
                summarise_blocks(blocks)
            )

            return blocks, surgery_minutes

        ################################
        # Capture candidate beats
        ################################

        def capture_extract(
            *args,
            **kwargs
        ):

            beats = original_extract(
                *args,
                **kwargs
            )

            metrics["candidate_beats"] += len(
                beats
            )

            return beats

        ################################
        # Capture final jSQI outcome
        ################################

        def capture_quality(
            *args,
            **kwargs
        ):

            quality = original_quality(
                *args,
                **kwargs
            )

            if not quality.empty:

                metrics["accepted_beats"] += int(

                    (~quality["Final_bad"]).sum()
                )

                metrics["rejected_beats"] += int(

                    quality["Final_bad"].sum()
                )

            return quality

        ################################
        # Execute unchanged production pipeline
        ################################

        with (

            patch.object(
                wv,
                "restrict_waveform_to_surgery",
                capture_restrict
            ),

            patch.object(
                wv,
                "extract_abp_beat_features",
                capture_extract
            ),

            patch.object(
                wv,
                "assess_abp_jsqi",
                capture_quality
            ),

            contextlib.redirect_stdout(
                io.StringIO()
            ),

            contextlib.redirect_stderr(
                io.StringIO()
            )
        ):

            intervals = (
                wv.screen_invp1_coverage(

                    segments,

                    in_or,

                    out_or,

                    return_intervals=True,

                    timestamp_aligned=timestamp_aligned
                )
            )

        if not intervals.empty:

            metrics["observed_MAP_sec"] = float(

                intervals["duration_sec"].sum()
            )

        metrics["MAP_coverage_pct"] = (

            100

            * metrics["observed_MAP_sec"]

            / surgery_sec
        )

        return metrics

    ################################
    # 6. Process validation procedures
    ################################

    for log_id in tqdm(

        log_ids,

        desc="INVP1 reconstruction investigation",

        unit="procedure"
    ):

        try:

            files = grouped.get_group(
                log_id
            )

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

            boundaries = (
                standardise_surgical_timestamps(

                    in_values[0],

                    out_values[0]
                )
            )

            in_or = boundaries["IN_OR_UTC"]

            out_or = boundaries["OUT_OR_UTC"]

            surgery_sec = boundaries["surgery_sec"]

            ################################
            # Decode waveform only once
            ################################

            segments = (
                wv.load_art_segments_for_screening(
                    files
                )
            )

            segments = segments.loc[

                segments["channel"] == "INVP1"

            ].copy()

            if segments.empty:

                raise ValueError(
                    "No INVP1 recordings"
                )

            ################################
            # Inspect original timestamps
            ################################

            inspect_fragment_gaps(

                segments,

                log_id,

                in_or,

                out_or
            )

            ################################
            # Compare reconstruction methods
            ################################

            for timestamp_aligned in [
                False,
                True
            ]:

                metrics = evaluate_method(

                    segments,

                    log_id,

                    in_or,

                    out_or,

                    surgery_sec,

                    timestamp_aligned
                )

                stage_records.append(
                    metrics
                )

        except Exception as e:

            errors.append({

                "LOG_ID": log_id,

                "error": str(e)
            })

    ################################
    # 7. Timestamp gap summary
    ################################

    df_gaps = pd.DataFrame(
        gap_records
    )

    print("\nINVP1 original fragment timing:")

    print(
        df_gaps.round(3)
        .to_string(index=False)
    )

    ################################
    # 8. Gap distribution
    ################################

    df_distribution = pd.DataFrame(
        gap_distribution
    )

    if not df_distribution.empty:

        print("\nTimestamp gap distribution (%):")

        print(

            df_distribution.pivot(

                index="gap_group",

                columns="LOG_ID",

                values="percentage"

            ).round(3).to_string()
        )

    ################################
    # 9. Individual stage comparison
    ################################

    result = pd.DataFrame(
        stage_records
    )

    if not result.empty:

        print("\nINVP1 individual stage comparison:")

        print(

            result.round(3)
            .to_string(index=False)
        )

        ################################
        # 10. Aggregate stage comparison
        ################################

        summary_columns = [

            "blocks",

            "signal_duration_sec",

            "finite_signal_sec",

            "finite_runs",

            "runs_lt_8sec",

            "runs_ge_8sec",

            "short_run_duration_sec",

            "eligible_run_duration_sec",

            "candidate_beats",

            "accepted_beats",

            "rejected_beats",

            "observed_MAP_sec"
        ]

        print("\nINVP1 aggregate reconstruction comparison:")

        print(

            result.groupby("method")[

                summary_columns

            ].sum().T.round(3).to_string()
        )

        ################################
        # 11. MAP coverage comparison
        ################################

        coverage = result.pivot(

            index="LOG_ID",

            columns="method",

            values="MAP_coverage_pct"
        )

        expected_methods = [

            "V3_sequential",

            "V4_timestamp_aligned"
        ]

        coverage = coverage.reindex(columns=expected_methods)
        coverage["coverage_change_pp"] = (coverage["V4_timestamp_aligned"] - coverage["V3_sequential"])

        print("\nINVP1 MAP coverage comparison:")
        print(coverage.round(3).to_string())

    ################################
    # 12. Processing summary
    ################################
    print(f"\nCompleted method evaluations: {len(result)}/12")
    print(f"Errors: {len(errors)}")

    if errors:
        print(pd.DataFrame(errors).to_string(index=False))

    return result, df_gaps, df_distribution



def investigate_invp1_fragment_continuity():

    from pathlib import Path
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import mover_waveform_validation as wv
    from waveform_decode import standardise_surgical_timestamps

    LOG_IDS = [
        "23cb3cfb8e200e1e",
        "a2022b239bc2831e",
        "2ab8ecd48591140b"
    ]

    LOCAL_TZ = ZoneInfo("America/Los_Angeles")
    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "INVP1_fragment_continuity"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df_aligned["LOG_ID"] = df_aligned["LOG_ID"].astype(str)

    pair_records = []
    archive_records = []
    errors = []

    def calibrate(row):
        raw = np.asarray(row.raw_values, dtype=float)
        pressure = raw * row.gain_corrected + row.offset
        pressure[np.isin(raw, [-32767, -32768])] = np.nan
        return pressure

    ################################
    # Inspect original fragment order
    ################################

    for log_id in tqdm(LOG_IDS, desc="INVP1 fragment continuity"):

        try:
            files = df_aligned.loc[df_aligned["LOG_ID"] == log_id]

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()

            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]

            segments = wv.load_art_segments_for_screening(files)
            segments = segments.loc[segments["channel"] == "INVP1"].copy()

            if segments.empty:
                raise ValueError("No INVP1 recordings")

            # Preserve the decoder-returned fragment order.
            # Do not sort fragments by timestamp.
            segments = segments.reset_index(drop=True)
            segments["source_order"] = np.arange(len(segments))
            segments["timestamp"] = pd.to_datetime(
                segments["timestamp"], utc=True
            ).astype("datetime64[ns, UTC]")

            best_example = None

            ################################
            # Analyse each archive separately
            ################################

            for filename, group in segments.groupby("filename", sort=False):

                rows = list(group.itertuples(index=False))

                if len(rows) < 2:
                    continue

                durations = np.array([
                    len(row.raw_values) / row.sample_rate_hz
                    for row in rows
                ])

                starts = [row.timestamp for row in rows]

                ends = [
                    start + pd.Timedelta(seconds=duration)
                    for start, duration in zip(starts, durations)
                ]

                sample_duration = durations.sum()
                timestamp_span = (max(ends) - min(starts)).total_seconds()

                archive_records.append({
                    "LOG_ID": log_id,
                    "filename": filename,
                    "fragments": len(rows),
                    "sample_duration_sec": sample_duration,
                    "timestamp_span_sec": timestamp_span,
                    "duration_difference_sec": sample_duration - timestamp_span,
                    "integer_second_timestamp_pct": 100 * np.mean([
                        t.microsecond == 0 and t.nanosecond == 0
                        for t in starts
                    ])
                })

                ################################
                # Consecutive fragment timing
                ################################

                gaps = np.array([
                    (starts[i] - ends[i - 1]).total_seconds()
                    for i in range(1, len(rows))
                ])

                for i in range(1, len(rows)):

                    previous = rows[i - 1]
                    current = rows[i]

                    # Only inspect pairs fully within surgery.
                    if starts[i - 1] < in_or or ends[i] > out_or:
                        continue

                    if previous.sample_rate_hz != current.sample_rate_hz:
                        continue

                    gap_sec = gaps[i - 1]

                    raw_previous = np.asarray(previous.raw_values)
                    raw_current = np.asarray(current.raw_values)

                    if len(raw_previous) == 0 or len(raw_current) == 0:
                        continue

                    pressure_previous = calibrate(previous)
                    pressure_current = calibrate(current)

                    duplicate_timestamp = starts[i] == starts[i - 1]
                    duplicate_payload = np.array_equal(raw_previous, raw_current)

                    ################################
                    # Distinguish invalid and informative data
                    ################################

                    finite_pair = (
                        np.isfinite(pressure_previous).all()
                        and np.isfinite(pressure_current).all()
                    )

                    informative_pair = (
                        finite_pair
                        and np.ptp(pressure_previous) > 0
                        and np.ptp(pressure_current) > 0
                    )

                    ################################
                    # Waveform boundary continuity
                    ################################

                    if (
                        np.isfinite(pressure_previous[-1])
                        and np.isfinite(pressure_current[0])
                    ):
                        seam_jump = abs(
                            pressure_current[0] - pressure_previous[-1]
                        )
                    else:
                        seam_jump = np.nan

                    ################################
                    # Compare seam with native sample changes
                    ################################

                    nearby_differences = np.r_[
                        np.abs(np.diff(pressure_previous[-20:])),
                        np.abs(np.diff(pressure_current[:20]))
                    ]

                    nearby_differences = nearby_differences[
                        np.isfinite(nearby_differences)
                    ]

                    native_change = (
                        np.median(nearby_differences)
                        if len(nearby_differences)
                        else np.nan
                    )

                    ################################
                    # Identify compensating timing discrepancies
                    ################################

                    next_gap = gaps[i] if i < len(gaps) else np.nan

                    compensated = (
                        np.isfinite(next_gap)
                        and abs(gap_sec) >= 0.1
                        and gap_sec * next_gap < 0
                        and abs(gap_sec + next_gap) <= 0.01
                    )

                    if duplicate_timestamp:
                        timing_group = "Duplicate_timestamp"
                    elif gap_sec < -0.005:
                        timing_group = "Overlap"
                    elif gap_sec > 0.005:
                        timing_group = "Positive_gap"
                    else:
                        timing_group = "Contiguous"

                    pair_records.append({
                        "LOG_ID": log_id,
                        "filename": filename,
                        "source_order": current.source_order,
                        "timing_group": timing_group,
                        "gap_ms": gap_sec * 1000,
                        "next_gap_ms": next_gap * 1000,
                        "duplicate_timestamp": duplicate_timestamp,
                        "duplicate_payload": duplicate_payload,
                        "informative_pair": informative_pair,
                        "informative_duplicate_payload": (
                            informative_pair and duplicate_payload
                        ),
                        "compensated_gap": compensated,
                        "seam_jump_mmhg": seam_jump,
                        "native_change_mmhg": native_change
                    })

                    ################################
                    # Select representative example
                    ################################

                    if (
                        best_example is None
                        and duplicate_timestamp
                        and not duplicate_payload
                        and compensated
                        and informative_pair
                    ):
                        lower = max(0, i - 3)
                        upper = min(len(rows), i + 4)

                        best_example = {
                            "rows": rows[lower:upper],
                            "filename": filename
                        }

            ################################
            # Plot timestamp vs sequential samples
            ################################

            if best_example is not None:

                example_rows = best_example["rows"]

                fig, axes = plt.subplots(2, 1, figsize=(18, 8))
                palette = plt.get_cmap("tab10")

                sequential_start = example_rows[0].timestamp
                example_table = []

                for fragment_index, row in enumerate(example_rows):

                    pressure = calibrate(row)
                    fs = float(row.sample_rate_hz)
                    duration = len(pressure) / fs

                    offsets = np.arange(len(pressure)) / fs

                    actual_times = (
                        row.timestamp
                        + pd.to_timedelta(offsets, unit="s")
                    )

                    sequential_times = (
                        sequential_start
                        + pd.to_timedelta(offsets, unit="s")
                    )

                    colour = palette(fragment_index % 10)

                    axes[0].plot(
                        actual_times,
                        pressure,
                        color=colour,
                        linewidth=1.2,
                        label=f"Fragment {fragment_index + 1}"
                    )

                    axes[1].plot(
                        sequential_times,
                        pressure,
                        color=colour,
                        linewidth=1.2
                    )

                    axes[0].axvline(
                        row.timestamp,
                        color=colour,
                        linestyle=":",
                        alpha=0.6
                    )

                    axes[1].axvline(
                        sequential_start,
                        color=colour,
                        linestyle=":",
                        alpha=0.6
                    )

                    example_table.append({
                        "fragment": fragment_index + 1,
                        "source_order": row.source_order,
                        "original_timestamp": row.timestamp.tz_convert(LOCAL_TZ),
                        "sequential_timestamp": sequential_start.tz_convert(LOCAL_TZ),
                        "samples": len(pressure),
                        "duration_sec": duration
                    })

                    sequential_start += pd.Timedelta(seconds=duration)

                axes[0].set_title(
                    "A. Original timestamp-based reconstruction"
                )

                axes[1].set_title(
                    "B. Sequential samples in decoder-returned order"
                )

                axes[0].legend(
                    loc="upper right",
                    ncol=min(7, len(example_rows))
                )

                # Use identical axis ranges for both panels.
                xmin = min(row.timestamp for row in example_rows)

                xmax = max(
                    sequential_start,
                    max(
                        row.timestamp + pd.Timedelta(
                            seconds=len(row.raw_values) / row.sample_rate_hz
                        )
                        for row in example_rows
                    )
                )

                finite_pressure = np.concatenate([
                    calibrate(row) for row in example_rows
                ])

                finite_pressure = finite_pressure[
                    np.isfinite(finite_pressure)
                ]

                if len(finite_pressure):

                    ymin = finite_pressure.min()
                    ymax = finite_pressure.max()
                    margin = max(1, 0.05 * (ymax - ymin))

                    for ax in axes:
                        ax.set_ylim(ymin - margin, ymax + margin)

                for ax in axes:

                    ax.set_xlim(xmin, xmax)
                    ax.set_ylabel("Pressure (mmHg)")
                    ax.set_xlabel("MOVER local recording time")
                    ax.grid(alpha=0.2)

                    ax.xaxis.set_major_formatter(
                        mdates.DateFormatter(
                            "%H:%M:%S",
                            tz=LOCAL_TZ
                        )
                    )

                fig.suptitle(
                    f"INVP1 fragment continuity | {log_id}\n"
                    f"{best_example['filename']}",
                    fontsize=14
                )

                fig.tight_layout(rect=[0, 0, 1, 0.92])

                output_file = OUTPUT_DIR / f"{log_id}_fragment_continuity.png"
                fig.savefig(output_file, dpi=180, bbox_inches="tight")
                plt.close(fig)

                print(f"\nRepresentative fragments: {log_id}")
                print(pd.DataFrame(example_table).to_string(index=False))
                print(f"Exported: {output_file}")

            else:
                print(f"\nNo qualifying compensated duplicate example: {log_id}")

        except Exception as e:
            errors.append({"LOG_ID": log_id, "error": str(e)})
            print(f"ERROR: {log_id}: {e}")

    ################################
    # 6. Fragment comparison summary
    ################################

    df_pairs = pd.DataFrame(pair_records)

    if not df_pairs.empty:

        summary = df_pairs.groupby(
            ["LOG_ID", "timing_group"]
        ).agg(
            fragment_pairs=("timing_group", "size"),
            duplicate_timestamps=("duplicate_timestamp", "sum"),
            duplicate_payloads=("duplicate_payload", "sum"),
            informative_pairs=("informative_pair", "sum"),
            informative_duplicate_payloads=("informative_duplicate_payload", "sum"),
            compensated_gaps=("compensated_gap", "sum"),
            median_gap_ms=("gap_ms", "median"),
            median_seam_jump=("seam_jump_mmhg", "median"),
            median_native_change=("native_change_mmhg", "median")
        )

        summary["duplicate_payload_pct"] = (
            100 * summary["duplicate_payloads"] / summary["fragment_pairs"]
        )

        summary["compensated_gap_pct"] = (
            100 * summary["compensated_gaps"] / summary["fragment_pairs"]
        )

        summary["informative_duplicate_pct"] = (
            100 * summary["informative_duplicate_payloads"]
            / summary["informative_pairs"].replace(0, np.nan)
        )

        print("\nINVP1 consecutive fragment comparison:")
        print(summary.round(3).to_string())

    ################################
    # 7. Archive duration comparison
    ################################

    df_archives = pd.DataFrame(archive_records)

    if not df_archives.empty:

        archive_summary = df_archives.groupby("LOG_ID").agg(
            archives=("filename", "size"),
            fragments=("fragments", "sum"),
            sample_duration_sec=("sample_duration_sec", "sum"),
            timestamp_span_sec=("timestamp_span_sec", "sum"),
            duration_difference_sec=("duration_difference_sec", "sum"),
            median_archive_difference_sec=("duration_difference_sec", "median"),
            max_archive_difference_sec=("duration_difference_sec", "max"),
            integer_second_timestamp_pct=("integer_second_timestamp_pct", "mean")
        )

        print("\nINVP1 archive duration comparison:")
        print(archive_summary.round(3).to_string())

    print(f"\nErrors: {len(errors)}")

    if errors:
        print(pd.DataFrame(errors).to_string(index=False))

    print(f"\nOutput: {OUTPUT_DIR}")

    return df_pairs, df_archives




def investigate_invp1_timestamp_correction():
    """Compare sequential, strict timestamp and corrected reconstruction."""

    import contextlib
    import os
    from pathlib import Path
    from waveform_decode import standardise_surgical_timestamps
    from mover_waveform_validation import (
        load_art_segments_for_screening,
        screen_invp1_coverage,
        correct_invp1_fragment_timestamps
    )

    LOG_IDS = [
        "23cb3cfb8e200e1e",
        "907cf38260bf93d1",
        "e60aa5a5e7a0d6b1",
        "a2022b239bc2831e",
        "9880c6e0e8dfc011",
        "2ab8ecd48591140b"
    ]

    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "INVP1_timestamp_correction"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df = df.loc[df["LOG_ID"].isin(LOG_IDS)]

    records = []
    corrections = []
    errors = []

    for log_id in tqdm(LOG_IDS, desc="INVP1 timestamp correction", unit="procedure"):

        try:
            files = df.loc[df["LOG_ID"] == log_id]

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()

            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            # Decode original waveform once
            segments = load_art_segments_for_screening(files)
            segments = segments.loc[segments["channel"] == "INVP1"].copy()

            if segments.empty:
                raise ValueError("No INVP1 waveform")

            # Apply targeted timestamp correction
            corrected, stats = correct_invp1_fragment_timestamps(segments)

            corrections.append({
                "LOG_ID": log_id,
                "total_fragments": len(segments),
                **stats,
                "corrected_pct": 100 * stats["corrected_fragments"] / len(segments)
            })

            methods = [
                ("V3_sequential", segments, False),
                ("V4_timestamp_aligned", segments, True),
                ("V5_timestamp_corrected", corrected, True)
            ]

            for method, data, timestamp_aligned in methods:

                try:
                    with open(os.devnull, "w") as quiet:
                        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                            intervals = screen_invp1_coverage(
                                data, in_or, out_or,
                                return_intervals=True,
                                timestamp_aligned=timestamp_aligned
                            )

                    observed_sec = float(intervals["duration_sec"].sum()) if not intervals.empty else 0.0

                    if not np.isfinite(observed_sec) or not 0 <= observed_sec <= surgery_sec + 1e-6:
                        raise ValueError("Invalid observed MAP duration")

                    records.append({
                        "LOG_ID": log_id,
                        "method": method,
                        "surgery_minutes": surgery_sec / 60,
                        "observed_MAP_sec": observed_sec,
                        "MAP_coverage_pct": 100 * observed_sec / surgery_sec,
                        "SQA_pass": observed_sec > 0
                    })

                except Exception as exc:
                    errors.append({"LOG_ID": log_id, "method": method, "error": str(exc)})

        except Exception as exc:
            errors.append({"LOG_ID": log_id, "method": "Preparation", "error": str(exc)})

    df_results = pd.DataFrame(records)
    df_corrections = pd.DataFrame(corrections)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "method", "error"])

    df_results.to_csv(OUTPUT_DIR / "INVP1_reconstruction_comparison.csv", index=False)
    df_corrections.to_csv(OUTPUT_DIR / "INVP1_timestamp_corrections.csv", index=False)
    df_errors.to_csv(OUTPUT_DIR / "INVP1_errors.csv", index=False)

    print("\nINVP1 timestamp correction summary:")
    print(df_corrections.round(3).to_string(index=False))

    print("\nINVP1 individual reconstruction comparison:")
    print(df_results.round(3).to_string(index=False))

    if not df_results.empty:

        expected_methods = ["V3_sequential", "V4_timestamp_aligned", "V5_timestamp_corrected"]

        coverage = df_results.pivot(index="LOG_ID", columns="method", values="MAP_coverage_pct")
        coverage = coverage.reindex(columns=expected_methods)
        coverage["V5_vs_V4_pp"] = coverage["V5_timestamp_corrected"] - coverage["V4_timestamp_aligned"]
        coverage["V5_vs_V3_pp"] = coverage["V5_timestamp_corrected"] - coverage["V3_sequential"]

        print("\nINVP1 MAP coverage comparison:")
        print(coverage.round(3).to_string())

        coverage.to_csv(OUTPUT_DIR / "INVP1_MAP_coverage_comparison.csv")

        aggregate = df_results.groupby("method").agg(
            LOG_IDs=("LOG_ID", "nunique"),
            SQA_pass=("SQA_pass", "sum"),
            observed_MAP_sec=("observed_MAP_sec", "sum"),
            mean_coverage_pct=("MAP_coverage_pct", "mean"),
            median_coverage_pct=("MAP_coverage_pct", "median")
        )

        print("\nINVP1 aggregate reconstruction comparison:")
        print(aggregate.reindex(expected_methods).round(3).to_string())

    print(f"\nCompleted method evaluations: {len(df_results)}/18")
    print(f"Errors: {len(df_errors)}")

    if not df_errors.empty:
        print(df_errors.to_string(index=False))

    print(f"\nOutput: {OUTPUT_DIR}")




def investigate_invp1_ambiguous_timestamps():
    """Investigate ambiguous INVP1 timestamp correction patterns."""

    import matplotlib.dates as mdates
    from zoneinfo import ZoneInfo
    from pathlib import Path
    from mover_waveform_validation import (
        load_art_segments_for_screening,
        correct_invp1_fragment_timestamps
    )

    LOG_ID = "907cf38260bf93d1"
    ONE_SEC_NS = 1_000_000_000
    TIMEZONE = ZoneInfo("America/Los_Angeles")
    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "INVP1_ambiguous_timestamps"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load original INVP1 fragments
    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    files = df.loc[df["LOG_ID"] == LOG_ID]
    segments = load_art_segments_for_screening(files)
    segments = segments.loc[segments["channel"] == "INVP1"].copy()
    corrected, stats = correct_invp1_fragment_timestamps(segments)

    records = []
    archives = []
    examples = []

    for filename, group in corrected.groupby("filename", sort=False):

        group = group.reset_index(drop=True)
        timestamps = group["timestamp_before_v5"].astype("int64").to_numpy()
        shifts = group["timestamp_shift_sec"].to_numpy()
        durations = np.array([
            len(raw) / fs if fs > 0 else np.nan
            for raw, fs in zip(group["raw_values"], group["sample_rate_hz"])
        ])

        # Compare archive sample duration with timestamp span
        sample_duration = durations.sum()
        timestamp_span = (timestamps[-1] - timestamps[0]) / ONE_SEC_NS + durations[-1]

        archives.append({
            "filename": filename,
            "fragments": len(group),
            "sample_duration_sec": sample_duration,
            "timestamp_span_sec": timestamp_span,
            "duration_difference_sec": sample_duration - timestamp_span,
            "corrected_fragments": int(shifts.sum())
        })

        if len(group) < 4:
            continue

        gaps = np.diff(timestamps)
        candidates = np.flatnonzero(
            (gaps[:-1] == 0) & (gaps[1:] == 2 * ONE_SEC_NS)
        ) + 1
        candidate_set = set(candidates)

        for i in candidates:

            # Reproduce V5 ambiguous timing criterion
            if i < 2:
                continue

            previous_gap = timestamps[i - 1] - timestamps[i - 2]

            if previous_gap != 2 * ONE_SEC_NS or shifts[i - 2] != 0:
                continue

            previous_candidate = (i - 2) in candidate_set
            reason = (
                "Earlier_candidate_not_corrected"
                if previous_candidate
                else "Unpaired_preceding_gap"
            )

            start = max(0, i - 4)
            end = min(len(group), i + 5)
            window = group.iloc[start:end].copy()
            relative_times = (timestamps[start:end] - timestamps[start]) / ONE_SEC_NS

            records.append({
                "filename": filename,
                "fragment_index": i,
                "timestamp": group.loc[i, "timestamp_before_v5"],
                "ambiguity_type": reason,
                "previous_candidate": previous_candidate,
                "local_timestamp_pattern": ",".join(f"{t:g}" for t in relative_times),
                "previous_gap_sec": previous_gap / ONE_SEC_NS,
                "duplicate_gap_sec": gaps[i - 1] / ONE_SEC_NS,
                "following_gap_sec": gaps[i] / ONE_SEC_NS
            })

            examples.append({
                "filename": filename,
                "fragment_index": i,
                "reason": reason,
                "window": window
            })

    df_ambiguous = pd.DataFrame(records)
    df_archives = pd.DataFrame(archives)

    # Export timing diagnostics
    df_ambiguous.to_csv(OUTPUT_DIR / "INVP1_ambiguous_fragments.csv", index=False)
    df_archives.to_csv(OUTPUT_DIR / "INVP1_archive_duration.csv", index=False)

    print("\nV5 timestamp correction summary:")
    print(pd.Series(stats).to_string())

    print("\nINVP1 archive duration comparison:")
    print(df_archives.round(3).to_string(index=False))

    if df_ambiguous.empty:
        print("\nNo ambiguous fragments found.")
        return

    print("\nAmbiguous timestamp classification:")
    print(df_ambiguous["ambiguity_type"].value_counts().to_string())

    print("\nMost frequent local timestamp patterns:")
    print(df_ambiguous["local_timestamp_pattern"].value_counts().head(15).to_string())

    print("\nRepresentative ambiguous fragments:")
    print(df_ambiguous.head(10).to_string(index=False))

    # Select three representative examples
    selected = []

    for reason in df_ambiguous["ambiguity_type"].unique():

        candidates = [e for e in examples if e["reason"] == reason]
        selected.append(candidates[len(candidates) // 2])

    for index in np.linspace(0, len(examples) - 1, 3, dtype=int):

        example = examples[index]

        if not any(
            e["filename"] == example["filename"]
            and e["fragment_index"] == example["fragment_index"]
            for e in selected
        ):
            selected.append(example)

        if len(selected) >= 3:
            break

    # Compare three reconstruction approaches
    for plot_id, example in enumerate(selected[:3], start=1):

        window = example["window"]

        fig, axes = plt.subplots(3, 1, figsize=(18, 10), sharey=True)

        sequential_start = window["timestamp_before_v5"].iloc[0]

        for number, row in enumerate(window.itertuples(index=False)):

            fs = float(row.sample_rate_hz)

            if fs <= 0:
                continue

            raw = np.asarray(row.raw_values, dtype=float).copy()
            raw[np.isin(raw, [-32767, -32768])] = np.nan

            pressure = raw * row.gain_corrected + row.offset
            elapsed = pd.to_timedelta(np.arange(len(raw)) / fs, unit="s")

            starts = [
                row.timestamp_before_v5,
                row.timestamp,
                sequential_start
            ]

            color = plt.get_cmap("tab10")(number % 10)

            for ax, timestamp in zip(axes, starts):

                ax.plot(timestamp + elapsed, pressure, color=color, linewidth=1.2, label=f"Fragment {number + 1}")
                ax.axvline(timestamp, color=color, linestyle=":", alpha=0.4)

            sequential_start += pd.to_timedelta(len(raw) / fs, unit="s")

        titles = [
            "A. Original timestamp alignment",
            "B. V5 local timestamp correction",
            "C. Sequential samples in decoder order (diagnostic only)"
        ]

        for ax, title in zip(axes, titles):

            ax.set_title(title)
            ax.set_ylabel("Pressure (mmHg)")
            ax.set_xlabel("MOVER local recording time")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=TIMEZONE))
            ax.grid(alpha=0.2)

        axes[0].legend(loc="upper right", ncol=5, fontsize=8)

        fig.suptitle(
            f"INVP1 ambiguous timestamp investigation | {LOG_ID}\n"
            f"{example['filename']}\n"
            f"{example['reason']}",
            fontsize=13
        )

        fig.tight_layout(rect=[0, 0, 1, 0.94])

        output = OUTPUT_DIR / f"{LOG_ID}_ambiguous_{plot_id:02d}.png"
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"Exported: {output}")

    print(f"\nTotal ambiguous fragments: {len(df_ambiguous):,}")
    print(f"Output: {OUTPUT_DIR}")


def investigate_invp1_v6():
    """Compare V5 and V6 timestamp correction."""

    import contextlib
    import os
    from pathlib import Path
    from waveform_decode import standardise_surgical_timestamps
    from mover_waveform_validation import (
        load_art_segments_for_screening,
        correct_invp1_fragment_timestamps,
        correct_invp1_fragment_timestamps_v6,
        screen_invp1_coverage
    )

    LOG_IDS = [
        "23cb3cfb8e200e1e",
        "907cf38260bf93d1",
        "e60aa5a5e7a0d6b1",
        "a2022b239bc2831e",
        "9880c6e0e8dfc011",
        "2ab8ecd48591140b"
    ]

    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "INVP1_timestamp_correction_v6"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    records = []
    corrections = []

    for log_id in tqdm(LOG_IDS, desc="INVP1 V6 validation", unit="procedure"):

        files = df.loc[df["LOG_ID"] == log_id]
        in_values = files["IN_OR_DTTM"].dropna().unique()
        out_values = files["OUT_OR_DTTM"].dropna().unique()

        if len(in_values) != 1 or len(out_values) != 1:
            raise ValueError(f"{log_id}: Inconsistent surgical timestamps")

        boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
        in_or = boundaries["IN_OR_UTC"]
        out_or = boundaries["OUT_OR_UTC"]
        surgery_sec = boundaries["surgery_sec"]

        segments = load_art_segments_for_screening(files)
        segments = segments.loc[segments["channel"] == "INVP1"].copy()

        v5, _ = correct_invp1_fragment_timestamps(segments)
        v6, stats = correct_invp1_fragment_timestamps_v6(segments)

        corrections.append({"LOG_ID": log_id, **stats})

        methods = [
            ("V5_timestamp_corrected", v5),
            ("V6_bidirectional_corrected", v6)
        ]

        for method, data in methods:

            with open(os.devnull, "w") as quiet:
                with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                    intervals = screen_invp1_coverage(
                        data, in_or, out_or,
                        return_intervals=True,
                        timestamp_aligned=True
                    )

            observed_sec = float(intervals["duration_sec"].sum()) if not intervals.empty else 0.0

            if not np.isfinite(observed_sec) or not 0 <= observed_sec <= surgery_sec + 1e-6:
                raise ValueError(f"{log_id}: Invalid observed MAP duration")

            records.append({
                "LOG_ID": log_id,
                "method": method,
                "corrected_fragments": int(data["timestamp_corrected"].sum()),
                "observed_MAP_sec": observed_sec,
                "MAP_coverage_pct": 100 * observed_sec / surgery_sec,
                "SQA_pass": observed_sec > 0
            })

    df_results = pd.DataFrame(records)
    df_corrections = pd.DataFrame(corrections)

    print("\nV6 timestamp correction summary:")
    print(df_corrections.set_index("LOG_ID").T.to_string())

    print("\nINVP1 reconstruction comparison:")
    print(df_results.round(3).to_string(index=False))

    df_results.to_csv(OUTPUT_DIR / "INVP1_V6_comparison.csv", index=False)
    df_corrections.to_csv(OUTPUT_DIR / "INVP1_V6_corrections.csv", index=False)

    print(f"\nOutput: {OUTPUT_DIR}")

def validate_invp1_v6_random(sample_size=20, random_seed=42):
    """Validate INVP1 V6 reconstruction on a stratified random cohort."""

    import contextlib
    import os
    from pathlib import Path
    from waveform_decode import standardise_surgical_timestamps
    from mover_waveform_validation import (
        load_art_segments_for_screening,
        correct_invp1_fragment_timestamps_v6,
        screen_invp1_coverage
    )

    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "INVP1_V6_random_validation"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_CSV = Path(WAVEFORM_VALIDATION_DIR_M) / "ART_final_v3" / "ART_features.csv"
    CHECKPOINT_CSV = OUTPUT_DIR / f"INVP1_V6_checkpoint_seed{random_seed}.csv"

    EXCLUDED_IDS = [
        "23cb3cfb8e200e1e",
        "907cf38260bf93d1",
        "e60aa5a5e7a0d6b1",
        "a2022b239bc2831e",
        "9880c6e0e8dfc011",
        "2ab8ecd48591140b"
    ]

    if sample_size <= 0 or sample_size % 2 != 0:
        raise ValueError("sample_size must be a positive even number")

    # 1. Select stratified random cohort
    baseline = pd.read_csv(BASELINE_CSV, dtype={"LOG_ID": str})

    if baseline["LOG_ID"].duplicated().any():
        raise ValueError("Duplicate LOG_ID in baseline registry")

    available = baseline["INVP1_available"].astype(str).str.lower().isin(["true", "1", "1.0"])
    baseline = baseline.loc[available & ~baseline["LOG_ID"].isin(EXCLUDED_IDS)].copy()
    baseline["INVP1_observed_sec"] = pd.to_numeric(baseline["INVP1_observed_sec"], errors="coerce")
    baseline = baseline.loc[baseline["INVP1_observed_sec"].notna()].copy()

    baseline["group"] = np.where(baseline["INVP1_observed_sec"] > 0, "Pass", "Fail")
    baseline = baseline.sort_values("LOG_ID")

    samples = []

    for group in ["Pass", "Fail"]:

        candidates = baseline.loc[baseline["group"] == group]

        if len(candidates) < sample_size // 2:
            raise ValueError(f"Insufficient {group} candidates")

        selected = candidates.sample(frac=1, random_state=random_seed).head(sample_size // 2)
        samples.append(selected)

        print(f"INVP1 | {group}: {len(candidates):,} candidates, {len(selected)} selected")

    cohort = pd.concat(samples, ignore_index=True)
    cohort.to_csv(OUTPUT_DIR / f"INVP1_V6_cohort_{sample_size}.csv", index=False)

    # 2. Load aligned waveform inventory
    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df = df.loc[df["LOG_ID"].isin(cohort["LOG_ID"])]
    grouped = df.groupby("LOG_ID", sort=False)

    # 3. Resume previously completed procedures
    records = {}

    if CHECKPOINT_CSV.exists():

        previous = pd.read_csv(CHECKPOINT_CSV, dtype={"LOG_ID": str})

        if previous["LOG_ID"].duplicated().any():
            raise ValueError("Duplicate LOG_ID in checkpoint")

        records = {
            row["LOG_ID"]: row
            for row in previous.to_dict("records")
            if pd.isna(row["error"])
        }

    pending = cohort.loc[~cohort["LOG_ID"].isin(records)].copy()

    print(f"\nTotal selected LOG_IDs: {len(cohort)}")
    print(f"Previously completed: {len(cohort) - len(pending)}")
    print(f"Pending: {len(pending)}")

    # 4. Validate MAP interval integrity
    def validate_map_intervals(intervals, surgery_sec):

        if intervals.empty:
            return 0.0

        intervals = intervals.sort_values("start_sec")
        starts = intervals["start_sec"].to_numpy(dtype=float)
        ends = intervals["end_sec"].to_numpy(dtype=float)
        durations = intervals["duration_sec"].to_numpy(dtype=float)

        if not np.isfinite(np.concatenate([starts, ends, durations])).all():
            raise ValueError("Non-finite MAP intervals")

        if np.any(ends <= starts) or np.any(durations <= 0):
            raise ValueError("Invalid MAP interval duration")

        if not np.allclose(durations, ends - starts, rtol=0, atol=1e-6):
            raise ValueError("MAP interval duration mismatch")

        if np.any(starts < -1e-6) or np.any(ends > surgery_sec + 1e-6):
            raise ValueError("MAP intervals outside surgery")

        if len(starts) > 1:
            if np.any(starts[1:] < np.maximum.accumulate(ends)[:-1] - 1e-6):
                raise ValueError("Overlapping MAP intervals")

        observed_sec = float(durations.sum())

        if observed_sec > surgery_sec + 1e-6:
            raise ValueError("MAP duration exceeds surgery duration")

        return observed_sec

    # 5. Compare V4 and V6 reconstruction
    progress = tqdm(
        pending.itertuples(index=False),
        total=len(pending),
        desc="INVP1 V6 random validation",
        unit="procedure"
    )

    for row in progress:

        log_id = row.LOG_ID

        result = {
            "LOG_ID": log_id,
            "group": row.group,
            "surgery_sec": np.nan,
            "V3_MAP_sec": row.INVP1_observed_sec,
            "V4_MAP_sec": np.nan,
            "V6_MAP_sec": np.nan,
            "V4_coverage_pct": np.nan,
            "V6_coverage_pct": np.nan,
            "V6_vs_V4_pp": np.nan,
            "V6_vs_V3_sec": np.nan,
            "V4_SQA_pass": np.nan,
            "V6_SQA_pass": np.nan,
            "error": None
        }

        try:

            files = grouped.get_group(log_id)
            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()

            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or = boundaries["IN_OR_UTC"]
            out_or = boundaries["OUT_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            result["surgery_sec"] = surgery_sec

            # Decode waveform only once
            segments = load_art_segments_for_screening(files)
            segments = segments.loc[segments["channel"] == "INVP1"].copy()

            if segments.empty:
                raise ValueError("No INVP1 waveform")

            v6, stats = correct_invp1_fragment_timestamps_v6(segments)

            result.update({
                "total_fragments": len(segments),
                **stats
            })

            methods = [
                ("V4", segments),
                ("V6", v6)
            ]

            for method, data in methods:

                with open(os.devnull, "w") as quiet:
                    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):

                        intervals = screen_invp1_coverage(
                            data, in_or, out_or,
                            return_intervals=True,
                            timestamp_aligned=True
                        )

                observed_sec = validate_map_intervals(intervals, surgery_sec)

                result[f"{method}_MAP_sec"] = observed_sec
                result[f"{method}_coverage_pct"] = 100 * observed_sec / surgery_sec
                result[f"{method}_SQA_pass"] = observed_sec > 0

            result["V6_vs_V4_pp"] = result["V6_coverage_pct"] - result["V4_coverage_pct"]
            result["V6_vs_V3_sec"] = result["V6_MAP_sec"] - result["V3_MAP_sec"]

            progress.set_postfix({
                "V4": f"{result['V4_coverage_pct']:.2f}%",
                "V6": f"{result['V6_coverage_pct']:.2f}%"
            })

        except Exception as exc:

            result["error"] = f"{type(exc).__name__}: {exc}"
            tqdm.write(f"ERROR {log_id}: {result['error']}")

        records[log_id] = result

        # Save checkpoint after each procedure
        temp_path = CHECKPOINT_CSV.with_suffix(".tmp.csv")
        pd.DataFrame(records.values()).to_csv(temp_path, index=False)
        os.replace(temp_path, CHECKPOINT_CSV)

    # 6. Compile validation results
    results = pd.DataFrame(records.values())
    results = results.loc[results["LOG_ID"].isin(cohort["LOG_ID"])].copy()

    errors = results.loc[results["error"].notna()].copy()
    valid = results.loc[results["error"].isna()].copy()

    results.to_csv(OUTPUT_DIR / f"INVP1_V6_results_{sample_size}.csv", index=False)
    errors.to_csv(OUTPUT_DIR / f"INVP1_V6_errors_{sample_size}.csv", index=False)

    if valid.empty:
        print("\nNo successful evaluations")
        return results

    # 7. Compare SQA status
    v4_pass = valid["V4_MAP_sec"] > 0
    v6_pass = valid["V6_MAP_sec"] > 0

    valid["status_change"] = np.select(
        [
            v4_pass & v6_pass,
            ~v4_pass & v6_pass,
            v4_pass & ~v6_pass
        ],
        [
            "Both_pass",
            "Recovered_by_V6",
            "Lost_by_V6"
        ],
        default="Both_fail"
    )

    columns = [
        "LOG_ID", "group",
        "V3_MAP_sec", "V4_MAP_sec", "V6_MAP_sec",
        "V4_coverage_pct", "V6_coverage_pct",
        "V6_vs_V4_pp", "status_change"
    ]

    print("\nIndividual INVP1 reconstruction comparison:")
    print(valid[columns].round(3).to_string(index=False))

    print("\nSQA status comparison:")
    print(pd.crosstab(valid["group"], valid["status_change"], margins=True).to_string())

    # 8. Aggregate performance
    summary = valid.groupby("group").agg(
        LOG_IDs=("LOG_ID", "nunique"),
        V3_MAP_sec=("V3_MAP_sec", "sum"),
        V4_MAP_sec=("V4_MAP_sec", "sum"),
        V6_MAP_sec=("V6_MAP_sec", "sum"),
        V4_median_coverage=("V4_coverage_pct", "median"),
        V6_median_coverage=("V6_coverage_pct", "median"),
        median_coverage_change_pp=("V6_vs_V4_pp", "median"),
        corrected_fragments=("V6_corrected_fragments", "sum")
    )

    print("\nAggregate INVP1 reconstruction comparison:")
    print(summary.round(3).to_string())

    print("\nCoverage changes:")
    print(f"Improved: {(valid['V6_vs_V4_pp'] > 1e-6).sum()}")
    print(f"Unchanged: {np.isclose(valid['V6_vs_V4_pp'], 0, atol=1e-6).sum()}")
    print(f"Reduced: {(valid['V6_vs_V4_pp'] < -1e-6).sum()}")

    print("\nOverall SQA comparison:")
    print(f"V4 pass: {v4_pass.sum()}/{len(valid)}")
    print(f"V6 pass: {v6_pass.sum()}/{len(valid)}")
    print(f"Recovered by V6: {(~v4_pass & v6_pass).sum()}")
    print(f"Lost by V6: {(v4_pass & ~v6_pass).sum()}")

    print(f"\nCompleted: {len(valid)}/{sample_size}")
    print(f"Errors: {len(errors)}")

    if not errors.empty:
        print(errors[["LOG_ID", "error"]].to_string(index=False))

    valid.to_csv(OUTPUT_DIR / f"INVP1_V6_validated_{sample_size}.csv", index=False)
    summary.to_csv(OUTPUT_DIR / f"INVP1_V6_summary_{sample_size}.csv")

    print(f"\nOutput: {OUTPUT_DIR}")

    return results



def inspect_ecg_waveforms(channel="GE_ECG", sample_size=20, random_seed=42):
    """Inspect ECG channel metadata, fragment timing and waveform continuity."""
    from pathlib import Path
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from tqdm import tqdm
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    if channel not in ["GE_ECG", "ECG1"]:
        raise ValueError(f"Unsupported ECG channel: {channel}")

    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / f"{channel}_initial_inspection"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_TZ = ZoneInfo("America/Los_Angeles")

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df = df.loc[df["LOG_ID"].notna()].copy()
    df["LOG_ID"] = df["LOG_ID"].astype(str)

    ################################
    # Select PPG candidate LOG_IDs
    ################################

    AVAILABILITY_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ECG_channel_availability"
    )

    df_registry = pd.read_csv(
        AVAILABILITY_DIR / "ECG_channel_availability.csv",
        dtype={"LOG_ID": str}
    )

    SAMPLE_GROUPS = {
        "ECG1_only": sample_size // 4,
        "GE_ECG_only": sample_size // 4,
        "Both_available": sample_size - 2 * (sample_size // 4)
    }

    log_ids = []

    for status, n in SAMPLE_GROUPS.items():

        candidates = df_registry.loc[
            df_registry["ECG_availability_status"].eq(status),
            "LOG_ID"
        ].drop_duplicates().sort_values()

        selected = candidates.sample(
            n=min(n, len(candidates)),
            random_state=random_seed
        ).tolist()

        log_ids.extend(selected)

        print(f"{status}: {len(selected)} selected")

    print(f"\nTarget PPG channel: {channel}")
    print(f"Selected LOG_IDs: {len(log_ids)}")


    pd.DataFrame({"LOG_ID": log_ids}).to_csv(OUTPUT_DIR / "PPG_cohort.csv", index=False)
    inventory, metadata, timing, archives, errors = [], [], [], [], []
    plot_count = 0

    def plot_fragments(rows, log_id, filename):
        fig, axes = plt.subplots(2, 1, figsize=(18, 7), sharey=True)
        sequential_start = rows[0].timestamp
        for i, row in enumerate(rows):
            raw = np.asarray(row.raw_values, dtype=float)
            fs = row.sample_rate_hz
            elapsed = np.arange(len(raw)) / fs / 86400
            original_x = mdates.date2num(row.timestamp.to_pydatetime()) + elapsed
            sequential_x = mdates.date2num(sequential_start.to_pydatetime()) + elapsed
            color = plt.cm.tab10(i % 10)

            axes[0].plot(original_x, raw, color=color, lw=0.9, label=f"Fragment {i + 1}")
            axes[1].plot(sequential_x, raw, color=color, lw=0.9, label=f"Fragment {i + 1}")

            for ax, x in zip(axes, [original_x, sequential_x]):
                ax.axvline(x[0], color=color, linestyle=":", alpha=0.5)

            sequential_start += pd.Timedelta(seconds=len(raw) / fs)

        axes[0].set_title("A. Original timestamp-based placement")
        axes[1].set_title("B. Sequential samples in decoder-returned order")

        for ax in axes:
            ax.set_ylabel("Digital samples")
            ax.set_xlabel("MOVER local recording time")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=LOCAL_TZ))
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right", ncol=min(len(rows), 7), fontsize=8)

        fig.suptitle(f"{channel} fragment continuity | {log_id}\n{filename}")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{log_id}_{channel}_continuity.png", dpi=180)
        plt.close(fig)

    for log_id in tqdm(log_ids, desc=f"{channel} initial inspection", unit="procedure"):
        try:
            files = df.loc[df["LOG_ID"].eq(log_id)]
            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()

            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            bounds = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = bounds["IN_OR_UTC"], bounds["OUT_OR_UTC"]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")
            segments, available_channels = [], set()

            # Decode original waveform fragments
            for file in files.itertuples(index=False):
                try:
                    decoded = decode_waveform_file(file.filepath)
                except Exception as exc:
                    errors.append({"LOG_ID": log_id, "filename": file.filename, "error": str(exc)})
                    continue

                for seg in decoded:
                    fs = float(seg["sample_rate_hz"])
                    raw = np.asarray(seg["raw_values"])
                    start = pd.Timestamp(seg["timestamp_utc"])

                    if not np.isfinite(fs) or fs <= 0 or len(raw) == 0:
                        continue

                    duration = len(raw) / fs
                    end = start + pd.Timedelta(seconds=duration)

                    if end <= in_or or start >= out_or:
                        continue

                    available_channels.add(seg["channel"])

                    if seg["channel"] != channel:
                        continue

                    segments.append({
                        **seg, "filename": file.filename,
                        "timestamp": start, "end": end,
                        "duration_sec": duration
                    })

            inventory.extend({"LOG_ID": log_id, "channel": c} for c in sorted(available_channels, key=str))
            if not segments:
                continue

            ecg = pd.DataFrame(segments)

            # Sampling and calibration metadata
            for keys, group in ecg.groupby(
                ["sample_rate_hz", "gain_original", "offset"], dropna=False
            ):
                fs, gain, offset = keys
                metadata.append({
                    "LOG_ID": log_id, "channel": channel,
                    "sampling_rate": fs, "gain_original": gain, "offset": offset,
                    "fragments": len(group),
                    "median_points": group["decoded_points"].median(),
                    "median_fragment_sec": group["duration_sec"].median(),
                    "point_count_mismatch": group["decoded_points"].ne(group["expected_points"]).sum()
                })

            # Inspect original decoder-returned fragment order
            gaps, duplicates, payload_duplicates = [], [], []
            overlaps, positive_gaps, contiguous = [], [], []
            seam_jumps, native_changes = [], []
            flat_fragments = extreme_samples = total_samples = 0
            complete_fragments = 0
            best_example, best_score = None, -1

            for filename, archive in ecg.groupby("filename", sort=False):
                archive = archive.loc[archive["timestamp"].ge(in_or) & archive["end"].le(out_or)]
                rows = list(archive.itertuples(index=False))

                if not rows:
                    continue

                complete_fragments += len(rows)
                sample_sec = archive["duration_sec"].sum()
                span_sec = (archive["end"].max() - archive["timestamp"].min()).total_seconds()

                archives.append({
                    "LOG_ID": log_id, "channel": channel, "filename": filename,
                    "fragments": len(rows),
                    "sample_duration_sec": sample_sec,
                    "timestamp_span_sec": span_sec,
                    "duration_difference_sec": sample_sec - span_sec
                })

                for row in rows:
                    raw = np.asarray(row.raw_values)
                    total_samples += len(raw)
                    extreme_samples += np.isin(raw, [-32768, -32767, 32767]).sum()
                    flat_fragments += int(np.min(raw) == np.max(raw))

                for i in range(1, len(rows)):
                    previous, current = rows[i - 1], rows[i]
                    fs = current.sample_rate_hz

                    if previous.sample_rate_hz != fs:
                        continue

                    gap = (current.timestamp - previous.end).total_seconds()
                    tolerance = 0.5 / fs
                    a = np.asarray(previous.raw_values, dtype=float)
                    b = np.asarray(current.raw_values, dtype=float)

                    gaps.append(gap * 1000)
                    duplicates.append(current.timestamp == previous.timestamp)
                    payload_duplicates.append(np.array_equal(a, b))
                    overlaps.append(gap < -tolerance)
                    positive_gaps.append(gap > tolerance)
                    contiguous.append(abs(gap) <= tolerance)

                    if min(len(a), len(b)) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0:
                        seam_jumps.append(abs(b[0] - a[-1]))
                        native_changes.append(np.median(np.r_[np.abs(np.diff(a)), np.abs(np.diff(b))]))

                        score = 2 if current.timestamp == previous.timestamp else int(abs(gap) > tolerance)
                        if score > best_score:
                            best_example = (filename, rows[max(0, i - 3):i + 4])
                            best_score = score

            timing.append({
                "LOG_ID": log_id, "channel": channel,
                "fragments": len(ecg),
                "complete_fragments": complete_fragments,
                "fragment_pairs": len(gaps),
                "nominal_recorded_sec": ecg["duration_sec"].sum(),
                "median_gap_ms": np.median(gaps) if gaps else np.nan,
                "p5_gap_ms": np.percentile(gaps, 5) if gaps else np.nan,
                "p95_gap_ms": np.percentile(gaps, 95) if gaps else np.nan,
                "duplicate_timestamp_pct": 100 * np.mean(duplicates) if gaps else np.nan,
                "duplicate_payload_pct": 100 * np.mean(payload_duplicates) if gaps else np.nan,
                "overlap_pct": 100 * np.mean(overlaps) if gaps else np.nan,
                "positive_gap_pct": 100 * np.mean(positive_gaps) if gaps else np.nan,
                "contiguous_pct": 100 * np.mean(contiguous) if gaps else np.nan,
                "median_seam_jump": np.median(seam_jumps) if seam_jumps else np.nan,
                "median_native_change": np.median(native_changes) if native_changes else np.nan,
                "flat_fragments": flat_fragments,
                "flat_fragment_pct": 100 * flat_fragments / complete_fragments if complete_fragments else np.nan,
                "extreme_digital_pct": 100 * extreme_samples / total_samples if total_samples else np.nan
            })

            if best_example is not None and plot_count < 3:
                filename, rows = best_example
                plot_fragments(rows, log_id, filename)
                plot_count += 1

        except Exception as exc:
            errors.append({"LOG_ID": log_id, "filename": None, "error": str(exc)})
            tqdm.write(f"ERROR {log_id}: {exc}")

    df_inventory = pd.DataFrame(inventory, columns=["LOG_ID", "channel"])
    df_metadata = pd.DataFrame(metadata)
    df_timing = pd.DataFrame(timing)
    df_archives = pd.DataFrame(archives)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "filename", "error"])

    print("\nWaveform channel inventory:")
    print(df_inventory.groupby("channel")["LOG_ID"].nunique().sort_values(ascending=False).to_string())

    if not df_metadata.empty:
        print("\nECG sampling and calibration metadata:")
        print(df_metadata.groupby(
            ["channel", "sampling_rate", "gain_original", "offset"], dropna=False
        ).agg(
            LOG_IDs=("LOG_ID", "nunique"),
            fragments=("fragments", "sum"),
            median_points=("median_points", "median"),
            median_fragment_sec=("median_fragment_sec", "median"),
            point_count_mismatch=("point_count_mismatch", "sum")
        ).round(3).to_string())

    if not df_timing.empty:
        print("\nIndividual ECG fragment timing:")
        print(df_timing.round(3).to_string(index=False))
        print("\nECG channel timing summary:")
        print(df_timing.drop(columns="LOG_ID").groupby("channel").median(numeric_only=True).round(3).T)

    if not df_archives.empty:
        print("\nECG archive duration comparison:")
        print(df_archives.groupby("channel").agg(
            archives=("filename", "size"),
            sample_duration_sec=("sample_duration_sec", "sum"),
            timestamp_span_sec=("timestamp_span_sec", "sum"),
            median_duration_difference_sec=("duration_difference_sec", "median")
        ).round(3).to_string())

    for name, result in [
        ("PPG_channel_inventory", df_inventory),
        ("PPG_metadata", df_metadata),
        ("PPG_fragment_timing", df_timing),
        ("PPG_archive_duration", df_archives),
        ("PPG_errors", df_errors)
    ]:
        result.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    available_ids = df_inventory.loc[df_inventory["channel"].eq(channel), "LOG_ID"].nunique()
    print(f"\nSelected LOG_IDs: {len(log_ids)}")
    print(f"LOG_IDs containing {channel}: {available_ids}")
    print(f"Archive/procedure errors: {len(df_errors)}")
    print(f"Output: {OUTPUT_DIR}")
    return df_timing


def investigate_ge_ecg_signal_quality():
    """Inspect original GE_ECG morphology and frequency characteristics."""
    from pathlib import Path
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from scipy.signal import periodogram
    from tqdm import tqdm
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    LOG_IDS = {
        "55761b77e45ad15e": "Recognisable_ECG",
        "40eaa8a6fc2033b2": "Moderate_fluctuation",
        "51277bef8f7804f0": "High_fluctuation",
        "fdc1f5df4be97b05": "High_fluctuation",
        "1ec3d5c5c0f24f92": "Very_high_fluctuation",
        "debe08e49d53756d": "Flatline"
    }
    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "GE_ECG_signal_quality"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_TZ = ZoneInfo("America/Los_Angeles")
    FS = 180.0
    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df["LOG_ID"] = df["LOG_ID"].astype(str)
    results, errors = [], []

    for log_id, group in tqdm(LOG_IDS.items(), desc="GE_ECG signal investigation"):
        try:
            files = df.loc[df["LOG_ID"].eq(log_id)]
            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()
            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            bounds = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = bounds["IN_OR_UTC"], bounds["OUT_OR_UTC"]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")
            timestamps, samples = [], []

            # 1. Load complete original intraoperative fragments
            for file in files.itertuples(index=False):
                try:
                    decoded = decode_waveform_file(file.filepath)
                except Exception as exc:
                    errors.append({"LOG_ID": log_id, "filename": file.filename, "error": str(exc)})
                    continue

                for seg in decoded:
                    if seg["channel"] != "GE_ECG":
                        continue
                    raw = np.asarray(seg["raw_values"], dtype=float)
                    fs = float(seg["sample_rate_hz"])
                    if fs != FS or len(raw) != int(FS):
                        continue
                    start = pd.Timestamp(seg["timestamp_utc"])
                    end = start + pd.Timedelta(seconds=len(raw) / fs)
                    if start < in_or or end > out_or:
                        continue
                    timestamps.append(start)
                    samples.append(raw)

            if not samples:
                raise ValueError("No complete GE_ECG fragments")

            X = np.stack(samples)
            timestamps = pd.DatetimeIndex(timestamps)
            t = mdates.date2num(timestamps.to_pydatetime())
            raw_min, raw_max = X.min(axis=1), X.max(axis=1)
            amplitude = raw_max - raw_min
            native_change = np.median(np.abs(np.diff(X, axis=1)), axis=1)
            flat = amplitude == 0

            # 2. Frequency analysis independently within each fragment
            frequencies, power = periodogram(
                X, fs=FS, axis=1,
                detrend="constant", scaling="spectrum"
            )
            total_power = power.sum(axis=1)
            valid = total_power > 0
            dominant_frequency = np.full(len(X), np.nan)
            dominant_frequency[valid] = frequencies[np.argmax(power[valid], axis=1)]
            power_70_90 = np.full(len(X), np.nan)
            power_70_90[valid] = 100 * power[valid][:, frequencies >= 70].sum(axis=1) / total_power[valid]
            power_90 = np.full(len(X), np.nan)
            power_90[valid] = 100 * power[valid, -1] / total_power[valid]

            # 3. Investigate alternating samples
            odd_even_diff = np.abs(X[:, ::2].mean(axis=1) - X[:, 1::2].mean(axis=1))
            centred = X - X.mean(axis=1, keepdims=True)
            a, b = centred[:, :-1], centred[:, 1:]
            denominator = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
            lag1 = np.divide(
                (a * b).sum(axis=1), denominator,
                out=np.full(len(X), np.nan), where=denominator > 0
            )

            def median_valid(values):
                values = np.asarray(values)
                values = values[np.isfinite(values)]
                return np.median(values) if len(values) else np.nan

            results.append({
                "LOG_ID": log_id, "group": group,
                "fragments": len(X),
                "flat_fragment_pct": 100 * flat.mean(),
                "raw_min": X.min(), "raw_max": X.max(),
                "median_amplitude": np.median(amplitude),
                "median_native_change": np.median(native_change),
                "median_dominant_frequency_hz": median_valid(dominant_frequency),
                "median_power_70_90_pct": median_valid(power_70_90),
                "median_power_90_pct": median_valid(power_90),
                "median_odd_even_difference": np.median(odd_even_diff),
                "median_lag1_correlation": median_valid(lag1)
            })

            # 4. Select a representative fragment near median native change
            distance = np.abs(native_change - np.median(native_change))
            candidates = np.flatnonzero(distance == distance.min())
            idx = candidates[len(candidates) // 2]
            representative = X[idx]
            start = timestamps[idx]
            zoom_start = start - pd.Timedelta(seconds=4)
            zoom_end = start + pd.Timedelta(seconds=6)

            fig, axes = plt.subplots(4, 1, figsize=(18, 12))
            x_start = mdates.date2num(in_or.to_pydatetime())
            x_end = mdates.date2num(out_or.to_pydatetime())

            # Panel A: Entire surgery waveform envelope
            axes[0].vlines(t, raw_min, raw_max, color="tab:blue", lw=0.4)
            axes[0].set_xlim(x_start, x_end)
            ymin, ymax = X.min(), X.max()
            margin = max(1.0, 0.05 * (ymax - ymin))
            axes[0].set_ylim(ymin - margin, ymax + margin)
            axes[0].set_title(f"Entire surgery waveform envelope | Range: {ymin:.0f} to {ymax:.0f}")
            axes[0].set_ylabel("Digital samples")
            axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M", tz=LOCAL_TZ))

            # Panel B: Original timestamp-based 10-second waveform
            window = np.flatnonzero(
                (timestamps + pd.Timedelta(seconds=1) > zoom_start)
                & (timestamps < zoom_end)
            )
            elapsed = np.arange(int(FS)) / FS / 86400
            for j in window:
                axes[1].plot(t[j] + elapsed, X[j], color="tab:blue", lw=0.8)

            axes[1].set_xlim(
                mdates.date2num(zoom_start.to_pydatetime()),
                mdates.date2num(zoom_end.to_pydatetime())
            )
            axes[1].set_title("Original ECG fragments | 10-second window")
            axes[1].set_ylabel("Digital samples")
            axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=LOCAL_TZ))

            # Panel C: Individual samples within one fragment
            sample_time = np.arange(len(representative)) / FS
            axes[2].plot(sample_time, representative, color="grey", lw=0.8)
            axes[2].scatter(sample_time[::2], representative[::2], s=10, color="tab:blue", label="Odd samples")
            axes[2].scatter(sample_time[1::2], representative[1::2], s=10, color="tab:red", label="Even samples")
            axes[2].set_title("Individual digital samples | 1-second fragment")
            axes[2].set_xlabel("Elapsed fragment time (s)")
            axes[2].set_ylabel("Digital samples")
            axes[2].legend()

            # Panel D: Frequency spectrum without joining fragments
            if valid[idx]:
                axes[3].plot(frequencies, 100 * power[idx] / total_power[idx],
                             color="tab:blue", label="Representative fragment")
            if valid.any():
                normalised_power = power[valid] / total_power[valid, None]
                axes[3].plot(frequencies, 100 * np.mean(normalised_power, axis=0),
                             color="tab:orange", label="Mean spectrum across non-flat fragments")
                axes[3].legend()

            axes[3].axvline(60, color="grey", linestyle="--", alpha=0.7)
            axes[3].axvline(90, color="red", linestyle="--", alpha=0.7)
            axes[3].set_xlim(0, 92)
            axes[3].set_title("Frequency spectrum | 60 Hz and 90 Hz reference lines")
            axes[3].set_xlabel("Frequency (Hz)")
            axes[3].set_ylabel("Spectral power (%)")

            for ax in axes:
                ax.grid(alpha=0.2)
            axes[0].set_xlabel("Actual surgical time")
            axes[1].set_xlabel("Actual surgical time")
            fig.suptitle(f"GE_ECG signal investigation | {log_id}\n{group}")
            fig.tight_layout()
            path = OUTPUT_DIR / f"{group}_{log_id}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            tqdm.write(f"Exported: {path}")

        except Exception as exc:
            errors.append({"LOG_ID": log_id, "filename": None, "error": str(exc)})
            tqdm.write(f"ERROR {log_id}: {exc}")

    summary = pd.DataFrame(results)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "filename", "error"])
    print("\nGE_ECG signal quality summary:")
    print(summary.round(3).to_string(index=False))
    print(f"\nErrors: {len(df_errors)}")
    summary.to_csv(OUTPUT_DIR / "GE_ECG_signal_quality_summary.csv", index=False)
    df_errors.to_csv(OUTPUT_DIR / "GE_ECG_errors.csv", index=False)
    print(f"Output: {OUTPUT_DIR}")
    return summary





def inspect_ecg_channel_availability():
    """Screen ECG1 and GE_ECG availability before SQA."""
    import gzip
    import re
    import os
    from pathlib import Path
    from collections import Counter
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    CHANNELS = ("ECG1", "GE_ECG")
    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "ECG_channel_availability"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV = OUTPUT_DIR / "ECG_channel_availability.csv"
    CHANNEL_PATTERNS = {
        ch: re.compile(rb"""<mg\b[^>]*\bname\s*=\s*["']""" + ch.encode() + rb"""["']""")
        for ch in CHANNELS
    }

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df = df.loc[df["LOG_ID"].notna()].copy()
    df["LOG_ID"] = df["LOG_ID"].astype(str)
    grouped = df.groupby("LOG_ID", sort=False)
    log_ids = sorted(grouped.groups)

    # Resume previously completed procedures
    records = {}
    if OUTPUT_CSV.exists():
        previous = pd.read_csv(OUTPUT_CSV, dtype={"LOG_ID": str})

        if previous["LOG_ID"].duplicated().any():
            raise ValueError("Duplicate LOG_IDs in checkpoint")

        records = {row["LOG_ID"]: row for row in previous.to_dict("records")}

    pending = [log_id for log_id in log_ids if log_id not in records]
    print(f"\nTotal LOG_IDs: {len(log_ids):,}")
    print(f"Previously completed: {len(records):,}")
    print(f"Pending: {len(pending):,}")
    print(f"Target channels: {', '.join(CHANNELS)}")

    def inspect_archive(filepath, required_channels):
        """Decode only archives containing an unresolved ECG channel."""
        filepath = str(filepath)

        if filepath.endswith(".gz"):
            with gzip.open(filepath, "rb") as file:
                content = file.read()
        else:
            with open(filepath, "rb") as file:
                content = file.read()

        matched = {
            ch for ch in required_channels
            if CHANNEL_PATTERNS[ch].search(content) is not None
        }
        del content

        found = {ch: False for ch in required_channels}
        intervals = {ch: [] for ch in required_channels}
        if not matched:
            return found, intervals

        # Reuse the validated waveform decoder
        for seg in decode_waveform_file(filepath):
            channel = seg["channel"]

            if channel not in matched:
                continue

            found[channel] = True
            fs = float(seg["sample_rate_hz"])
            n_samples = len(seg["raw_values"])

            if not np.isfinite(fs) or fs <= 0 or n_samples == 0:
                continue

            start = pd.Timestamp(seg["timestamp_utc"])
            end = start + pd.Timedelta(seconds=n_samples / fs)
            intervals[channel].append((start, end))

        return found, intervals

    def save_checkpoint():
        temporary = OUTPUT_CSV.with_suffix(".tmp.csv")
        pd.DataFrame(records.values()).to_csv(temporary, index=False)
        os.replace(temporary, OUTPUT_CSV)

    progress = tqdm(pending, desc="ECG channel availability", unit="procedure")

    try:
        for i, log_id in enumerate(progress, start=1):
            record = {
                "LOG_ID": log_id,
                "ECG1_archive_available": False,
                "GE_ECG_archive_available": False,
                "ECG1_intraop_available": None,
                "GE_ECG_intraop_available": None,
                "ECG_availability_status": "Not_assessed",
                "archives_screened": 0,
                "archive_errors": 0,
                "error": None
            }
            errors = []

            try:
                files = grouped.get_group(log_id)
                in_values = files["IN_OR_DTTM"].dropna().unique()
                out_values = files["OUT_OR_DTTM"].dropna().unique()

                if len(in_values) != 1 or len(out_values) != 1:
                    raise ValueError("Inconsistent surgical timestamps")

                bounds = standardise_surgical_timestamps(in_values[0], out_values[0])
                in_or, out_or = bounds["IN_OR_UTC"], bounds["OUT_OR_UTC"]

                files = files.drop_duplicates("filepath").copy()
                files["CB_priority"] = files["filename"].str.contains("CB-", regex=False, na=False)
                files = files.sort_values(["CB_priority", "waveform_start"], ascending=[False, True])

                # Screen both channels independently
                for row in files.itertuples(index=False):
                    required = [
                        ch for ch in CHANNELS
                        if record[f"{ch}_intraop_available"] is not True
                    ]

                    # Stop only when both channels have been confirmed
                    if not required:
                        break

                    record["archives_screened"] += 1

                    try:
                        found, intervals = inspect_archive(row.filepath, required)
                    except Exception as exc:
                        errors.append(f"{row.filename}: {type(exc).__name__}: {exc}")
                        continue

                    for ch in required:
                        if found[ch]:
                            record[f"{ch}_archive_available"] = True

                        if any(start < out_or and end > in_or for start, end in intervals[ch]):
                            record[f"{ch}_intraop_available"] = True

                # Unconfirmed channels remain unknown if archive errors exist
                if not errors:
                    for ch in CHANNELS:
                        if record[f"{ch}_intraop_available"] is None:
                            record[f"{ch}_intraop_available"] = False

                ecg1 = record["ECG1_intraop_available"]
                ge_ecg = record["GE_ECG_intraop_available"]

                if ecg1 is True and ge_ecg is True:
                    status = "Both_available"
                elif ecg1 is True and ge_ecg is False:
                    status = "ECG1_only"
                elif ecg1 is False and ge_ecg is True:
                    status = "GE_ECG_only"
                elif ecg1 is False and ge_ecg is False:
                    status = "Neither_available"
                else:
                    status = "Incomplete_screening"

                record["ECG_availability_status"] = status

            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                record["ECG_availability_status"] = "Processing_error"

            record["archive_errors"] = len(errors)
            record["error"] = " | ".join(errors) if errors else None
            records[log_id] = record

            if i % 100 == 0:
                save_checkpoint()
                counts = Counter(r["ECG_availability_status"] for r in records.values())
                progress.set_postfix(
                    completed=len(records),
                    ECG1_only=counts["ECG1_only"],
                    GE_ECG_only=counts["GE_ECG_only"],
                    Both=counts["Both_available"]
                )

    finally:
        if records:
            save_checkpoint()

    # Compile channel availability
    results = pd.DataFrame(records.values())
    ecg1_available = results["ECG1_intraop_available"].eq(True)
    ge_ecg_available = results["GE_ECG_intraop_available"].eq(True)
    both_available = ecg1_available & ge_ecg_available
    any_available = ecg1_available | ge_ecg_available

    summary = pd.DataFrame({
        "ECG_channel": ["ECG1", "GE_ECG", "Both", "Any_ECG"],
        "LOG_IDs": [
            ecg1_available.sum(),
            ge_ecg_available.sum(),
            both_available.sum(),
            any_available.sum()
        ]
    })
    summary["Percentage"] = 100 * summary["LOG_IDs"] / len(results)

    statuses = [
        "ECG1_only", "GE_ECG_only", "Both_available",
        "Neither_available", "Incomplete_screening", "Processing_error"
    ]
    combination = results["ECG_availability_status"].value_counts().reindex(statuses, fill_value=0)
    combination = combination.rename("LOG_IDs").rename_axis("ECG_status").reset_index()
    combination["Percentage"] = 100 * combination["LOG_IDs"] / len(results)

    print("\nECG channel availability:")
    print(summary.round(3).to_string(index=False))

    print("\nECG channel combination:")
    print(combination.round(3).to_string(index=False))

    print("\nECG channel cross-tabulation:")
    print(pd.crosstab(
        results["ECG1_intraop_available"].map({True: "Available", False: "Unavailable"}).fillna("Unknown"),
        results["GE_ECG_intraop_available"].map({True: "Available", False: "Unavailable"}).fillna("Unknown"),
        rownames=["ECG1"], colnames=["GE_ECG"], margins=True
    ).to_string())

    # Export channel-specific candidate cohorts
    results.loc[ecg1_available].to_csv(OUTPUT_DIR / "ECG1_available_LOG_IDs.csv", index=False)
    results.loc[ge_ecg_available].to_csv(OUTPUT_DIR / "GE_ECG_available_LOG_IDs.csv", index=False)
    results.loc[both_available].to_csv(OUTPUT_DIR / "Both_ECG_available_LOG_IDs.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "ECG_channel_summary.csv", index=False)
    combination.to_csv(OUTPUT_DIR / "ECG_channel_combination.csv", index=False)

    print(f"\nTotal LOG_IDs: {len(results):,}")
    print(f"Archives screened: {results['archives_screened'].sum():,}")
    print(f"Archive/processing errors: {results['archive_errors'].sum():,}")
    print(f"Output: {OUTPUT_DIR}")
    return results


def correct_ecg1_fragment_timestamps_v6(df_segments):
    """Experimental bidirectional ECG1 timestamp correction."""
    FS = 300
    ONE_SEC_NS = 1_000_000_000
    INVALID_VALUES = [-32768, -32767, 32767]

    df = df_segments.copy().reset_index(drop=True)
    df["timestamp_before_v6"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    shifts = np.zeros(len(df), dtype=np.int8)

    stats = dict.fromkeys([
        "candidate_runs", "corrected_runs", "unbalanced_runs",
        "ineligible_payload", "duplicate_payload", "seam_failure",
        "forward_corrected", "backward_corrected", "corrected_fragments"
    ], 0)

    for filename, group in df.loc[df["channel"].eq("ECG1")].groupby("filename", sort=False):
        indices = group.index.to_numpy()
        timestamps = group["timestamp_before_v6"].astype("int64").to_numpy()
        rates = group["sample_rate_hz"].to_numpy(dtype=float)
        arrays = [np.asarray(raw, dtype=float) for raw in group["raw_values"]]
        eligible = np.array([
            fs == FS and len(raw) == FS and np.isfinite(raw).all()
            and np.ptp(raw) > 0 and not np.isin(raw, INVALID_VALUES).any()
            for fs, raw in zip(rates, arrays)
        ])
        gaps = np.diff(timestamps)
        anomalies = np.flatnonzero((gaps == 0) | (gaps == 2 * ONE_SEC_NS))
        if not len(anomalies):
            continue

        runs = np.split(anomalies, np.flatnonzero(np.diff(anomalies) != 1) + 1)
        for run in runs:
            stats["candidate_runs"] += 1
            start, end = run[0], run[-1] + 1
            actual = timestamps[start:end + 1] - timestamps[start]
            expected = np.arange(end - start + 1) * ONE_SEC_NS
            adjustment = (expected - actual) // ONE_SEC_NS

            if adjustment[-1] != 0 or np.max(np.abs(adjustment)) > 1:
                stats["unbalanced_runs"] += 1
                continue
            if timestamps[start] % ONE_SEC_NS != 0 or not eligible[start:end + 1].all():
                stats["ineligible_payload"] += 1
                continue
            if any(np.array_equal(arrays[i], arrays[i + 1]) for i in range(start, end)):
                stats["duplicate_payload"] += 1
                continue

            seam_pass = True
            for i in np.flatnonzero(adjustment != 0) + start:
                left, middle, right = arrays[i - 1:i + 2]
                native = np.concatenate([np.abs(np.diff(x)) for x in (left, middle, right)])
                seam_limit = max(2.0, 3.0 * np.percentile(native, 95))
                seam_jump = max(abs(left[-1] - middle[0]), abs(middle[-1] - right[0]))
                if seam_jump > seam_limit:
                    seam_pass = False
                    break

            if not seam_pass:
                stats["seam_failure"] += 1
                continue

            shifts[indices[start:end + 1]] = adjustment
            stats["corrected_runs"] += 1

    df["timestamp_shift_sec"] = shifts
    df["timestamp_corrected"] = shifts != 0
    df["timestamp"] = df["timestamp_before_v6"] + pd.to_timedelta(shifts, unit="s")

    stats["forward_corrected"] = int(np.sum(shifts == 1))
    stats["backward_corrected"] = int(np.sum(shifts == -1))
    stats["corrected_fragments"] = int(np.count_nonzero(shifts))
    return df, stats



def validate_ecg1_v6():
    """Compare original and V6-corrected ECG1 fragment timing."""
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    FS = 300
    ONE_SEC_NS = 1_000_000_000
    INVALID_VALUES = [-32768, -32767, 32767]

    LOG_IDS = [
        "a8b3adc665611bc2", "686ec9ce92878c97", "ad6f518279a39c5a",
        "82bff3f6e8fc7069", "5aa90749151177f1", "e3fe57ea15b1961e",
        "2e3cbbfa81da2b0d", "b37759463818425d", "499971b13490ec82",
        "6314eafa84fb1507", "daf0dfc19f205629", "f5e47c43607f685c",
        "e4051d25e55ac40c", "ceff8e0bb04ce98b", "da5aeec4f2833115",
        "c6c81baee121e0cf", "50c9495248a74e5c", "45276f828427826a",
        "8d447311e11c053a", "44974246cfe926b5"
    ]

    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "ECG1_V6_validation"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    records, corrections, errors = [], [], []

    def union_duration(intervals):
        if not intervals:
            return 0.0
        intervals = sorted(intervals)
        start, end = intervals[0]
        total = 0
        for left, right in intervals[1:]:
            if left <= end:
                end = max(end, right)
            else:
                total += end - start
                start, end = left, right
        return (total + end - start) / ONE_SEC_NS

    def assess_timing(data, in_or, out_or):
        start_ns, end_ns = pd.Timestamp(in_or).value, pd.Timestamp(out_or).value
        surgery_sec = (end_ns - start_ns) / ONE_SEC_NS
        pairs = contiguous = overlaps = gaps = 0
        recorded_intervals, eligible_intervals, run_lengths = [], [], []

        for filename, group in data.groupby("filename", sort=False):
            ts = group["timestamp"].astype("datetime64[ns, UTC]").astype("int64").to_numpy()
            delta = np.diff(ts)
            native = group["native_fragment"].to_numpy(dtype=bool)
            eligible = group["eligible_fragment"].to_numpy(dtype=bool)

            inside = (ts >= start_ns) & (ts + ONE_SEC_NS <= end_ns)
            valid_pairs = inside[:-1] & inside[1:] & native[:-1] & native[1:]

            pairs += int(valid_pairs.sum())
            contiguous += int((valid_pairs & (delta == ONE_SEC_NS)).sum())
            overlaps += int((valid_pairs & (delta < ONE_SEC_NS)).sum())
            gaps += int((valid_pairs & (delta > ONE_SEC_NS)).sum())

            for t, is_native, is_eligible in zip(ts, native, eligible):
                left, right = max(t, start_ns), min(t + ONE_SEC_NS, end_ns)
                if is_native and right > left:
                    recorded_intervals.append((left, right))
                    if is_eligible:
                        eligible_intervals.append((left, right))

            usable = inside & eligible
            links = usable[:-1] & usable[1:] & (delta == ONE_SEC_NS)
            run_starts = np.r_[0, np.flatnonzero(~links) + 1]
            lengths = np.diff(np.r_[run_starts, len(group)])
            run_lengths.extend(lengths[usable[run_starts]])

        recorded_sec = union_duration(recorded_intervals)
        eligible_sec = union_duration(eligible_intervals)

        return {
            "fragment_pairs": pairs,
            "contiguous_pct": 100 * contiguous / pairs if pairs else np.nan,
            "overlap_pct": 100 * overlaps / pairs if pairs else np.nan,
            "gap_pct": 100 * gaps / pairs if pairs else np.nan,
            "recorded_sec": recorded_sec,
            "recorded_coverage_pct": 100 * recorded_sec / surgery_sec,
            "eligible_sec": eligible_sec,
            "eligible_coverage_pct": 100 * eligible_sec / surgery_sec,
            "continuous_runs": len(run_lengths),
            "runs_ge_10sec": int(np.sum(np.asarray(run_lengths) >= 10)),
            "longest_run_sec": max(run_lengths, default=0)
        }

    for log_id in tqdm(LOG_IDS, desc="ECG1 V6 validation", unit="procedure"):
        try:
            files = df_aligned.loc[df_aligned["LOG_ID"].eq(log_id)]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()
            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = boundaries["IN_OR_UTC"], boundaries["OUT_OR_UTC"]

            segments = []
            for row in files.itertuples(index=False):
                for seg in decode_waveform_file(row.filepath):
                    if seg["channel"] == "ECG1":
                        segments.append({
                            **seg, "filename": str(row.filepath),
                            "timestamp": seg["timestamp_utc"]
                        })

            if not segments:
                raise ValueError("ECG1 not available")

            original = pd.DataFrame(segments)
            original["timestamp"] = pd.to_datetime(original["timestamp"], utc=True)

            original["native_fragment"] = [
                fs == FS and len(raw) == FS
                for fs, raw in zip(original["sample_rate_hz"], original["raw_values"])
            ]

            original["eligible_fragment"] = [
                native and np.isfinite(raw).all()
                and np.ptp(np.asarray(raw, dtype=float)) > 0
                and not np.isin(raw, INVALID_VALUES).any()
                for native, raw in zip(original["native_fragment"], original["raw_values"])
            ]

            corrected, stats = correct_ecg1_fragment_timestamps_v6(original)

            payload_match = len(original) == len(corrected) and all(
                np.array_equal(a, b, equal_nan=True)
                for a, b in zip(original["raw_values"], corrected["raw_values"])
            )

            if not payload_match:
                raise ValueError("Waveform payload changed during timestamp correction")

            corrections.append({"LOG_ID": log_id, **stats, "payload_match": payload_match})

            for method, data in [
                ("V4_timestamp_aligned", original),
                ("V6_bidirectional_corrected", corrected)
            ]:
                records.append({
                    "LOG_ID": log_id, "method": method,
                    **assess_timing(data, in_or, out_or)
                })

        except Exception as e:
            errors.append({"LOG_ID": log_id, "error": str(e)})

    df_results = pd.DataFrame(records)
    df_corrections = pd.DataFrame(corrections)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "error"])

    if not df_results.empty:
        print("\nECG1 V6 timestamp correction summary:")
        print(df_corrections.set_index("LOG_ID").T.to_string())

        print("\nECG1 individual reconstruction comparison:")
        print(df_results.round(3).to_string(index=False))

        summary = df_results.groupby("method").median(numeric_only=True).T

        print("\nMedian ECG1 reconstruction comparison:")
        print(summary.round(3).to_string())

        summary.to_csv(OUTPUT_DIR / "ECG1_V6_summary.csv")

    print(f"\nCompleted: {len(df_corrections)}/{len(LOG_IDS)}")
    print(f"Errors: {len(df_errors)}")

    if not df_errors.empty:
        print(df_errors.to_string(index=False))

    df_results.to_csv(OUTPUT_DIR / "ECG1_V6_comparison.csv", index=False)
    df_corrections.to_csv(OUTPUT_DIR / "ECG1_V6_corrections.csv", index=False)
    df_errors.to_csv(OUTPUT_DIR / "ECG1_V6_errors.csv", index=False)

    print(f"\nOutput: {OUTPUT_DIR}")
    return df_results




def assess_ecg_fragment(raw_values, sample_rate_hz, channel):
    """Initial fragment-level ECG signal quality assessment."""
    EXPECTED_FS = {"ECG1": 300, "GE_ECG": 180}
    INVALID_VALUES = [-32768, -32767, 32767]
    SATURATION_VALUES = {"ECG1": [-32768, 32767], "GE_ECG": [-2048, 2047]}

    MAX_SATURATION_FRACTION = 0.05
    MAX_NYQUIST_POWER = 0.50
    MAX_HIGH_FREQ_POWER = 0.65
    HIGH_FREQ_HZ = 45

    raw = np.asarray(raw_values, dtype=float)
    fs = EXPECTED_FS.get(channel)

    result = {
        "SQA_pass": False, "reason": None,
        "amplitude_range": np.nan,
        "saturation_pct": np.nan,
        "nyquist_power_pct": np.nan,
        "high_freq_power_pct": np.nan
    }

    def reject(reason):
        return {**result, "reason": reason}

    if fs is None or sample_rate_hz != fs:
        return reject("Invalid_sampling_rate")
    if len(raw) != fs:
        return reject("Non_native_fragment")
    if not np.isfinite(raw).all():
        return reject("Nonfinite_samples")
    if np.isin(raw, INVALID_VALUES).any():
        return reject("Digital_sentinel")

    result["amplitude_range"] = np.ptp(raw)
    if result["amplitude_range"] == 0:
        return reject("Flatline")

    saturation = np.mean(np.isin(raw, SATURATION_VALUES[channel]))
    result["saturation_pct"] = 100 * saturation
    if saturation >= MAX_SATURATION_FRACTION:
        return reject("Suspected_saturation")

    signal = raw - np.mean(raw)
    frequencies = np.fft.rfftfreq(len(signal), d=1 / fs)
    power = np.abs(np.fft.rfft(signal)) ** 2

    # Correct one-sided spectral power weighting
    power[1:-1] *= 2
    total_power = power.sum()

    if total_power <= 0:
        return reject("Flatline")

    nyquist_power = power[-1] / total_power
    high_freq_power = power[frequencies >= HIGH_FREQ_HZ].sum() / total_power

    result["nyquist_power_pct"] = 100 * nyquist_power
    result["high_freq_power_pct"] = 100 * high_freq_power

    if nyquist_power >= MAX_NYQUIST_POWER:
        return reject("Alternating_sample_artifact")
    if high_freq_power >= MAX_HIGH_FREQ_POWER:
        return reject("High_frequency_noise")

    return {**result, "SQA_pass": True, "reason": "Pass"}



def validate_ecg_sqa():
    """Evaluate initial ECG fragment quality assessment."""
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    LOG_IDS = {
        "ECG1": [
            "a8b3adc665611bc2", "686ec9ce92878c97", "ad6f518279a39c5a",
            "82bff3f6e8fc7069", "e3fe57ea15b1961e", "c6c81baee121e0cf"
        ],
        "GE_ECG": [
            "55761b77e45ad15e", "debe08e49d53756d", "51277bef8f7804f0",
            "fdc1f5df4be97b05", "40eaa8a6fc2033b2", "1ec3d5c5c0f24f92"
        ]
    }

    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / "ECG_SQA_validation"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    records, errors, examples = [], [], {}
    tasks = [(channel, log_id) for channel, ids in LOG_IDS.items() for log_id in ids]

    def unique_duration(intervals):
        if not intervals:
            return 0.0
        intervals = sorted(intervals)
        start, end = intervals[0]
        total = 0.0
        for left, right in intervals[1:]:
            if left <= end:
                end = max(end, right)
            else:
                total += end - start
                start, end = left, right
        return total + end - start

    for channel, log_id in tqdm(tasks, desc="ECG SQA validation", unit="procedure"):
        try:
            files = df_aligned.loc[df_aligned["LOG_ID"].eq(log_id)]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()
            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = boundaries["IN_OR_UTC"], boundaries["OUT_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            segments = []
            for row in files.itertuples(index=False):
                for seg in decode_waveform_file(row.filepath):
                    if seg["channel"] == channel:
                        segments.append({
                            **seg, "filename": str(row.filepath),
                            "timestamp": seg["timestamp_utc"]
                        })

            if not segments:
                raise ValueError(f"{channel} not available")

            df = pd.DataFrame(segments)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

            if channel == "ECG1":
                df, correction_stats = correct_ecg1_fragment_timestamps_v6(df)

            reasons = Counter()
            recorded_intervals, accepted_intervals = [], []
            accepted_fragments = total_fragments = 0

            for row in df.itertuples(index=False):
                fs = row.sample_rate_hz
                raw = np.asarray(row.raw_values)

                if not np.isfinite(fs) or fs <= 0:
                    continue

                start = (row.timestamp - in_or).total_seconds()
                end = start + len(raw) / fs
                left, right = max(0.0, start), min(surgery_sec, end)

                if right <= left:
                    continue

                total_fragments += 1
                recorded_intervals.append((left, right))

                result = assess_ecg_fragment(raw, fs, channel)
                reasons[result["reason"]] += 1

                if result["SQA_pass"]:
                    accepted_fragments += 1
                    accepted_intervals.append((left, right))

                key = (channel, result["reason"])
                if key not in examples:
                    examples[key] = (log_id, fs, raw.copy())

            recorded_sec = unique_duration(recorded_intervals)
            accepted_sec = unique_duration(accepted_intervals)

            record = {
                "LOG_ID": log_id, "channel": channel,
                "surgery_minutes": surgery_sec / 60,
                "total_fragments": total_fragments,
                "accepted_fragments": accepted_fragments,
                "rejected_fragments": total_fragments - accepted_fragments,
                "fragment_pass_pct": 100 * accepted_fragments / total_fragments if total_fragments else 0,
                "recorded_sec": recorded_sec,
                "accepted_sec": accepted_sec,
                "recorded_coverage_pct": 100 * recorded_sec / surgery_sec,
                "SQA_coverage_pct": 100 * accepted_sec / surgery_sec,
                "SQA_pass": accepted_sec > 0
            }
            record.update({f"reason_{k}": v for k, v in reasons.items()})
            records.append(record)

        except Exception as e:
            errors.append({"LOG_ID": log_id, "channel": channel, "error": str(e)})

    df_results = pd.DataFrame(records)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "channel", "error"])

    if df_results.empty:
        print(df_errors.to_string(index=False))
        return df_results

    reason_cols = [c for c in df_results if c.startswith("reason_")]
    df_results[reason_cols] = df_results[reason_cols].fillna(0).astype(int)

    columns = [
        "LOG_ID", "channel", "recorded_coverage_pct", "SQA_coverage_pct",
        "total_fragments", "accepted_fragments", "rejected_fragments",
        "fragment_pass_pct", "SQA_pass"
    ]

    print("\nIndividual ECG SQA results:")
    print(df_results[columns].round(3).to_string(index=False))

    print("\nECG fragment rejection summary:")
    print(df_results.groupby("channel")[reason_cols].sum().T.to_string())

    print("\nMedian ECG coverage:")
    print(df_results.groupby("channel")[
        ["recorded_coverage_pct", "SQA_coverage_pct", "fragment_pass_pct"]
    ].median().round(3).to_string())

    print("\nECG SQA status:")
    print(pd.crosstab(df_results["channel"], df_results["SQA_pass"]))

    df_results.to_csv(OUTPUT_DIR / "ECG_SQA_results.csv", index=False)
    df_errors.to_csv(OUTPUT_DIR / "ECG_SQA_errors.csv", index=False)

    # Export representative accepted and rejected fragments
    if examples:
        fig, axes = plt.subplots(len(examples), 1, figsize=(12, 2.5 * len(examples)))
        for ax, ((channel, reason), (log_id, fs, raw)) in zip(np.atleast_1d(axes), examples.items()):
            ax.plot(np.arange(len(raw)) / fs, raw, linewidth=0.8)
            ax.set_title(f"{channel} | {reason} | {log_id}")
            ax.set_ylabel("Digital samples")
            ax.set_xlabel("Elapsed time (s)")
            ax.grid(alpha=0.2)

        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "ECG_SQA_examples.png", dpi=150)
        plt.close(fig)

    print(f"\nCompleted: {len(df_results)}/{len(tasks)}")
    print(f"Errors: {len(df_errors)}")
    print(f"Output: {OUTPUT_DIR}")
    return df_results


def detect_ecg_rpeaks(signal, fs):
    """Experimental QRS detection using bandpass filtering and adaptive thresholds."""
    from scipy.signal import butter, sosfiltfilt, find_peaks

    signal = np.asarray(signal, dtype=float)

    if len(signal) < fs or not np.isfinite(signal).all() or np.ptp(signal) == 0:
        return np.array([], dtype=int)

    sos = butter(3, [5, 25], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, signal)

    # QRS energy envelope
    width = max(1, int(0.08 * fs))
    energy = np.convolve(filtered ** 2, np.ones(width) / width, mode="same")

    # Adaptive detection in local 10-second windows
    window = int(10 * fs)
    context = int(0.35 * fs)
    candidates = []

    for start in range(0, len(signal), window):
        end = min(start + window, len(signal))
        left, right = max(0, start - context), min(len(signal), end + context)
        local = energy[left:right]

        median = np.median(local)
        mad = np.median(np.abs(local - median))
        p95 = np.percentile(local, 95)

        if p95 <= 0:
            continue

        height = max(median + 3 * mad, 0.12 * p95)
        prominence = max(3 * mad, 0.08 * p95)

        peaks, _ = find_peaks(local, height=height, prominence=prominence, distance=int(0.25 * fs))
        peaks = peaks + left
        candidates.extend(peaks[(peaks >= start) & (peaks < end)])

    # Refine QRS candidates using the filtered signal
    radius = int(0.08 * fs)
    edge = int(0.10 * fs)
    rpeaks = []

    for peak in sorted(candidates):
        left, right = max(0, peak - radius), min(len(signal), peak + radius + 1)
        refined = left + np.argmax(np.abs(filtered[left:right]))

        if refined < edge or refined >= len(signal) - edge:
            continue

        if rpeaks and refined - rpeaks[-1] < int(0.25 * fs):
            if abs(filtered[refined]) > abs(filtered[rpeaks[-1]]):
                rpeaks[-1] = refined
        else:
            rpeaks.append(refined)

    return np.asarray(rpeaks, dtype=int)



def validate_ecg_rr_intervals(rpeaks, fs):
    """Assess candidate RR intervals within one continuous ECG block."""
    RR_MIN_SEC = 0.30
    RR_MAX_SEC = 2.00
    MAX_RELATIVE_CHANGE = 0.30

    rpeaks = np.asarray(rpeaks, dtype=int)
    rr = np.diff(rpeaks) / fs

    df = pd.DataFrame({
        "start_sample": rpeaks[:-1],
        "end_sample": rpeaks[1:],
        "RR_sec": rr
    })

    df["HR_bpm"] = np.divide(60, rr, out=np.full(len(rr), np.nan), where=rr > 0)
    df["RR_valid"] = df["RR_sec"].between(RR_MIN_SEC, RR_MAX_SEC)
    df["RR_local_median"] = df["RR_sec"].where(df["RR_valid"]).rolling(5, center=True, min_periods=3).median()
    df["RR_relative_change"] = abs(df["RR_sec"] - df["RR_local_median"]) / df["RR_local_median"]
    df["RR_suspect"] = df["RR_valid"] & df["RR_relative_change"].gt(MAX_RELATIVE_CHANGE)

    df["reason"] = np.select(
        [df["RR_sec"] < RR_MIN_SEC, df["RR_sec"] > RR_MAX_SEC, df["RR_suspect"]],
        ["RR_too_short", "RR_too_long", "Local_RR_deviation"],
        default="Pass"
    )

    return df



def validate_ecg_rpeaks(log_ids=None, output_dir=None):
    """Validate ECG R-peak detection and RR intervals."""
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    LOG_IDS = {
        "ECG1": [
            "a8b3adc665611bc2", "686ec9ce92878c97", "ad6f518279a39c5a",
            "82bff3f6e8fc7069", "e3fe57ea15b1961e", "c6c81baee121e0cf"
        ],
        "GE_ECG": [
            "55761b77e45ad15e", "debe08e49d53756d", "51277bef8f7804f0",
            "fdc1f5df4be97b05", "40eaa8a6fc2033b2", "1ec3d5c5c0f24f92"
        ]
    }


    if log_ids is not None:
        LOG_IDS = log_ids

    SAMPLING_RATES = {"ECG1": 300, "GE_ECG": 180}
    ONE_SEC_NS = 1_000_000_000

    OUTPUT_DIR = (
        Path(output_dir)
        if output_dir is not None
        else Path(WAVEFORM_VALIDATION_DIR_M) / "ECG_Rpeak_validation"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    records, rr_records, errors = [], [], []
    tasks = [(channel, log_id) for channel, ids in LOG_IDS.items() for log_id in ids]

    def reconstruct_blocks(df, fs, in_or, out_or):
        """Keep only uninterrupted, non-overlapping SQA-passing fragments."""
        df = df.reset_index(drop=True)
        ts = df["timestamp"].astype("datetime64[ns, UTC]").astype("int64").to_numpy()

        native = np.array([
            rate == fs and len(raw) == fs
            for rate, raw in zip(df["sample_rate_hz"], df["raw_values"])
        ])

        inside = (ts >= pd.Timestamp(in_or).value) & (ts + ONE_SEC_NS <= pd.Timestamp(out_or).value)
        indices = np.flatnonzero(native & inside)

        # Exclude unresolved overlapping native fragments
        order = indices[np.argsort(ts[indices], kind="stable")]
        overlap = np.diff(ts[order]) < ONE_SEC_NS
        ambiguous = set(order[:-1][overlap]) | set(order[1:][overlap])

        for filename, group in df.groupby("filename", sort=False):
            parts, block_start, previous_end = [], None, None

            for row in group.itertuples():
                idx = row.Index
                timestamp = ts[idx]

                accepted = (
                    native[idx] and inside[idx] and idx not in ambiguous
                    and assess_ecg_fragment(row.raw_values, fs, row.channel)["SQA_pass"]
                )

                if parts and (not accepted or timestamp != previous_end):
                    yield block_start, np.concatenate(parts)
                    parts, block_start, previous_end = [], None, None

                if not accepted:
                    continue

                if block_start is None:
                    block_start = row.timestamp

                parts.append(np.asarray(row.raw_values, dtype=float))
                previous_end = timestamp + ONE_SEC_NS

            if parts:
                yield block_start, np.concatenate(parts)

    for channel, log_id in tqdm(tasks, desc="ECG R-peak validation", unit="procedure"):
        try:
            fs = SAMPLING_RATES[channel]
            files = df_aligned.loc[df_aligned["LOG_ID"].eq(log_id)]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()
            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = boundaries["IN_OR_UTC"], boundaries["OUT_OR_UTC"]
            surgery_sec = boundaries["surgery_sec"]

            segments = []
            for row in files.itertuples(index=False):
                for seg in decode_waveform_file(row.filepath):
                    if seg["channel"] == channel:
                        segments.append({
                            **seg, "filename": str(row.filepath),
                            "timestamp": seg["timestamp_utc"]
                        })

            if not segments:
                raise ValueError(f"{channel} not available")

            df = pd.DataFrame(segments)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

            if channel == "ECG1":
                df, _ = correct_ecg1_fragment_timestamps_v6(df)

            n_blocks = n_rpeaks = n_rr = n_valid = n_suspect = 0
            signal_sec = valid_rr_sec = 0.0
            local_rr, examples = [], []

            for block_id, (start, signal) in enumerate(reconstruct_blocks(df, fs, in_or, out_or)):
                peaks = detect_ecg_rpeaks(signal, fs)
                rr = validate_ecg_rr_intervals(peaks, fs)

                n_blocks += 1
                n_rpeaks += len(peaks)
                n_rr += len(rr)
                n_valid += int(rr["RR_valid"].sum())
                n_suspect += int(rr["RR_suspect"].sum())

                signal_sec += len(signal) / fs
                valid_rr_sec += rr.loc[rr["RR_valid"], "RR_sec"].sum()

                if not rr.empty:
                    rr.insert(0, "LOG_ID", log_id)
                    rr.insert(1, "channel", channel)
                    rr.insert(2, "block_id", block_id)
                    rr["timestamp"] = start + pd.to_timedelta(rr["start_sample"] / fs, unit="s")
                    local_rr.append(rr)

                # Preserve a first example and a longer example
                n = min(len(signal), 10 * fs)
                example = (start, signal[:n].copy(), peaks[peaks < n])

                if not examples:
                    examples.append(example)
                elif len(examples) == 1 and n > len(examples[0][1]):
                    examples.append(example)
                elif len(examples) == 2 and n > len(examples[1][1]):
                    examples[1] = example

            rr_records.extend(local_rr)

            records.append({
                "LOG_ID": log_id, "channel": channel,
                "surgery_minutes": surgery_sec / 60,
                "SQA_signal_coverage_pct": 100 * signal_sec / surgery_sec,
                "blocks": n_blocks, "SQA_signal_sec": signal_sec,
                "R_peaks": n_rpeaks, "RR_intervals": n_rr,
                "valid_RR": n_valid, "suspect_RR": n_suspect,
                "rejected_RR": n_rr - n_valid,
                "RR_pass_pct": 100 * n_valid / n_rr if n_rr else np.nan,
                "valid_RR_sec": valid_rr_sec,
                "RR_coverage_pct": 100 * valid_rr_sec / surgery_sec,
                "RR_available": n_valid > 0
            })

            if examples:
                fig, axes = plt.subplots(len(examples), 1, figsize=(14, 3 * len(examples)))

                for ax, (start, signal, peaks) in zip(np.atleast_1d(axes), examples):
                    time = np.arange(len(signal)) / fs
                    ax.plot(time, signal, color="tab:blue", linewidth=0.9)
                    ax.scatter(peaks / fs, signal[peaks], color="red", s=18, label="Detected QRS")
                    ax.set_title(f"{channel} | {log_id} | {start} | Peaks: {len(peaks)}")
                    ax.set_xlabel("Elapsed time (s)")
                    ax.set_ylabel("Digital samples")
                    ax.grid(alpha=0.2)
                    ax.legend()

                fig.tight_layout()
                fig.savefig(OUTPUT_DIR / f"{log_id}_{channel}_Rpeaks.png", dpi=150)
                plt.close(fig)

        except Exception as e:
            errors.append({"LOG_ID": log_id, "channel": channel, "error": str(e)})

    df_results = pd.DataFrame(records)
    df_rr = pd.concat(rr_records, ignore_index=True) if rr_records else pd.DataFrame()
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "channel", "error"])

    if not df_results.empty:
        print("\nIndividual ECG R-peak and RR validation:")
        print(df_results.round(3).to_string(index=False))

        print("\nAggregate ECG comparison:")
        print(df_results.groupby("channel")[
            ["blocks", "SQA_signal_sec", "R_peaks", "RR_intervals",
             "valid_RR", "suspect_RR", "rejected_RR", "valid_RR_sec"]
        ].sum().T.to_string())

        print("\nMedian RR coverage:")
        print(df_results.groupby("channel")["RR_coverage_pct"].median().round(3).to_string())

    if not df_rr.empty:
        print("\nRR interval classification:")
        print(pd.crosstab(df_rr["channel"], df_rr["reason"]).to_string())

    df_results.to_csv(OUTPUT_DIR / "ECG_Rpeak_summary.csv", index=False)
    df_rr.to_csv(OUTPUT_DIR / "ECG_RR_intervals.csv", index=False)
    df_errors.to_csv(OUTPUT_DIR / "ECG_Rpeak_errors.csv", index=False)

    print(f"\nCompleted: {len(df_results)}/{len(tasks)}")
    print(f"Errors: {len(df_errors)}")
    print(f"Output: {OUTPUT_DIR}")

    return df_results



def compute_ecg_features(df_rr, surgery_minutes):
    """Compute ECG predictors from validated RR intervals."""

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

    TACHY_THRESHOLD = 100
    BRADY_THRESHOLD = 50
    PREMATURE_RR_RATIO = 0.80

    features = dict.fromkeys(ECG_FEATURES, np.nan)

    metadata = {
        "ECG_valid_RR": 0,
        "ECG_clean_RR": 0,
        "ECG_suspect_RR": 0,
        "ECG_valid_RR_sec": 0.0,
        "ECG_clean_RR_sec": 0.0,
        "ECG_HRV_pairs": 0,
        "ECG_premature_candidates": 0,
        "ECG_premature_evaluable_RR": 0
    }

    if df_rr.empty:
        return {**features, **metadata}

    if not np.isfinite(surgery_minutes) or surgery_minutes <= 0:
        raise ValueError("Invalid surgery duration")

    df_rr = df_rr.sort_values(
        ["block_id", "start_sample"]
    ).reset_index(drop=True)

    # 1. Separate valid and clean RR intervals
    valid = df_rr["RR_valid"] & df_rr["RR_sec"].gt(0)

    clean = (
        valid
        & df_rr["reason"].eq("Pass")
    )

    suspect = valid & df_rr["RR_suspect"]

    rr_valid = df_rr.loc[valid, "RR_sec"].to_numpy()
    rr_clean = df_rr.loc[clean, "RR_sec"].to_numpy()

    metadata.update({
        "ECG_valid_RR": int(valid.sum()),
        "ECG_clean_RR": int(clean.sum()),
        "ECG_suspect_RR": int(suspect.sum()),
        "ECG_valid_RR_sec": rr_valid.sum(),
        "ECG_clean_RR_sec": rr_clean.sum()
    })

    ################################
    # 2. Heart rate burden
    ################################

    if len(rr_valid) > 0:

        hr = 60.0 / rr_valid

        tachy_dur = rr_valid[hr > TACHY_THRESHOLD].sum() / 60
        brady_dur = rr_valid[hr < BRADY_THRESHOLD].sum() / 60

        features.update({
            "tachy_dur": tachy_dur,
            "brady_dur": brady_dur,
            "TWA_tachy": tachy_dur / surgery_minutes,
            "TWA_brady": brady_dur / surgery_minutes
        })

    ################################
    # 3. SDNN
    ################################

    if len(rr_clean) >= 2:

        rr_ms = rr_clean * 1000

        features["SDNN"] = np.std(rr_ms, ddof=1)

    ################################
    # 4. RMSSD and pNN50
    ################################

    consecutive = (
        clean
        & clean.shift(1, fill_value=False)
        & df_rr["block_id"].eq(df_rr["block_id"].shift())
        & df_rr["start_sample"].eq(df_rr["end_sample"].shift())
    )

    diff_rr = (
        df_rr["RR_sec"].diff() * 1000
    ).loc[consecutive].to_numpy()

    metadata["ECG_HRV_pairs"] = len(diff_rr)

    if len(diff_rr) > 0:

        features["RMSSD"] = np.sqrt(
            np.mean(diff_rr ** 2)
        )

        # Exclude exactly 50-ms differences despite floating-point errors
        features["pNN50"] = (
            np.mean(np.round(np.abs(diff_rr), 9) > 50.0) * 100
        )

    ################################
    # 5. Estimated premature beat density
    ################################

    evaluable = (
        valid
        & df_rr["RR_local_median"].notna()
        & df_rr["RR_local_median"].gt(0)
    )

    premature = (
        evaluable
        & (
            df_rr["RR_sec"]
            < PREMATURE_RR_RATIO * df_rr["RR_local_median"]
        )
    )

    metadata["ECG_premature_candidates"] = int(premature.sum())
    metadata["ECG_premature_evaluable_RR"] = int(evaluable.sum())

    if evaluable.sum() > 0:

        features["ectopic_density"] = (
            premature.sum() / evaluable.sum() * 1000
        )

    return {**features, **metadata}



def validate_ecg_features():
    """Validate ECG predictors using previously exported RR intervals."""

    OUTPUT_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ECG_feature_validation"
    )

    RPEAK_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ECG_Rpeak_validation"
    )

    SQA_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "ECG_SQA_validation"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ################################
    # 1. Load existing validation results
    ################################

    df_summary = pd.read_csv(
        RPEAK_DIR / "ECG_Rpeak_summary.csv",
        dtype={"LOG_ID": str}
    )

    df_rr = pd.read_csv(
        RPEAK_DIR / "ECG_RR_intervals.csv",
        dtype={"LOG_ID": str}
    )

    df_sqa = pd.read_csv(
        SQA_DIR / "ECG_SQA_results.csv",
        dtype={"LOG_ID": str}
    )

    df_summary = df_summary.merge(
        df_sqa[[
            "LOG_ID",
            "channel",
            "surgery_minutes",
            "recorded_coverage_pct",
            "SQA_coverage_pct"
        ]],
        on=["LOG_ID", "channel"],
        how="left",
        validate="one_to_one"
    )

    if df_summary["surgery_minutes"].isna().any():
        raise ValueError("Missing surgery duration")

    if df_summary["LOG_ID"].duplicated().any():
        raise ValueError(
            "Multiple ECG channels per LOG_ID; channel selection required"
        )

    ################################
    # 2. Compute individual ECG predictors
    ################################

    records = []

    for row in tqdm(
        df_summary.itertuples(index=False),
        total=len(df_summary),
        desc="ECG feature validation",
        unit="procedure"
    ):

        rr = df_rr.loc[
            df_rr["LOG_ID"].eq(row.LOG_ID)
            & df_rr["channel"].eq(row.channel)
        ].copy()

        features = compute_ecg_features(
            rr,
            row.surgery_minutes
        )

        # Verify consistency with previous RR validation
        if features["ECG_valid_RR"] != row.valid_RR:
            raise ValueError(
                f"RR count mismatch: {row.LOG_ID}"
            )

        if not np.isclose(
            features["ECG_valid_RR_sec"],
            row.valid_RR_sec
        ):
            raise ValueError(
                f"RR duration mismatch: {row.LOG_ID}"
            )

        records.append({
            **row._asdict(),
            "ECG_selected_channel": (
                row.channel
                if features["ECG_valid_RR"] > 0
                else None
            ),
            **features
        })

    df_features = pd.DataFrame(records)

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

    df_features["ECG_available_features"] = (
        df_features[ECG_FEATURES].notna().sum(axis=1)
    )

    ################################
    # 3. Validation summary
    ################################

    print("\nIndividual ECG features:")

    columns = [
        "LOG_ID",
        "channel",
        "RR_coverage_pct",
        "ECG_clean_RR",
        "ECG_HRV_pairs"
    ] + ECG_FEATURES

    print(
        df_features[columns]
        .round(3)
        .to_string(index=False)
    )

    print("\nECG feature availability:")
    print(df_features[ECG_FEATURES].notna().sum())

    print("\nAvailable predictors per LOG_ID:")
    print(
        df_features["ECG_available_features"]
        .value_counts()
        .sort_index()
    )

    print("\nFeature availability by channel:")
    print(pd.crosstab(
        df_features["channel"],
        df_features["ECG_available_features"]
    ))

    ################################
    # 4. Export
    ################################

    OUTPUT_CSV = OUTPUT_DIR / "ECG_features_test.csv"

    df_features.to_csv(OUTPUT_CSV, index=False)

    print(f"\nCompleted: {len(df_features)}/{len(df_summary)}")
    print(f"Exported: {OUTPUT_CSV}")

    return df_features



def validate_ecg_random(sample_size=20, random_seed=42):
    """Stratified random ECG feature and channel selection validation."""

    BASE_DIR = Path(WAVEFORM_VALIDATION_DIR_M)

    if sample_size <= 0 or sample_size % 4 != 0:
        raise ValueError(
            "sample_size must be a positive multiple of 4"
        )

    OUTPUT_DIR = (BASE_DIR / f"ECG_random_validation_{sample_size}" )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    SAMPLE_GROUPS = {
        "ECG1_only": sample_size // 4,
        "GE_ECG_only": sample_size // 4,
        "Both_available": sample_size // 2
    }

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

    ################################
    # 1. Load ECG channel availability
    ################################

    df_registry = pd.read_csv(BASE_DIR / "ECG_channel_availability" / "ECG_channel_availability.csv",
        dtype={"LOG_ID": str}
    )

    if df_registry["LOG_ID"].duplicated().any():
        raise ValueError("Duplicated LOG_IDs in ECG registry")

    ################################
    # 2. Exclude previous validation cases
    ################################

    df_previous = pd.read_csv(BASE_DIR / "ECG_Rpeak_validation" / "ECG_Rpeak_summary.csv",
                              dtype={"LOG_ID": str})

    df_registry = df_registry.loc[~df_registry["LOG_ID"].isin(df_previous["LOG_ID"])].sort_values("LOG_ID")

    ################################
    # 3. Stratified random selection
    ################################

    selected = []

    for status, n in SAMPLE_GROUPS.items():
        candidates = df_registry.loc[df_registry["ECG_availability_status"].eq(status)]

        if len(candidates) < n:
            raise ValueError(f"Insufficient candidates: {status}")

        selected.append(candidates.sample(n=n, random_state=random_seed))

    df_selected = pd.concat(selected, ignore_index=True)

    df_selected.to_csv(OUTPUT_DIR / "ECG_selected_LOG_IDs.csv", index=False)

    print("\nSelected ECG groups:")
    print(df_selected["ECG_availability_status"].value_counts())

    ################################
    # 4. Prepare channel-specific tasks
    ################################

    LOG_IDS = {
        "ECG1": df_selected.loc[
            df_selected["ECG_availability_status"].isin(
                ["ECG1_only", "Both_available"]
            ),
            "LOG_ID"
        ].tolist(),

        "GE_ECG": df_selected.loc[
            df_selected["ECG_availability_status"].isin(
                ["GE_ECG_only", "Both_available"]
            ),
            "LOG_ID"
        ].tolist()
    }

    total_tasks = sum(map(len, LOG_IDS.values()))

    print(f"\nTotal LOG_IDs: {len(df_selected)}")
    print(f"ECG1 evaluations: {len(LOG_IDS['ECG1'])}")
    print(f"GE_ECG evaluations: {len(LOG_IDS['GE_ECG'])}")
    print(f"Total channel evaluations: {total_tasks}")

    ################################
    # 5. R-peak and RR validation
    ################################
    df_summary = validate_ecg_rpeaks(log_ids=LOG_IDS, output_dir=OUTPUT_DIR)

    try:
        df_rr = pd.read_csv(
            OUTPUT_DIR / "ECG_RR_intervals.csv",
            dtype={"LOG_ID": str}
        )
    except pd.errors.EmptyDataError:
        df_rr = pd.DataFrame(columns=["LOG_ID", "channel"])

    df_errors = pd.read_csv(OUTPUT_DIR / "ECG_Rpeak_errors.csv", dtype={"LOG_ID": str})

    ################################
    # 6. Compute channel-specific features
    ################################
    channel_records = []

    for row in df_summary.itertuples(index=False):
        rr = df_rr.loc[
            df_rr["LOG_ID"].eq(row.LOG_ID)
            & df_rr["channel"].eq(row.channel)
        ].copy()

        features = compute_ecg_features(rr, row.surgery_minutes)

        if features["ECG_valid_RR"] != row.valid_RR:
            raise ValueError(f"RR count mismatch: {row.LOG_ID}")

        if not np.isclose(
            features["ECG_valid_RR_sec"],
            row.valid_RR_sec
        ):
            raise ValueError(f"RR duration mismatch: {row.LOG_ID}")

        channel_records.append({
            **row._asdict(),
            **features
        })

    df_channels = pd.DataFrame(channel_records)

    if df_channels.empty:
        raise ValueError("No completed ECG channel evaluations")

    df_channels["ECG_available_features"] = (df_channels[ECG_FEATURES].notna().sum(axis=1))

    df_channels["ECG_clean_RR_coverage_pct"] = (
        df_channels["ECG_clean_RR_sec"]
        / (df_channels["surgery_minutes"] * 60)
        * 100
    )

    df_channels["ECG_suspect_RR_pct"] = (
        df_channels["ECG_suspect_RR"]
        / df_channels["ECG_valid_RR"].replace(0, np.nan)
        * 100
    )

    df_channels.to_csv(OUTPUT_DIR / "ECG_channel_features.csv", index=False)

    ################################
    # 7. Select one ECG channel per LOG_ID
    ################################

    final_records = []

    for row in df_selected.itertuples(index=False):

        log_id = row.LOG_ID

        channels = df_channels.loc[
            df_channels["LOG_ID"].eq(log_id)
        ].copy()

        expected = (
            2 if row.ECG_availability_status == "Both_available"
            else 1
        )

        valid = channels.loc[channels["ECG_valid_RR"].gt(0)].copy()

        result = {
            "LOG_ID": log_id,
            "ECG_availability_status": row.ECG_availability_status,
            "ECG_selected_channel": None,
            "ECG_selection_status": "Neither_pass",
            "ECG_available_features": 0,
            **dict.fromkeys(ECG_FEATURES, np.nan)
        }

        # Do not silently interpret processing errors as SQA failures
        if (len(channels) != expected or df_errors["LOG_ID"].eq(log_id).any()):
            result["ECG_selection_status"] = "Incomplete_evaluation"

        elif len(valid) > 0:

            if expected == 2 and len(valid) == 2:
                status = "Both_pass"

            elif valid.iloc[0]["channel"] == "ECG1":
                status = "ECG1_only_pass"

            else:
                status = "GE_ECG_only_pass"

            # ECG1 is preferred only when all preceding criteria tie
            valid["channel_priority"] = (valid["channel"].eq("ECG1").astype(int))

            best = valid.sort_values(
                [
                    "ECG_clean_RR_sec",
                    "ECG_valid_RR_sec",
                    "ECG_suspect_RR_pct",
                    "ECG_HRV_pairs",
                    "channel_priority"
                ],
                ascending=[
                    False,
                    False,
                    True,
                    False,
                    False
                ]
            ).iloc[0]

            result.update(best.drop(labels=["channel_priority"]).to_dict())

            result["ECG_selected_channel"] = best["channel"]
            result["ECG_selection_status"] = status

        final_records.append(result)

    df_final = pd.DataFrame(final_records)

    ################################
    # 8. Export and summary
    ################################

    print("\nIndividual ECG channel comparison:")

    print(
        df_channels[[
            "LOG_ID",
            "channel",
            "RR_coverage_pct",
            "ECG_clean_RR_coverage_pct",
            "ECG_suspect_RR_pct",
            "ECG_HRV_pairs",
            "ECG_available_features"
        ]].round(3).to_string(index=False)
    )

    print("\nECG selection status:")
    print(df_final["ECG_selection_status"].value_counts())

    print("\nSelected ECG channels:")
    print(
        df_final["ECG_selected_channel"]
        .fillna("None")
        .value_counts()
    )

    print("\nFinal ECG feature availability:")
    print(df_final[ECG_FEATURES].notna().sum())

    print("\nAvailable predictors per LOG_ID:")
    print(
        df_final["ECG_available_features"]
        .value_counts()
        .sort_index()
    )

    print("\nFeature availability by selected channel:")
    print(pd.crosstab(
        df_final["ECG_selected_channel"].fillna("None"),
        df_final["ECG_available_features"]
    ))

    df_final.to_csv(OUTPUT_DIR / "ECG_features_test_final.csv", index=False)

    print(f"\nCompleted channel evaluations: {len(df_channels)}/{total_tasks}")
    print(f"Final LOG_IDs: {len(df_final)}/{len(df_selected)}")
    print(f"Processing errors: {len(df_errors)}")
    print(f"Output: {OUTPUT_DIR}")

    df_final = finalise_ecg_features(df_final)
    df_final.to_csv(OUTPUT_DIR / "ECG_features_test_eligible.csv", index=False)

    return df_final



def finalise_ecg_features(df_ecg):
    """Apply feature-specific ECG eligibility rules."""

    MIN_VALID_RR_SEC = 60.0
    MIN_CLEAN_RR = 30
    MIN_HRV_PAIRS = 30
    MIN_EVALUABLE_RR = 30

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

    HR_BURDEN_FEATURES = [
        "tachy_dur",
        "brady_dur",
        "TWA_tachy",
        "TWA_brady"
    ]

    df = df_ecg.copy()

    if df["LOG_ID"].duplicated().any():
        raise ValueError("Duplicated LOG_IDs")

    ################################
    # 1. Identify ECG limitations
    ################################

    selected = df["ECG_selected_channel"].notna()

    insufficient_rr = (
        selected
        & df["ECG_valid_RR_sec"].lt(MIN_VALID_RR_SEC)
    )

    insufficient_clean_rr = (
        selected
        & df["ECG_clean_RR"].lt(MIN_CLEAN_RR)
    )

    insufficient_hrv_pairs = (
        selected
        & df["ECG_HRV_pairs"].lt(MIN_HRV_PAIRS)
    )

    insufficient_local_rr = (
        selected
        & df["ECG_premature_evaluable_RR"].lt(
            MIN_EVALUABLE_RR
        )
    )

    # Conservative GE_ECG eligibility policy for MOVER
    # based on the systematic recording gaps observed
    # during the 100-LOG_ID validation.
    ge_fragmented = (
        df["ECG_selected_channel"].eq("GE_ECG")
    )

    ################################
    # 2. Heart rate burden eligibility
    ################################

    df.loc[
        insufficient_rr,
        HR_BURDEN_FEATURES
    ] = np.nan

    df.loc[
        ge_fragmented,
        ["brady_dur", "TWA_brady"]
    ] = np.nan

    ################################
    # 3. HRV eligibility
    ################################

    df.loc[
        insufficient_clean_rr,
        "SDNN"
    ] = np.nan

    df.loc[
        insufficient_hrv_pairs,
        ["RMSSD", "pNN50"]
    ] = np.nan

    df.loc[
        ge_fragmented,
        ["SDNN", "RMSSD", "pNN50"]
    ] = np.nan

    ################################
    # 4. Premature interval estimation
    ################################

    df.loc[
        insufficient_local_rr | ge_fragmented,
        "ectopic_density"
    ] = np.nan

    ################################
    # 5. Preserve eligibility metadata
    ################################

    df["ECG_fragmented_GE_ECG"] = ge_fragmented
    df["ECG_insufficient_RR"] = insufficient_rr
    df["ECG_insufficient_clean_RR"] = insufficient_clean_rr
    df["ECG_insufficient_HRV_pairs"] = insufficient_hrv_pairs
    df["ECG_insufficient_local_RR"] = insufficient_local_rr

    df[ECG_FEATURES] = df[ECG_FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    df["ECG_available_features"] = (
        df[ECG_FEATURES].notna().sum(axis=1)
    )

    ################################
    # 6. Summary
    ################################

    print("\nFinal ECG feature availability:")
    print(df[ECG_FEATURES].notna().sum())

    print("\nAvailable predictors per LOG_ID:")
    print(
        df["ECG_available_features"]
        .value_counts()
        .sort_index()
    )

    print("\nFeature availability by selected channel:")
    print(pd.crosstab(
        df["ECG_selected_channel"].fillna("None"),
        df["ECG_available_features"]
    ))

    return df



def inspect_ppg_waveforms(channel="PLETH", sample_size=20, random_seed=42):
    """Inspect PPG channel metadata, fragment timing and waveform continuity."""
    from pathlib import Path
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from tqdm import tqdm
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps


    OUTPUT_DIR = Path(WAVEFORM_VALIDATION_DIR_M) / f"{channel}_initial_inspection"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_TZ = ZoneInfo("America/Los_Angeles")

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df = df.loc[df["LOG_ID"].notna()].copy()
    df["LOG_ID"] = df["LOG_ID"].astype(str)

    ################################
    # Select confirmed PPG procedures
    ################################

    AVAILABILITY_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "PPG_channel_availability"
    )

    candidates = pd.read_csv(
        AVAILABILITY_DIR / "PLETH_available_LOG_IDs.csv",
        dtype={"LOG_ID": str}
    )

    candidate_ids = pd.Series(
        sorted(candidates["LOG_ID"].dropna().unique())
    )

    log_ids = candidate_ids.sample(
        n=min(sample_size, len(candidate_ids)),
        random_state=random_seed
    ).tolist()

    print(f"\nTarget PPG channel: {channel}")
    print(f"Confirmed candidate LOG_IDs: {len(candidate_ids):,}")
    print(f"Selected LOG_IDs: {len(log_ids)}")


    pd.DataFrame({"LOG_ID": log_ids}).to_csv(OUTPUT_DIR / "PPG_cohort.csv", index=False)
    inventory, metadata, timing, archives, errors = [], [], [], [], []
    plot_count = 0

    def plot_fragments(rows, log_id, filename):
        fig, axes = plt.subplots(2, 1, figsize=(18, 7), sharey=True)
        sequential_start = rows[0].timestamp
        for i, row in enumerate(rows):
            raw = np.asarray(row.raw_values, dtype=float)
            fs = row.sample_rate_hz
            elapsed = np.arange(len(raw)) / fs / 86400
            original_x = mdates.date2num(row.timestamp.to_pydatetime()) + elapsed
            sequential_x = mdates.date2num(sequential_start.to_pydatetime()) + elapsed
            color = plt.cm.tab10(i % 10)

            axes[0].plot(original_x, raw, color=color, lw=0.9, label=f"Fragment {i + 1}")
            axes[1].plot(sequential_x, raw, color=color, lw=0.9, label=f"Fragment {i + 1}")

            for ax, x in zip(axes, [original_x, sequential_x]):
                ax.axvline(x[0], color=color, linestyle=":", alpha=0.5)

            sequential_start += pd.Timedelta(seconds=len(raw) / fs)

        axes[0].set_title("A. Original timestamp-based placement")
        axes[1].set_title("B. Sequential samples in decoder-returned order")

        for ax in axes:
            ax.set_ylabel("Digital samples")
            ax.set_xlabel("MOVER local recording time")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=LOCAL_TZ))
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right", ncol=min(len(rows), 7), fontsize=8)

        fig.suptitle(f"{channel} fragment continuity | {log_id}\n{filename}")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{log_id}_{channel}_continuity.png", dpi=180)
        plt.close(fig)

    for log_id in tqdm(log_ids, desc=f"{channel} initial inspection", unit="procedure"):
        try:
            files = df.loc[df["LOG_ID"].eq(log_id)]
            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()

            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            bounds = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = bounds["IN_OR_UTC"], bounds["OUT_OR_UTC"]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")
            segments, available_channels = [], set()

            # Decode original waveform fragments
            for file in files.itertuples(index=False):
                try:
                    decoded = decode_waveform_file(file.filepath)
                except Exception as exc:
                    errors.append({"LOG_ID": log_id, "filename": file.filename, "error": str(exc)})
                    continue

                for seg in decoded:
                    fs = float(seg["sample_rate_hz"])
                    raw = np.asarray(seg["raw_values"])
                    start = pd.Timestamp(seg["timestamp_utc"])

                    if not np.isfinite(fs) or fs <= 0 or len(raw) == 0:
                        continue

                    duration = len(raw) / fs
                    end = start + pd.Timedelta(seconds=duration)

                    if end <= in_or or start >= out_or:
                        continue

                    available_channels.add(seg["channel"])

                    if seg["channel"] != channel:
                        continue

                    segments.append({
                        **seg, "filename": file.filename,
                        "timestamp": start, "end": end,
                        "duration_sec": duration
                    })

            inventory.extend({"LOG_ID": log_id, "channel": c} for c in sorted(available_channels, key=str))
            if not segments:
                continue

            ecg = pd.DataFrame(segments)

            # Sampling and calibration metadata
            for keys, group in ecg.groupby(
                ["sample_rate_hz", "gain_original", "offset"], dropna=False
            ):
                fs, gain, offset = keys
                metadata.append({
                    "LOG_ID": log_id, "channel": channel,
                    "sampling_rate": fs, "gain_original": gain, "offset": offset,
                    "fragments": len(group),
                    "median_points": group["decoded_points"].median(),
                    "median_fragment_sec": group["duration_sec"].median(),
                    "point_count_mismatch": group["decoded_points"].ne(group["expected_points"]).sum()
                })

            # Inspect original decoder-returned fragment order
            gaps, duplicates, payload_duplicates = [], [], []
            overlaps, positive_gaps, contiguous = [], [], []
            seam_jumps, native_changes = [], []
            flat_fragments = extreme_samples = total_samples = 0
            complete_fragments = 0
            best_example, best_score = None, -1

            for filename, archive in ecg.groupby("filename", sort=False):
                archive = archive.loc[archive["timestamp"].ge(in_or) & archive["end"].le(out_or)]
                rows = list(archive.itertuples(index=False))

                if not rows:
                    continue

                complete_fragments += len(rows)
                sample_sec = archive["duration_sec"].sum()
                span_sec = (archive["end"].max() - archive["timestamp"].min()).total_seconds()

                archives.append({
                    "LOG_ID": log_id, "channel": channel, "filename": filename,
                    "fragments": len(rows),
                    "sample_duration_sec": sample_sec,
                    "timestamp_span_sec": span_sec,
                    "duration_difference_sec": sample_sec - span_sec
                })

                for row in rows:
                    raw = np.asarray(row.raw_values)
                    total_samples += len(raw)
                    extreme_samples += np.isin(raw, [-32768, -32767, 32767]).sum()
                    flat_fragments += int(np.min(raw) == np.max(raw))

                for i in range(1, len(rows)):
                    previous, current = rows[i - 1], rows[i]
                    fs = current.sample_rate_hz

                    if previous.sample_rate_hz != fs:
                        continue

                    gap = (current.timestamp - previous.end).total_seconds()
                    tolerance = 0.5 / fs
                    a = np.asarray(previous.raw_values, dtype=float)
                    b = np.asarray(current.raw_values, dtype=float)

                    gaps.append(gap * 1000)
                    duplicates.append(current.timestamp == previous.timestamp)
                    payload_duplicates.append(np.array_equal(a, b))
                    overlaps.append(gap < -tolerance)
                    positive_gaps.append(gap > tolerance)
                    contiguous.append(abs(gap) <= tolerance)

                    if min(len(a), len(b)) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0:
                        seam_jumps.append(abs(b[0] - a[-1]))
                        native_changes.append(np.median(np.r_[np.abs(np.diff(a)), np.abs(np.diff(b))]))

                        score = 2 if current.timestamp == previous.timestamp else int(abs(gap) > tolerance)
                        if score > best_score:
                            best_example = (filename, rows[max(0, i - 3):i + 4])
                            best_score = score

            timing.append({
                "LOG_ID": log_id, "channel": channel,
                "fragments": len(ecg),
                "complete_fragments": complete_fragments,
                "fragment_pairs": len(gaps),
                "nominal_recorded_sec": ecg["duration_sec"].sum(),
                "median_gap_ms": np.median(gaps) if gaps else np.nan,
                "p5_gap_ms": np.percentile(gaps, 5) if gaps else np.nan,
                "p95_gap_ms": np.percentile(gaps, 95) if gaps else np.nan,
                "duplicate_timestamp_pct": 100 * np.mean(duplicates) if gaps else np.nan,
                "duplicate_payload_pct": 100 * np.mean(payload_duplicates) if gaps else np.nan,
                "overlap_pct": 100 * np.mean(overlaps) if gaps else np.nan,
                "positive_gap_pct": 100 * np.mean(positive_gaps) if gaps else np.nan,
                "contiguous_pct": 100 * np.mean(contiguous) if gaps else np.nan,
                "median_seam_jump": np.median(seam_jumps) if seam_jumps else np.nan,
                "median_native_change": np.median(native_changes) if native_changes else np.nan,
                "flat_fragments": flat_fragments,
                "flat_fragment_pct": 100 * flat_fragments / complete_fragments if complete_fragments else np.nan,
                "extreme_digital_pct": 100 * extreme_samples / total_samples if total_samples else np.nan
            })

            if best_example is not None and plot_count < 3:
                filename, rows = best_example
                plot_fragments(rows, log_id, filename)
                plot_count += 1

        except Exception as exc:
            errors.append({"LOG_ID": log_id, "filename": None, "error": str(exc)})
            tqdm.write(f"ERROR {log_id}: {exc}")

    df_inventory = pd.DataFrame(inventory, columns=["LOG_ID", "channel"])
    df_metadata = pd.DataFrame(metadata)
    df_timing = pd.DataFrame(timing)
    df_archives = pd.DataFrame(archives)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "filename", "error"])

    print("\nWaveform channel inventory:")
    print(df_inventory.groupby("channel")["LOG_ID"].nunique().sort_values(ascending=False).to_string())

    if not df_metadata.empty:
        print("\nECG sampling and calibration metadata:")
        print(df_metadata.groupby(
            ["channel", "sampling_rate", "gain_original", "offset"], dropna=False
        ).agg(
            LOG_IDs=("LOG_ID", "nunique"),
            fragments=("fragments", "sum"),
            median_points=("median_points", "median"),
            median_fragment_sec=("median_fragment_sec", "median"),
            point_count_mismatch=("point_count_mismatch", "sum")
        ).round(3).to_string())

    if not df_timing.empty:
        print("\nIndividual ECG fragment timing:")
        print(df_timing.round(3).to_string(index=False))
        print("\nECG channel timing summary:")
        print(df_timing.drop(columns="LOG_ID").groupby("channel").median(numeric_only=True).round(3).T)

    if not df_archives.empty:
        print("\nECG archive duration comparison:")
        print(df_archives.groupby("channel").agg(
            archives=("filename", "size"),
            sample_duration_sec=("sample_duration_sec", "sum"),
            timestamp_span_sec=("timestamp_span_sec", "sum"),
            median_duration_difference_sec=("duration_difference_sec", "median")
        ).round(3).to_string())

    for name, result in [
        ("ECG_channel_inventory", df_inventory),
        ("ECG_metadata", df_metadata),
        ("ECG_fragment_timing", df_timing),
        ("ECG_archive_duration", df_archives),
        ("ECG_errors", df_errors)
    ]:
        result.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    available_ids = df_inventory.loc[df_inventory["channel"].eq(channel), "LOG_ID"].nunique()
    print(f"\nSelected LOG_IDs: {len(log_ids)}")
    print(f"LOG_IDs containing {channel}: {available_ids}")
    print(f"Archive/procedure errors: {len(df_errors)}")
    print(f"Output: {OUTPUT_DIR}")
    return df_timing




def inspect_ppg_channel_availability():
    """Screen intraoperative PLETH availability before SQA."""

    import gzip
    import re
    from waveform_decode import (
        decode_waveform_file,
        standardise_surgical_timestamps
    )

    CHANNEL = "PLETH"

    OUTPUT_DIR = (
        Path(WAVEFORM_VALIDATION_DIR_M)
        / "PPG_channel_availability"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_CSV = OUTPUT_DIR / "PPG_channel_availability.csv"

    CHANNEL_PATTERN = re.compile(
        rb"""<mg\b[^>]*\bname\s*=\s*["']PLETH["']"""
    )

    ################################
    # Load waveform cohort
    ################################

    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)

    df = df.loc[df["LOG_ID"].notna()].copy()
    df["LOG_ID"] = df["LOG_ID"].astype(str)

    grouped = df.groupby("LOG_ID", sort=False)
    log_ids = sorted(grouped.groups)

    ################################
    # Resume previous screening
    ################################

    records = {}

    if OUTPUT_CSV.exists():

        previous = pd.read_csv(
            OUTPUT_CSV,
            dtype={"LOG_ID": str},
            low_memory=False
        )

        if previous["LOG_ID"].duplicated().any():
            raise ValueError("Duplicated LOG_IDs in checkpoint")

        records = {
            row["LOG_ID"]: row
            for row in previous.to_dict("records")
        }

    pending = [
        log_id for log_id in log_ids
        if log_id not in records
    ]

    print(f"\nTotal LOG_IDs: {len(log_ids):,}")
    print(f"Previously completed: {len(records):,}")
    print(f"Pending: {len(pending):,}")
    print(f"Target channel: {CHANNEL}")

    def save_checkpoint():

        temporary = OUTPUT_CSV.with_suffix(".tmp.csv")

        pd.DataFrame(records.values()).to_csv(
            temporary, index=False
        )

        os.replace(temporary, OUTPUT_CSV)

    ################################
    # Screen waveform archives
    ################################

    progress = tqdm(
        pending,
        desc="PPG channel availability",
        unit="procedure"
    )

    try:

        for i, log_id in enumerate(progress, start=1):

            record = {
                "LOG_ID": log_id,
                "PLETH_archive_available": False,
                "PLETH_intraop_available": None,
                "PPG_availability_status": "Not_assessed",
                "archives_screened": 0,
                "archive_errors": 0,
                "error": None
            }

            errors = []

            try:

                files = grouped.get_group(log_id)

                in_values = files["IN_OR_DTTM"].dropna().unique()
                out_values = files["OUT_OR_DTTM"].dropna().unique()

                if len(in_values) != 1 or len(out_values) != 1:
                    raise ValueError("Inconsistent surgical timestamps")

                bounds = standardise_surgical_timestamps(
                    in_values[0],
                    out_values[0]
                )

                in_or = bounds["IN_OR_UTC"]
                out_or = bounds["OUT_OR_UTC"]

                files = files.drop_duplicates("filepath").copy()

                # Prioritise CB archives without excluding IP archives
                files["CB_priority"] = files["filename"].str.contains(
                    "CB-", regex=False, na=False
                )

                files = files.sort_values(
                    ["CB_priority", "waveform_start"],
                    ascending=[False, True]
                )

                for row in files.itertuples(index=False):

                    record["archives_screened"] += 1

                    try:

                        filepath = str(row.filepath)

                        opener = (
                            gzip.open
                            if filepath.endswith(".gz")
                            else open
                        )

                        with opener(filepath, "rb") as file:
                            content = file.read()

                        if not content.strip():
                            raise ValueError("Empty XML archive")

                        matched = CHANNEL_PATTERN.search(content)
                        has_channel = matched is not None

                        del matched, content

                        # Avoid waveform decoding when PLETH is absent
                        if not has_channel:
                            continue

                        record["PLETH_archive_available"] = True

                        for segment in decode_waveform_file(filepath):

                            if segment["channel"] != CHANNEL:
                                continue

                            fs = float(segment["sample_rate_hz"])
                            n_samples = len(segment["raw_values"])

                            if (
                                not np.isfinite(fs)
                                or fs <= 0
                                or n_samples == 0
                            ):
                                continue

                            start = pd.Timestamp(
                                segment["timestamp_utc"]
                            )

                            end = start + pd.Timedelta(
                                seconds=n_samples / fs
                            )

                            if start < out_or and end > in_or:

                                record["PLETH_intraop_available"] = True
                                break

                        # Availability confirmed: no further screening
                        if record["PLETH_intraop_available"] is True:
                            break

                    except Exception as exc:

                        errors.append(
                            f"{row.filename}: "
                            f"{type(exc).__name__}: {exc}"
                        )

                if record["PLETH_intraop_available"] is True:

                    record["PPG_availability_status"] = "Available"

                elif errors:

                    record["PPG_availability_status"] = "Incomplete_screening"

                else:

                    record["PLETH_intraop_available"] = False
                    record["PPG_availability_status"] = "Unavailable"

            except Exception as exc:

                errors.append(f"{type(exc).__name__}: {exc}")

                record["PPG_availability_status"] = "Processing_error"

            record["archive_errors"] = len(errors)
            record["error"] = " | ".join(errors) if errors else None

            records[log_id] = record

            if i % 100 == 0:

                save_checkpoint()

                counts = Counter(
                    r["PPG_availability_status"]
                    for r in records.values()
                )

                progress.set_postfix(
                    available=counts["Available"],
                    unavailable=counts["Unavailable"],
                    completed=len(records)
                )

    finally:

        if records:
            save_checkpoint()

    ################################
    # Compile and export summary
    ################################

    results = pd.DataFrame(records.values())

    summary = (
        results["PPG_availability_status"]
        .value_counts()
        .rename_axis("PPG_status")
        .reset_index(name="LOG_IDs")
    )

    summary["Percentage"] = (
        summary["LOG_IDs"] / len(results) * 100
    )

    df_available = results.loc[
        results["PPG_availability_status"].eq("Available")
    ]

    df_available.to_csv(
        OUTPUT_DIR / "PLETH_available_LOG_IDs.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "PPG_channel_summary.csv",
        index=False
    )

    print("\nPPG channel availability:")
    print(summary.round(3).to_string(index=False))

    print(f"\nTotal LOG_IDs: {len(results):,}")
    print(f"LOG_IDs containing PLETH: {len(df_available):,}")
    print(f"Archives screened: {results['archives_screened'].sum():,}")
    print(f"Archive/processing errors: {results['archive_errors'].sum():,}")
    print(f"Output: {OUTPUT_DIR}")

    return results




def correct_ppg_fragment_timestamps_v6(df_segments):
    """Experimental bidirectional PLETH timestamp correction."""
    FS = 100
    ONE_SEC_NS = 1_000_000_000
    INVALID_VALUES = [-32768, -32767, 32767]

    df = df_segments.copy().reset_index(drop=True)
    df["timestamp_before_v6"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    shifts = np.zeros(len(df), dtype=np.int8)

    stats = dict.fromkeys([
        "candidate_runs", "corrected_runs", "unbalanced_runs",
        "ineligible_payload", "duplicate_payload", "seam_failure",
        "forward_corrected", "backward_corrected", "corrected_fragments"
    ], 0)

    for filename, group in df.loc[df["channel"].eq("PLETH")].groupby("filename", sort=False):
        indices = group.index.to_numpy()
        timestamps = group["timestamp_before_v6"].astype("int64").to_numpy()
        rates = group["sample_rate_hz"].to_numpy(dtype=float)
        arrays = [np.asarray(raw, dtype=float) for raw in group["raw_values"]]
        eligible = np.array([
            fs == FS and len(raw) == FS and np.isfinite(raw).all()
            and np.ptp(raw) > 0 and not np.isin(raw, INVALID_VALUES).any()
            for fs, raw in zip(rates, arrays)
        ])
        gaps = np.diff(timestamps)
        anomalies = np.flatnonzero((gaps == 0) | (gaps == 2 * ONE_SEC_NS))
        if not len(anomalies):
            continue

        runs = np.split(anomalies, np.flatnonzero(np.diff(anomalies) != 1) + 1)
        for run in runs:
            stats["candidate_runs"] += 1
            start, end = run[0], run[-1] + 1
            actual = timestamps[start:end + 1] - timestamps[start]
            expected = np.arange(end - start + 1) * ONE_SEC_NS
            adjustment = (expected - actual) // ONE_SEC_NS

            if adjustment[-1] != 0 or np.max(np.abs(adjustment)) > 1:
                stats["unbalanced_runs"] += 1
                continue
            if timestamps[start] % ONE_SEC_NS != 0 or not eligible[start:end + 1].all():
                stats["ineligible_payload"] += 1
                continue
            if any(np.array_equal(arrays[i], arrays[i + 1]) for i in range(start, end)):
                stats["duplicate_payload"] += 1
                continue

            seam_pass = True
            for i in np.flatnonzero(adjustment != 0) + start:
                left, middle, right = arrays[i - 1:i + 2]
                native = np.concatenate([np.abs(np.diff(x)) for x in (left, middle, right)])
                seam_limit = max(2.0, 3.0 * np.percentile(native, 95))
                seam_jump = max(abs(left[-1] - middle[0]), abs(middle[-1] - right[0]))
                if seam_jump > seam_limit:
                    seam_pass = False
                    break

            if not seam_pass:
                stats["seam_failure"] += 1
                continue

            shifts[indices[start:end + 1]] = adjustment
            stats["corrected_runs"] += 1

    df["timestamp_shift_sec"] = shifts
    df["timestamp_corrected"] = shifts != 0
    df["timestamp"] = df["timestamp_before_v6"] + pd.to_timedelta(shifts, unit="s")

    stats["forward_corrected"] = int(np.sum(shifts == 1))
    stats["backward_corrected"] = int(np.sum(shifts == -1))
    stats["corrected_fragments"] = int(np.count_nonzero(shifts))
    return df, stats




def validate_ppg_v6():
    """Compare original and V6-corrected PLETH fragment timing."""
    from waveform_decode import decode_waveform_file, standardise_surgical_timestamps

    FS = 100
    ONE_SEC_NS = 1_000_000_000
    INVALID_VALUES = [-32768, -32767, 32767]

    BASE_DIR = Path(WAVEFORM_VALIDATION_DIR_M)

    LOG_IDS = pd.read_csv(
        BASE_DIR
        / "PLETH_initial_inspection"
        / "PPG_cohort.csv",
        dtype={"LOG_ID": str}
    )["LOG_ID"].drop_duplicates().tolist()

    OUTPUT_DIR = BASE_DIR / "PPG_V6_validation"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    records, corrections, errors = [], [], []

    def union_duration(intervals):
        if not intervals:
            return 0.0
        intervals = sorted(intervals)
        start, end = intervals[0]
        total = 0
        for left, right in intervals[1:]:
            if left <= end:
                end = max(end, right)
            else:
                total += end - start
                start, end = left, right
        return (total + end - start) / ONE_SEC_NS

    def assess_timing(data, in_or, out_or):
        start_ns, end_ns = pd.Timestamp(in_or).value, pd.Timestamp(out_or).value
        surgery_sec = (end_ns - start_ns) / ONE_SEC_NS
        pairs = contiguous = overlaps = gaps = 0
        recorded_intervals, eligible_intervals, run_lengths = [], [], []

        for filename, group in data.groupby("filename", sort=False):
            ts = group["timestamp"].astype("datetime64[ns, UTC]").astype("int64").to_numpy()
            delta = np.diff(ts)
            native = group["native_fragment"].to_numpy(dtype=bool)
            eligible = group["eligible_fragment"].to_numpy(dtype=bool)

            inside = (ts >= start_ns) & (ts + ONE_SEC_NS <= end_ns)
            valid_pairs = inside[:-1] & inside[1:] & native[:-1] & native[1:]

            pairs += int(valid_pairs.sum())
            contiguous += int((valid_pairs & (delta == ONE_SEC_NS)).sum())
            overlaps += int((valid_pairs & (delta < ONE_SEC_NS)).sum())
            gaps += int((valid_pairs & (delta > ONE_SEC_NS)).sum())

            for t, is_native, is_eligible in zip(ts, native, eligible):
                left, right = max(t, start_ns), min(t + ONE_SEC_NS, end_ns)
                if is_native and right > left:
                    recorded_intervals.append((left, right))
                    if is_eligible:
                        eligible_intervals.append((left, right))

            usable = inside & eligible
            links = usable[:-1] & usable[1:] & (delta == ONE_SEC_NS)
            run_starts = np.r_[0, np.flatnonzero(~links) + 1]
            lengths = np.diff(np.r_[run_starts, len(group)])
            run_lengths.extend(lengths[usable[run_starts]])

        recorded_sec = union_duration(recorded_intervals)
        eligible_sec = union_duration(eligible_intervals)

        return {
            "fragment_pairs": pairs,
            "contiguous_pct": 100 * contiguous / pairs if pairs else np.nan,
            "overlap_pct": 100 * overlaps / pairs if pairs else np.nan,
            "gap_pct": 100 * gaps / pairs if pairs else np.nan,
            "recorded_sec": recorded_sec,
            "recorded_coverage_pct": 100 * recorded_sec / surgery_sec,
            "eligible_sec": eligible_sec,
            "eligible_coverage_pct": 100 * eligible_sec / surgery_sec,
            "continuous_runs": len(run_lengths),
            "runs_ge_10sec": int(np.sum(np.asarray(run_lengths) >= 10)),
            "longest_run_sec": max(run_lengths, default=0)
        }

    for log_id in tqdm(LOG_IDS, desc="ECG1 V6 validation", unit="procedure"):
        try:
            files = df_aligned.loc[df_aligned["LOG_ID"].eq(log_id)]
            files = files.drop_duplicates("filepath").sort_values("waveform_start")

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()
            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
            in_or, out_or = boundaries["IN_OR_UTC"], boundaries["OUT_OR_UTC"]

            segments = []
            for row in files.itertuples(index=False):
                for seg in decode_waveform_file(row.filepath):
                    if seg["channel"] == "PLETH":
                        segments.append({
                            **seg, "filename": str(row.filepath),
                            "timestamp": seg["timestamp_utc"]
                        })

            if not segments:
                raise ValueError("PLETH not available")

            original = pd.DataFrame(segments)
            original["timestamp"] = pd.to_datetime(original["timestamp"], utc=True)

            original["native_fragment"] = [
                fs == FS and len(raw) == FS
                for fs, raw in zip(original["sample_rate_hz"], original["raw_values"])
            ]

            original["eligible_fragment"] = [
                native and np.isfinite(raw).all()
                and np.ptp(np.asarray(raw, dtype=float)) > 0
                and not np.isin(raw, INVALID_VALUES).any()
                for native, raw in zip(original["native_fragment"], original["raw_values"])
            ]

            corrected, stats = correct_ppg_fragment_timestamps_v6(original)
 
            payload_match = len(original) == len(corrected) and all(
                np.array_equal(a, b, equal_nan=True)
                for a, b in zip(original["raw_values"], corrected["raw_values"])
            )

            if not payload_match:
                raise ValueError("Waveform payload changed during timestamp correction")

            corrections.append({"LOG_ID": log_id, **stats, "payload_match": payload_match})

            for method, data in [
                ("V4_timestamp_aligned", original),
                ("V6_bidirectional_corrected", corrected)
            ]:
                records.append({
                    "LOG_ID": log_id, "method": method,
                    **assess_timing(data, in_or, out_or)
                })

        except Exception as e:
            errors.append({"LOG_ID": log_id, "error": str(e)})

    df_results = pd.DataFrame(records)
    df_corrections = pd.DataFrame(corrections)
    df_errors = pd.DataFrame(errors, columns=["LOG_ID", "error"])

    if not df_results.empty:
        print("\nPPG V6 timestamp correction summary:")
        print(df_corrections.set_index("LOG_ID").T.to_string())

        print("\nPPG individual reconstruction comparison:")
        print(df_results.round(3).to_string(index=False))

        summary = df_results.groupby("method").median(numeric_only=True).T

        print("\nMedian PPG reconstruction comparison:")
        print(summary.round(3).to_string())

        summary.to_csv(OUTPUT_DIR / "PPG_V6_summary.csv")

    print(f"\nCompleted: {len(df_corrections)}/{len(LOG_IDS)}")
    print(f"Errors: {len(df_errors)}")

    if not df_errors.empty:
        print(df_errors.to_string(index=False))

    df_results.to_csv(OUTPUT_DIR / "PPG_V6_comparison.csv", index=False)
    df_corrections.to_csv(OUTPUT_DIR / "PPG_V6_corrections.csv", index=False)
    df_errors.to_csv(OUTPUT_DIR / "PPG_V6_errors.csv", index=False)

    print(f"\nOutput: {OUTPUT_DIR}")
    return df_results


def reconstruct_ppg_blocks(df, in_or, out_or):
    """Reconstruct uninterrupted PPG blocks without interpolation."""

    FS = 100
    ONE_SEC_NS = 1_000_000_000
    INVALID_VALUES = [-32768, -32767, 32767]

    df = df.loc[df["channel"].eq("PLETH")].copy()
    df = df.reset_index(drop=True)

    ts = (
        pd.to_datetime(df["timestamp"], utc=True)
        .astype("datetime64[ns, UTC]")
        .astype("int64")
        .to_numpy()
    )

    native = np.array([
        fs == FS and len(raw) == FS
        for fs, raw in zip(
            df["sample_rate_hz"], df["raw_values"]
        )
    ], dtype=bool)

    inside = (
        (ts >= pd.Timestamp(in_or).value)
        & (ts + ONE_SEC_NS <= pd.Timestamp(out_or).value)
    )

    indices = np.flatnonzero(native & inside)

    # Exclude unresolved overlapping fragments
    order = indices[np.argsort(ts[indices], kind="stable")]

    overlap = np.diff(ts[order]) < ONE_SEC_NS

    ambiguous = (
        set(order[:-1][overlap])
        | set(order[1:][overlap])
    )

    for filename, group in df.groupby("filename", sort=False):

        parts = []
        block_start = None
        previous_end = None

        for row in group.itertuples():

            idx = row.Index
            timestamp = ts[idx]

            raw = np.asarray(row.raw_values, dtype=float)

            accepted = (
                native[idx]
                and inside[idx]
                and idx not in ambiguous
                and np.isfinite(raw).all()
                and np.ptp(raw) > 0
                and not np.isin(raw, INVALID_VALUES).any()
            )

            if parts and (
                not accepted or timestamp != previous_end
            ):

                yield block_start, np.concatenate(parts)

                parts = []
                block_start = None
                previous_end = None

            if not accepted:
                continue

            if block_start is None:
                block_start = row.timestamp

            parts.append(raw)
            previous_end = timestamp + ONE_SEC_NS

        if parts:
            yield block_start, np.concatenate(parts)



def assess_ppg_window(raw_values, fs=100):
    """Experimental PPG signal quality assessment."""

    from scipy.signal import detrend, periodogram, correlate

    MIN_WINDOW_SEC = 5
    INVALID_VALUES = [-32768, -32767, 32767]

    MIN_BAND_POWER_RATIO = 0.65
    MIN_AUTOCORRELATION = 0.30

    raw = np.asarray(raw_values, dtype=float)

    result = {
        "SQA_pass": False,
        "reason": None,
        "amplitude_range": np.nan,
        "band_power_ratio": np.nan,
        "autocorrelation": np.nan
    }

    def reject(reason):
        return {**result, "reason": reason}

    if len(raw) < MIN_WINDOW_SEC * fs:
        return reject("Insufficient_duration")

    if not np.isfinite(raw).all():
        return reject("Nonfinite_samples")

    if np.isin(raw, INVALID_VALUES).any():
        return reject("Digital_sentinel")

    result["amplitude_range"] = np.ptp(raw)

    if np.ptp(raw) == 0:
        return reject("Flatline")

    # Remove baseline trend for quality assessment only
    signal = detrend(raw)

    ################################
    # Spectral power assessment
    ################################

    frequencies, power = periodogram(signal, fs=fs)

    total_power = power.sum()

    if total_power <= 0:
        return reject("Flatline")

    band_power = power[
        (frequencies >= 0.5)
        & (frequencies <= 8.0)
    ].sum()

    ratio = band_power / total_power

    result["band_power_ratio"] = ratio

    if ratio < MIN_BAND_POWER_RATIO:
        return reject("Low_PPG_band_power")

    ################################
    # Pulse periodicity assessment
    ################################

    acf = correlate(
        signal,
        signal,
        mode="full",
        method="fft"
    )[len(signal) - 1:]

    if acf[0] <= 0:
        return reject("Flatline")

    acf = acf / acf[0]

    min_lag = int(0.30 * fs)
    max_lag = int(2.0 * fs)

    autocorrelation = np.max(
        acf[min_lag:max_lag + 1]
    )

    result["autocorrelation"] = autocorrelation

    if autocorrelation < MIN_AUTOCORRELATION:
        return reject("Low_autocorrelation")

    return {
        **result,
        "SQA_pass": True,
        "reason": "Pass"
    }


def validate_ppg_sqa():

    from waveform_decode import (
        decode_waveform_file,
        standardise_surgical_timestamps
    )

    FS = 100
    WINDOW_SEC = 10
    WINDOW_SAMPLES = WINDOW_SEC * FS

    BASE_DIR = Path(WAVEFORM_VALIDATION_DIR_M)

    OUTPUT_DIR = BASE_DIR / "PPG_SQA_validation"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    LOG_IDS = pd.read_csv(
        BASE_DIR
        / "PLETH_initial_inspection"
        / "PPG_cohort.csv",
        dtype={"LOG_ID": str}
    )["LOG_ID"].drop_duplicates().tolist()

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned["LOG_ID"] = df_aligned["LOG_ID"].astype(str)

    records = []
    errors = []
    window_records = []
    plotted = set()

    for log_id in tqdm(LOG_IDS, desc="PPG SQA validation"):

        try:

            files = df_aligned.loc[
                df_aligned["LOG_ID"].eq(log_id)
            ].drop_duplicates("filepath").sort_values(
                "waveform_start"
            )

            in_values = files["IN_OR_DTTM"].dropna().unique()
            out_values = files["OUT_OR_DTTM"].dropna().unique()

            if len(in_values) != 1 or len(out_values) != 1:
                raise ValueError("Inconsistent surgical timestamps")

            bounds = standardise_surgical_timestamps(
                in_values[0],
                out_values[0]
            )

            in_or = bounds["IN_OR_UTC"]
            out_or = bounds["OUT_OR_UTC"]

            surgery_sec = bounds["surgery_sec"]

            ################################
            # Decode original PPG fragments
            ################################

            segments = []

            for row in files.itertuples(index=False):

                for seg in decode_waveform_file(row.filepath):

                    if seg["channel"] == "PLETH":

                        segments.append({
                            **seg,
                            "filename": str(row.filepath),
                            "timestamp": seg["timestamp_utc"]
                        })

            if not segments:
                raise ValueError("PLETH unavailable")

            original = pd.DataFrame(segments)

            corrected, correction_stats = (
                correct_ppg_fragment_timestamps_v6(original)
            )

            ################################
            # Reconstruct and assess blocks
            ################################

            reconstructed_sec = 0.0
            sqa_sec = 0.0

            total_windows = 0
            accepted_windows = 0

            amplitudes = []

            for block_start, raw in reconstruct_ppg_blocks(
                corrected, in_or, out_or
            ):

                reconstructed_sec += len(raw) / FS

                for start in range(0, len(raw), WINDOW_SAMPLES):

                    window = raw[start:start + WINDOW_SAMPLES]

                    quality = assess_ppg_window(window, FS)

                    total_windows += 1

                    window_records.append({
                        "LOG_ID": log_id,
                        "timestamp": block_start + pd.Timedelta(
                            seconds=start / FS
                        ),
                        "duration_sec": len(window) / FS,
                        "raw_min": np.min(window),
                        "raw_max": np.max(window),
                        "raw_median": np.median(window),
                        **quality
                    })

                    ################################
                    # Export representative SQA plots
                    ################################

                    reason = quality["reason"]

                    if (
                        reason not in plotted
                        and len(window) >= 5 * FS
                    ):

                        fig, ax = plt.subplots(figsize=(12, 4))

                        ax.plot(
                            np.arange(len(window)) / FS,
                            window,
                            lw=0.9
                        )

                        ax.set_title(
                            f"PLETH | {log_id} | {reason}"
                        )

                        ax.set_xlabel("Elapsed time (s)")
                        ax.set_ylabel("Digital samples")
                        ax.grid(alpha=0.2)

                        fig.tight_layout()

                        fig.savefig(
                            OUTPUT_DIR / f"PLETH_{reason}.png",
                            dpi=180
                        )

                        plt.close(fig)

                        plotted.add(reason)

                    if not quality["SQA_pass"]:
                        continue

                    accepted_windows += 1
                    sqa_sec += len(window) / FS

                    ################################
                    # Raw pulse amplitude variability
                    ################################

                    series = pd.Series(window)

                    ac = (
                        series.rolling(
                            2 * FS,
                            min_periods=2 * FS
                        ).max()
                        -
                        series.rolling(
                            2 * FS,
                            min_periods=2 * FS
                        ).min()
                    ).to_numpy()

                    amplitudes.extend(
                        ac[np.isfinite(ac)]
                    )

            amplitudes = np.asarray(amplitudes)

            pwav = np.nan

            if len(amplitudes) and np.mean(amplitudes) > 0:

                pwav = (
                    np.std(amplitudes)
                    / np.mean(amplitudes)
                )

            records.append({
                "LOG_ID": log_id,
                "surgery_sec": surgery_sec,
                "corrected_fragments": (
                    correction_stats["corrected_fragments"]
                ),
                "reconstructed_sec": reconstructed_sec,
                "reconstructed_coverage_pct": (
                    100 * reconstructed_sec / surgery_sec
                ),
                "SQA_signal_sec": sqa_sec,
                "SQA_coverage_pct": (
                    100 * sqa_sec / surgery_sec
                ),
                "total_windows": total_windows,
                "accepted_windows": accepted_windows,
                "SQA_pass": accepted_windows > 0,
                "PI_mean": np.nan,
                "PI_min": np.nan,
                "PI_CV": np.nan,
                "PWAV": pwav
            })

        except Exception as exc:

            errors.append({
                "LOG_ID": log_id,
                "error": str(exc)
            })

            tqdm.write(f"Error {log_id}: {exc}")

    df_results = pd.DataFrame(records)
    df_windows = pd.DataFrame(window_records)

    df_errors = pd.DataFrame(
        errors,
        columns=["LOG_ID", "error"]
    )

    df_results.to_csv(
        OUTPUT_DIR / "PPG_SQA_summary.csv",
        index=False
    )

    df_windows.to_csv(
        OUTPUT_DIR / "PPG_SQA_windows.csv",
        index=False
    )

    df_errors.to_csv(
        OUTPUT_DIR / "PPG_SQA_errors.csv",
        index=False
    )

    print("\nIndividual PPG SQA results:")
    print(df_results.round(3).to_string(index=False))

    if not df_windows.empty:

        print("\nPPG SQA window classification:")
        print(df_windows["reason"].value_counts())

    if not df_results.empty:

        print("\nMedian PPG coverage:")

        print(df_results[[
            "reconstructed_coverage_pct",
            "SQA_coverage_pct"
        ]].median().round(3))

        print("\nPPG feature availability:")

        print(df_results[[
            "PI_mean", "PI_min", "PI_CV", "PWAV"
        ]].notna().sum())

    print(f"\nCompleted: {len(df_results)}/{len(LOG_IDS)}")
    print(f"Errors: {len(df_errors)}")
    print(f"Output: {OUTPUT_DIR}")

    return df_results


################################
# Main
################################
if __name__ == "__main__":
    validate_ecg_rpeaks()