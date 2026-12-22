import gzip
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

from tqdm import tqdm
from config import *
from waveform_decode import decode_waveform_file

from scipy.signal import butter, sosfiltfilt, lfilter, resample_poly
from scipy.ndimage import binary_dilation
from scipy.stats import skew, kurtosis
from fractions import Fraction


################################
# Validation configuration
################################

LOG_ID = "33604777b94a49f4"

OUTPUT_DIR = os.path.join(
    CACHE_PATH,
    "waveform_validation",
    LOG_ID
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


################################
# Load original waveform segments
################################

################################
# Load original waveform segments
################################

def load_waveform_segments(log_id):

    df_aligned = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_proc = (
        df_aligned[df_aligned["LOG_ID"] == log_id]
        .drop_duplicates("filename")
        .sort_values("waveform_start")
    )

    segments = []

    for row in tqdm(
        df_proc.itertuples(index=False),
        total=len(df_proc),
        desc="Decoding original waveforms"
    ):

        for seg in decode_waveform_file(row.filepath):

            if seg["channel"] not in [
                "INVP1", "GE_ART",
                "ECG1", "GE_ECG", "PLETH"
            ]:
                continue

            segments.append({
                **seg,
                "filename": row.filename
            })

    df = pd.DataFrame(segments)

    if df.empty:
        raise ValueError("No waveform segments found")

    ################################
    # Preserve original XML timestamp
    ################################

    df["timestamp_original"] = df["timestamp"].copy()

    ################################
    # Support mixed CB and IP formats
    ################################

    df["timestamp"] = pd.to_datetime(
        df["timestamp_original"],
        format="ISO8601",
        utc=True,
        errors="coerce"
    )

    ################################
    # Validate timestamp conversion
    ################################

    invalid = df["timestamp"].isna()

    print("\nTimestamp conversion validation:")

    print(
        df.groupby("channel")
        .agg(
            total_segments=("channel", "size"),
            invalid_timestamps=(
                "timestamp",
                lambda x: x.isna().sum()
            )
        )
        .to_string()
    )

    if invalid.any():

        print("\nInvalid original timestamps:")

        print(
            df.loc[
                invalid,
                [
                    "filename",
                    "channel",
                    "timestamp_original"
                ]
            ].head(10).to_string(index=False)
        )

        raise ValueError(
            f"{invalid.sum():,} invalid waveform timestamps "
            f"detected for LOG_ID {log_id}"
        )

    return df


################################
# Inspect original digital samples
################################

def inspect_raw_samples(df):

    records = []

    for channel, group in df.groupby("channel"):

        raw = np.concatenate([
            np.asarray(v)
            for v in group["raw_values"]
        ])

        records.append({
            "Channel": channel,
            "Fragments": len(group),
            "Sampling_Hz": group["sample_rate_hz"].unique().tolist(),
            "Total_samples": len(raw),
            "Digital_min": raw.min(),
            "Digital_max": raw.max(),
            "Value_-32767": np.sum(raw == -32767),
            "Value_-32768": np.sum(raw == -32768),
            "Invalid_pct": (
                np.isin(raw, [-32767, -32768]).mean() * 100
            )
        })

    summary = pd.DataFrame(records)

    print("\nOriginal waveform summary:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "raw_signal_summary.csv"),
        index=False
    )

    return summary



def inspect_waveform_continuity(df):

    df = df.copy()

    df = df.dropna(subset=["timestamp"])

    df["samples"] = df["raw_values"].apply(len)

    df = df.loc[
        (df["sample_rate_hz"] > 0)
        & (df["samples"] > 0)
    ].copy()

    df["duration_sec"] = (
        df["samples"] / df["sample_rate_hz"]
    )

    records = []

    for (channel, filename), group in df.groupby(
        ["channel", "filename"],
        sort=False
    ):

        # Preserve original XML fragment order
        group = group.reset_index(drop=True)

        if len(group) < 2:
            continue

        fs = group["sample_rate_hz"].iloc[0]

        if group["sample_rate_hz"].nunique() != 1:
            continue

        intervals = (
            group["timestamp"]
            .diff()
            .dt.total_seconds()
            .to_numpy()[1:]
        )

        durations = group["duration_sec"].to_numpy()

        gaps = intervals - durations[:-1]

        expected_elapsed = np.r_[
            0,
            np.cumsum(durations[:-1])
        ]

        observed_elapsed = (
            group["timestamp"]
            - group["timestamp"].iloc[0]
        ).dt.total_seconds().to_numpy()

        drift = observed_elapsed - expected_elapsed

        sample_duration = durations.sum()

        timestamp_duration = (
            observed_elapsed[-1] + durations[-1]
        )

        total_samples = group["samples"].sum()

        records.append({
            "LOG_ID": LOG_ID,
            "filename": filename,
            "channel": channel,

            "declared_fs": fs,
            "fragments": len(group),
            "total_samples": total_samples,

            "median_fragment_samples":
                group["samples"].median(),

            "median_fragment_duration_sec":
                np.median(durations),

            "interval_min_sec":
                intervals.min(),

            "interval_P05_sec":
                np.percentile(intervals, 5),

            "interval_median_sec":
                np.median(intervals),

            "interval_mean_sec":
                np.mean(intervals),

            "interval_P95_sec":
                np.percentile(intervals, 95),

            "interval_max_sec":
                intervals.max(),

            "duplicate_timestamp_pct":
                100 * np.mean(intervals == 0),

            "negative_interval_pct":
                100 * np.mean(intervals < 0),

            "gap_median_sec":
                np.median(gaps),

            "gap_P95_sec":
                np.percentile(gaps, 95),

            "sample_duration_sec":
                sample_duration,

            "timestamp_duration_sec":
                timestamp_duration,

            "effective_samples_per_sec": (
                total_samples / timestamp_duration
                if timestamp_duration > 0 else np.nan
            ),

            "sample_duration_pct": (
                100 * sample_duration / timestamp_duration
                if timestamp_duration > 0 else np.nan
            ),

            "final_drift_sec":
                drift[-1]
        })

    df_details = pd.DataFrame(records)

    if df_details.empty:
        print("No continuity records available.")
        return df_details, pd.DataFrame()

    df_summary = (
        df_details.groupby("channel")
        .agg(
            archives=("filename", "nunique"),

            declared_fs=("declared_fs", "median"),

            fragments=("fragments", "sum"),

            total_samples=("total_samples", "sum"),

            median_fragment_samples=(
                "median_fragment_samples", "median"
            ),

            median_interval_sec=(
                "interval_median_sec", "median"
            ),

            median_gap_sec=(
                "gap_median_sec", "median"
            ),

            effective_samples_per_sec=(
                "effective_samples_per_sec", "median"
            ),

            sample_duration_pct=(
                "sample_duration_pct", "median"
            ),

            median_final_drift_sec=(
                "final_drift_sec", "median"
            )
        )
        .reset_index()
    )

    print("\nWaveform continuity summary:")

    print(
        df_summary.round(4).to_string(index=False)
    )

    df_details.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{LOG_ID}_waveform_continuity_details.csv"
        ),
        index=False
    )

    df_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{LOG_ID}_waveform_continuity_summary.csv"
        ),
        index=False
    )

    return df_details, df_summary


def inspect_duplicate_timestamps(df):

    records = []

    for channel, group in df.groupby("channel"):

        duplicates = group[
            group["timestamp"].duplicated(keep=False)
        ]

        total = 0
        identical = 0
        different = 0

        for timestamp, fragments in duplicates.groupby("timestamp"):

            arrays = fragments["raw_values"].tolist()

            if len(arrays) < 2:
                continue

            total += 1

            same = all(
                np.array_equal(arrays[0], arr)
                for arr in arrays[1:]
            )

            if same:
                identical += 1
            else:
                different += 1

        records.append({
            "Channel": channel,
            "Repeated_timestamp_groups": total,
            "Identical_samples": identical,
            "Different_samples": different,
            "Different_pct": (
                100 * different / total if total else 0
            )
        })

    summary = pd.DataFrame(records)

    print("\nRepeated timestamp assessment:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR, "duplicate_timestamp_summary.csv"
        ),
        index=False
    )


def plot_reconstruction_comparison(
    df,
    channel="INVP1",
    duration_sec=30,
    n_examples=3
):

    group = df.loc[
        df["channel"] == channel
    ].copy()

    group = group.dropna(subset=["timestamp"])

    if group.empty:

        print(f"No segments available: {channel}")
        return

    ################################
    # Select representative archives
    ################################

    filenames = group["filename"].unique()

    selected_files = filenames[
        np.linspace(
            0,
            len(filenames) - 1,
            min(n_examples, len(filenames)),
            dtype=int
        )
    ]

    for example, filename in enumerate(
        selected_files, start=1
    ):

        subset = (
            group.loc[group["filename"] == filename]
            .reset_index(drop=True)
        )

        if len(subset) < 2:
            continue

        fs = float(
            subset["sample_rate_hz"].iloc[0]
        )

        if (
            fs <= 0
            or subset["sample_rate_hz"].nunique() != 1
        ):
            continue

        ################################
        # Select a sample based window
        ################################

        samples = subset["raw_values"].apply(len)

        median_duration = samples.median() / fs

        if median_duration <= 0:
            continue

        n_fragments = int(
            np.ceil(duration_sec / median_duration)
        )

        n_fragments = min(
            n_fragments, len(subset)
        )

        start_idx = max(
            0,
            (len(subset) - n_fragments) // 2
        )

        subset = subset.iloc[
            start_idx:start_idx + n_fragments
        ].copy()

        start_time = subset["timestamp"].iloc[0]

        fig, axes = plt.subplots(
            3, 1,
            figsize=(17, 12)
        )

        sample_offset = 0

        ################################
        # A and B: Continuity comparison
        ################################

        for row in subset.itertuples(index=False):

            raw = np.asarray(
                row.raw_values, dtype=float
            ).copy()

            # Same sentinel masking used previously
            raw[np.isin(
                raw, [-32767, -32768]
            )] = np.nan

            calibrated = (
                raw * row.gain_corrected
                + row.offset
            )

            elapsed = (
                row.timestamp - start_time
            ).total_seconds()

            # A. Original XML timestamp
            t_timestamp = (
                elapsed + np.arange(len(raw)) / fs
            )

            axes[0].plot(
                t_timestamp,
                calibrated,
                linewidth=0.7
            )

            # B. Sequential sample time
            t_sample = (
                sample_offset + np.arange(len(raw))
            ) / fs

            axes[1].plot(
                t_sample,
                calibrated,
                linewidth=0.7
            )

            axes[1].axvline(
                sample_offset / fs,
                color="grey",
                alpha=0.25,
                linestyle=":"
            )

            sample_offset += len(raw)

        axes[0].set_title(
            "A. Original timestamp based reconstruction"
        )

        axes[1].set_title(
            "B. Sequential sample based reconstruction "
            "(diagnostic only)"
        )

        ################################
        # C. Individual digital samples
        ################################

        middle = subset.iloc[len(subset) // 2]

        raw_zoom = np.asarray(
            middle["raw_values"],
            dtype=float
        )

        # Inspect the first 60 original samples
        n = min(60, len(raw_zoom))

        axes[2].plot(
            np.arange(n),
            raw_zoom[:n],
            marker="o",
            markersize=3,
            linewidth=0.8
        )

        axes[2].set_title(
            "C. Individual original digital samples"
        )

        axes[2].set_xlabel("Sample index")
        axes[2].set_ylabel("Digital value")

        ################################
        # Quantify time displacement
        ################################

        sample_duration = sample_offset / fs

        timestamp_duration = (
            subset["timestamp"].iloc[-1]
            - start_time
        ).total_seconds() + (
            len(subset["raw_values"].iloc[-1]) / fs
        )

        drift = timestamp_duration - sample_duration

        ylabel = (
            "Pressure (mmHg)"
            if channel in ["INVP1", "GE_ART"]
            else "Calibrated amplitude"
        )

        for ax in axes[:2]:

            ax.set_xlabel("Elapsed time (seconds)")
            ax.set_ylabel(ylabel)

        for ax in axes:
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"LOG_ID: {LOG_ID} | {channel} | {fs} Hz\n"
            f"{filename}\n"
            f"Timestamp duration: {timestamp_duration:.3f} s | "
            f"Sample duration: {sample_duration:.3f} s | "
            f"Difference: {drift:.3f} s"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"{LOG_ID}_{channel}_"
            f"continuity_comparison_{example:02d}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Exported: {path}")


def inspect_boundary_continuity(df):

    summary_records = []
    boundary_records = []

    for channel, group in df.groupby("channel"):

        group = (
            group.dropna(subset=["timestamp"])
            .reset_index(drop=True)
        )

        within_diffs = []
        previous = None

        for row in tqdm(
            group.itertuples(index=False),
            total=len(group),
            desc=f"Boundary inspection: {channel}"
        ):

            raw = np.asarray(
                row.raw_values, dtype=float
            ).copy()

            if len(raw) == 0:
                previous = None
                continue

            # Mask suspected invalid digital values
            raw[np.isin(
                raw, [-32767, -32768]
            )] = np.nan

            # Apply existing calibration
            sig = (
                raw * row.gain_corrected
                + row.offset
            )

            # Differences within the fragment
            diffs = np.abs(np.diff(sig))
            diffs = diffs[np.isfinite(diffs)]

            if len(diffs):
                within_diffs.append(diffs)

            # Differences between consecutive fragments
            if previous is not None:

                same_file = (
                    row.filename == previous["filename"]
                )

                same_fs = (
                    row.sample_rate_hz == previous["fs"]
                )

                interval = (
                    row.timestamp - previous["timestamp"]
                ).total_seconds()

                if (
                    same_file
                    and same_fs
                    and np.isfinite(sig[0])
                    and np.isfinite(previous["last"])
                ):

                    boundary_diff = abs(
                        sig[0] - previous["last"]
                    )

                    boundary_records.append({
                        "channel": channel,
                        "filename": row.filename,
                        "timestamp": row.timestamp,
                        "timestamp_interval_sec": interval,
                        "boundary_diff": boundary_diff
                    })

            previous = {
                "last": sig[-1],
                "timestamp": row.timestamp,
                "filename": row.filename,
                "fs": row.sample_rate_hz
            }

        if not within_diffs:
            continue

        within_diffs = np.concatenate(within_diffs)

        p50, p95, p99 = np.percentile(
            within_diffs, [50, 95, 99]
        )

        print(f"\nChannel: {channel}")
        print(f"Within fragment median: {p50:.4f}")
        print(f"Within fragment P95:    {p95:.4f}")
        print(f"Within fragment P99:    {p99:.4f}")

        channel_boundaries = pd.DataFrame([
            r for r in boundary_records
            if r["channel"] == channel
        ])

        if channel_boundaries.empty:
            continue

        for interval, subset in channel_boundaries.groupby(
            "timestamp_interval_sec"
        ):

            values = subset["boundary_diff"].to_numpy()

            summary_records.append({
                "Channel": channel,
                "Timestamp_interval_sec": interval,
                "Boundaries": len(values),
                "Within_median": p50,
                "Within_P95": p95,
                "Within_P99": p99,
                "Boundary_median": np.median(values),
                "Boundary_P95": np.percentile(values, 95),
                "Boundary_P99": np.percentile(values, 99),
                "Within_P99_pct": (
                    np.mean(values <= p99) * 100
                )
            })

    summary = pd.DataFrame(summary_records)
    boundaries = pd.DataFrame(boundary_records)

    print("\nBoundary continuity summary:")
    print(summary.round(4).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR, "boundary_continuity_summary.csv"
        ),
        index=False
    )

    boundaries.to_csv(
        os.path.join(
            OUTPUT_DIR, "boundary_continuity_details.csv"
        ),
        index=False
    )

    return summary, boundaries



def inspect_timestamp_drift(df, channel="INVP1"):

    group = df[df["channel"] == channel].copy()

    records = []

    for filename, subset in group.groupby(
        "filename", sort=False
    ):

        subset = (
            subset.dropna(subset=["timestamp"])
            .reset_index(drop=True)
        )

        if len(subset) < 2:
            continue

        durations = (
            subset["raw_values"].apply(len)
            / subset["sample_rate_hz"]
        ).to_numpy()

        # Expected elapsed time from sample counts
        expected = np.concatenate([
            [0],
            np.cumsum(durations[:-1])
        ])

        # Actual elapsed time from timestamps
        observed = (
            subset["timestamp"]
            - subset.iloc[0]["timestamp"]
        ).dt.total_seconds().to_numpy()

        drift = observed - expected

        records.append({
            "filename": filename,
            "fragments": len(subset),
            "sample_duration_sec": durations.sum(),
            "timestamp_duration_sec": (
                observed[-1] + durations[-1]
            ),
            "drift_min_sec": drift.min(),
            "drift_max_sec": drift.max(),
            "drift_median_sec": np.median(drift),
            "absolute_drift_P95": np.percentile(
                np.abs(drift), 95
            ),
            "final_drift_sec": drift[-1]
        })

        fig, ax = plt.subplots(figsize=(15, 4))

        ax.plot(expected, drift, linewidth=0.8)

        ax.axhline(0, color="black", linestyle="--")
        ax.axhline(1, color="grey", linestyle=":")
        ax.axhline(-1, color="grey", linestyle=":")

        ax.set_xlabel("Sample based elapsed time (s)")
        ax.set_ylabel("Timestamp displacement (s)")

        ax.set_title(
            f"{LOG_ID} | {channel}\n{filename}"
        )

        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"timestamp_drift_{len(records):02d}.png"
            ),
            dpi=300
        )

        plt.close(fig)

    summary = pd.DataFrame(records)

    print("\nTimestamp drift assessment:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR, "timestamp_drift_summary.csv"
        ),
        index=False
    )

    return summary




def compare_reconstruction_blocks(df):

    records = []

    for channel, group in df.groupby("channel"):

        group = group.reset_index(drop=True)

        for method in ["Original", "Revised"]:

            blocks = []
            block_duration = 0.0
            previous = None

            for row in group.itertuples(index=False):

                fs = float(row.sample_rate_hz)
                duration = len(row.raw_values) / fs

                new_block = previous is None

                if previous is not None:

                    interval = (
                        row.timestamp - previous["timestamp"]
                    ).total_seconds()

                    gap = interval - previous["duration"]

                    same_file = (
                        row.filename == previous["filename"]
                    )

                    same_fs = fs == previous["fs"]

                    if method == "Original":

                        continuous = (
                            same_file
                            and same_fs
                            and abs(gap) <= 1 / fs
                        )

                    else:

                        continuous = (
                            same_file
                            and same_fs
                            and 0 <= interval <= 2
                        )

                    new_block = not continuous

                if new_block and block_duration > 0:

                    blocks.append(block_duration)
                    block_duration = 0.0

                block_duration += duration

                previous = {
                    "timestamp": row.timestamp,
                    "filename": row.filename,
                    "duration": duration,
                    "fs": fs
                }

            if block_duration > 0:
                blocks.append(block_duration)

            blocks = np.asarray(blocks)

            total_duration = blocks.sum()

            records.append({
                "Channel": channel,
                "Method": method,
                "Blocks": len(blocks),
                "Total_duration_sec": total_duration,
                "Median_block_sec": np.median(blocks),
                "Longest_block_sec": blocks.max(),

                "Duration_ge_3s_pct":
                    100 * blocks[blocks >= 3].sum()
                    / total_duration,

                "Duration_ge_5s_pct":
                    100 * blocks[blocks >= 5].sum()
                    / total_duration,

                "Duration_ge_10s_pct":
                    100 * blocks[blocks >= 10].sum()
                    / total_duration,

                "Duration_ge_30s_pct":
                    100 * blocks[blocks >= 30].sum()
                    / total_duration
            })

    summary = pd.DataFrame(records)

    print("\nReconstruction comparison:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "reconstruction_block_comparison.csv"
        ),
        index=False
    )

    return summary


def reconstruct_waveform_blocks(df, channel):

    group = (
        df[df["channel"] == channel]
        .reset_index(drop=True)
    )

    blocks = []
    fragments = []
    previous = None
    block_start = None

    def save_block():

        if not fragments:
            return

        signal = np.concatenate(fragments)

        blocks.append({
            "channel": channel,
            "timestamp": block_start,
            "filename": previous["filename"],
            "fs": previous["fs"],
            "signal": signal,
            "duration_sec": len(signal) / previous["fs"]
        })

    for row in tqdm(
        group.itertuples(index=False),
        total=len(group),
        desc=f"Reconstructing {channel}"
    ):

        fs = float(row.sample_rate_hz)

        raw = np.asarray(
            row.raw_values, dtype=float
        ).copy()

        if len(raw) == 0 or fs <= 0 or pd.isna(row.timestamp):
            save_block()
            fragments = []
            previous = None
            continue

        # Mask suspected invalid digital values
        raw[np.isin(
            raw, [-32767, -32768]
        )] = np.nan

        # Apply existing calibration
        signal = (
            raw * row.gain_corrected
            + row.offset
        )

        new_block = previous is None

        if previous is not None:

            interval = (
                row.timestamp - previous["timestamp"]
            ).total_seconds()

            continuous = (
                row.filename == previous["filename"]
                and fs == previous["fs"]
                and 0 <= interval <= 2
            )

            new_block = not continuous

        if new_block:

            save_block()
            fragments = []
            block_start = row.timestamp

        fragments.append(signal)

        previous = {
            "timestamp": row.timestamp,
            "filename": row.filename,
            "fs": fs
        }

    save_block()

    total_samples = sum(
        len(b["signal"]) for b in blocks
    )

    valid_samples = sum(
        np.isfinite(b["signal"]).sum()
        for b in blocks
    )

    print(f"\nChannel: {channel}")
    print(f"Reconstructed blocks: {len(blocks):,}")
    print(f"Total samples: {total_samples:,}")
    print(f"Finite samples: {valid_samples:,}")

    if total_samples:
        print(
            f"Finite percentage: "
            f"{100 * valid_samples / total_samples:.3f}%"
        )

    return blocks


def reconstruct_invp1_timestamp_blocks(
    df,
    channel="INVP1"
):

    blocks = []

    selected = df.loc[
        df["channel"].eq(channel)
    ]

    for (filename, fs), group in selected.groupby(
        ["filename", "sample_rate_hz"],
        sort=False
    ):

        fs = float(fs)

        if not np.isfinite(fs) or fs <= 0:
            continue

        block_start = None
        parts = []
        size = 0

        ################################
        # Save current contiguous block
        ################################

        def flush():

            if not parts:
                return

            signal = np.full(
                size,
                np.nan
            )

            for index, values in parts:

                target = signal[
                    index:index + len(values)
                ]

                # Retain existing finite samples.
                # Recover observed samples where
                # overlapping earlier samples are missing.

                use = (
                    ~np.isfinite(target)
                    & np.isfinite(values)
                )

                target[use] = values[use]

            blocks.append({

                "channel": channel,
                "timestamp": block_start,
                "filename": filename,
                "fs": fs,
                "signal": signal,
                "duration_sec": len(signal) / fs

            })

        ################################
        # Timestamp-aligned reconstruction
        ################################

        group = group.sort_values(
            "timestamp",
            kind="stable"
        )

        for row in group.itertuples(index=False):

            if pd.isna(row.timestamp):
                continue

            raw = np.asarray(
                row.raw_values,
                dtype=float
            ).copy()

            if not len(raw):
                continue

            raw[np.isin(
                raw,
                [-32767, -32768]
            )] = np.nan

            values = (
                raw * row.gain_corrected
                + row.offset
            )

            if block_start is None:

                block_start = row.timestamp

            index = int(np.rint(

                (
                    row.timestamp - block_start
                ).total_seconds() * fs

            ))

            ################################
            # Preserve genuine recording gaps
            ################################

            if index > size:

                flush()

                block_start = row.timestamp
                parts = []
                size = 0
                index = 0

            parts.append(
                (index, values)
            )

            size = max(
                size,
                index + len(values)
            )

        flush()

    blocks.sort(
        key=lambda block: block["timestamp"]
    )

    print("\nTimestamp-aligned INVP1 reconstruction:")
    print(f"Reconstructed blocks: {len(blocks):,}")

    return blocks




def inspect_abp_artifact_masks(blocks, duration_sec=20):

    records = []

    criteria = [
        "Extreme_pressure",
        "Extreme_derivative",
        "Sustained_flush",
        "Combined_artifacts",
        "Expanded_artifacts"
    ]

    best_examples = {}

    for block_id, block in enumerate(
        tqdm(blocks, desc="ABP artifact assessment")
    ):

        raw = block["signal"]
        fs = block["fs"]
        N = len(raw)

        if N < 3 * fs:
            continue

        finite = np.isfinite(raw)

        # Criterion 1: Extreme pressure
        flush_high = raw > 300

        # Criterion 2: Extreme derivative
        deriv = np.gradient(raw, 1.0 / fs)
        deriv_high = np.abs(deriv) > 40000

        # Criterion 3: Sustained flush plateau
        dwell_samples = int(0.5 * fs)

        over_200 = raw > 200

        dwell_conv = np.convolve(
            over_200,
            np.ones(dwell_samples),
            mode="same"
        )

        sustained_flush = (
            dwell_conv >= dwell_samples
        )

        # Combined artifact mask
        combined = (
            flush_high |
            deriv_high |
            sustained_flush
        )

        # Criterion 4: Expand artifacts by 3 seconds
        expanded = binary_dilation(
            combined,
            structure=np.ones(
                2 * int(3 * fs) + 1
            )
        )

        masks = {
            "Extreme_pressure": flush_high,
            "Extreme_derivative": deriv_high,
            "Sustained_flush": sustained_flush,
            "Combined_artifacts": combined,
            "Expanded_artifacts": expanded
        }

        for name, rejected in masks.items():

            rejected_valid = rejected & finite
            count = rejected_valid.sum()

            records.append({
                "block_id": block_id,
                "criterion": name,
                "sampling_frequency": fs,
                "total_samples": N,
                "finite_samples": finite.sum(),
                "rejected_samples": count,
                "rejected_duration_sec": count / fs
            })

            # Retain a real example for each criterion
            if count > 0:

                previous_best = best_examples.get(name)

                if (
                    previous_best is None
                    or count > previous_best["count"]
                ):

                    best_examples[name] = {
                        "block": block,
                        "block_id": block_id,
                        "mask": rejected_valid,
                        "count": count
                    }

    df_results = pd.DataFrame(records)

    summary = (
        df_results.groupby("criterion")
        .agg({
            "total_samples": "sum",
            "finite_samples": "sum",
            "rejected_samples": "sum",
            "rejected_duration_sec": "sum"
        })
        .reindex(criteria)
        .reset_index()
    )

    summary["Rejected_pct"] = (
        100 * summary["rejected_samples"]
        / summary["finite_samples"]
    )

    summary["Remaining_samples"] = (
        summary["finite_samples"]
        - summary["rejected_samples"]
    )

    print("\nABP artifact assessment:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_artifact_summary.csv"
        ),
        index=False
    )

    # Export an actual waveform example for each rule
    for name, example in best_examples.items():

        block = example["block"]
        raw = block["signal"]
        rejected = example["mask"]
        fs = block["fs"]

        center = np.flatnonzero(rejected)[0]

        half_window = int(duration_sec * fs / 2)

        start = max(0, center - half_window)
        end = min(len(raw), center + half_window)

        t = np.arange(start, end) / fs

        original = raw[start:end].copy()
        local_mask = rejected[start:end]

        cleaned = original.copy()
        cleaned[local_mask] = np.nan

        fig, axes = plt.subplots(
            2, 1,
            figsize=(15, 7),
            sharex=True,
            sharey=True
        )

        # Original waveform and rejected samples
        axes[0].plot(
            t, original,
            color="steelblue",
            linewidth=0.8
        )

        axes[0].scatter(
            t[local_mask],
            original[local_mask],
            color="red",
            s=4,
            label="Rejected samples"
        )

        axes[0].set_title("Before artifact masking")
        axes[0].legend()

        # Waveform after applying the selected criterion
        axes[1].plot(
            t, cleaned,
            color="steelblue",
            linewidth=0.8
        )

        axes[1].set_title("After artifact masking")
        axes[1].set_xlabel("Block elapsed time (s)")

        for ax in axes:
            ax.set_ylabel("Pressure (mmHg)")
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"ABP | {name} | "
            f"Block {example['block_id']} | {fs} Hz"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_{name}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Exported: {path}")

    return summary



def inspect_abp_physiological_sqa(
    blocks,
    duration_sec=40
):

    records = []
    best_examples = {}

    criteria = [
        "Missing_samples",
        "Flatline",
        "Systolic_pressure",
        "Diastolic_pressure",
        "Pulse_pressure",
        "Combined_SQA"
    ]

    for block_id, block in enumerate(
        tqdm(blocks, desc="ABP physiological SQA")
    ):

        raw = block["signal"]
        fs = block["fs"]
        N = len(raw)

        if N < 3 * fs:
            continue

        finite = np.isfinite(raw)

        window_samples = int(10 * fs)
        step_samples = int(5 * fs)

        masks = {
            name: np.zeros(N, dtype=bool)
            for name in criteria
        }

        # Evaluate full overlapping windows
        starts = list(range(
            0,
            N - window_samples + 1,
            step_samples
        ))

        # Reproduce original tail handling
        tail_start = N - window_samples

        if tail_start > 0 and tail_start not in starts:
            starts.append(tail_start)

        for start in starts:

            end = start + window_samples
            w = raw[start:end]

            missing = np.isnan(w).any()

            flatline = (
                not missing and np.std(w) == 0
            )

            # Original implementation does not
            # reject invalid tail windows separately
            is_tail_only = (
                start == tail_start
                and start % step_samples != 0
            )

            if missing:

                if not is_tail_only:
                    masks["Missing_samples"][start:end] = True

                continue

            if flatline:

                if not is_tail_only:
                    masks["Flatline"][start:end] = True

                continue

            systolic = np.max(w)
            diastolic = np.min(w)
            pulse_pressure = systolic - diastolic

            if not (20 <= systolic <= 300):
                masks["Systolic_pressure"][start:end] = True

            if not (10 <= diastolic <= 150):
                masks["Diastolic_pressure"][start:end] = True

            if pulse_pressure < 15:
                masks["Pulse_pressure"][start:end] = True

        # Combine all individual rejection masks
        masks["Combined_SQA"] = np.logical_or.reduce([
            masks[name]
            for name in criteria
            if name != "Combined_SQA"
        ])

        for name, rejected in masks.items():

            rejected_valid = rejected & finite
            count = rejected_valid.sum()

            records.append({
                "block_id": block_id,
                "criterion": name,
                "total_samples": N,
                "finite_samples": finite.sum(),
                "rejected_samples": count,
                "rejected_duration_sec": count / fs
            })

            if count > 0:

                previous_best = best_examples.get(name)

                if (
                    previous_best is None
                    or count > previous_best["count"]
                ):

                    best_examples[name] = {
                        "block": block,
                        "block_id": block_id,
                        "mask": rejected_valid,
                        "count": count
                    }

    # Summarise rejection statistics
    summary = (
        pd.DataFrame(records)
        .groupby("criterion")
        .agg({
            "total_samples": "sum",
            "finite_samples": "sum",
            "rejected_samples": "sum",
            "rejected_duration_sec": "sum"
        })
        .reindex(criteria)
        .reset_index()
    )

    summary["Rejected_pct"] = (
        100 * summary["rejected_samples"]
        / summary["finite_samples"]
    )

    summary["Remaining_samples"] = (
        summary["finite_samples"]
        - summary["rejected_samples"]
    )

    print("\nABP physiological SQA:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_physiological_SQA_summary.csv"
        ),
        index=False
    )

    # Export waveform examples
    for name, example in best_examples.items():

        block = example["block"]
        raw = block["signal"]
        rejected = example["mask"]
        fs = block["fs"]

        center = np.flatnonzero(rejected)[0]

        half_window = int(duration_sec * fs / 2)

        start = max(0, center - half_window)
        end = min(len(raw), center + half_window)

        t = np.arange(start, end) / fs

        original = raw[start:end].copy()
        local_mask = rejected[start:end]

        cleaned = original.copy()
        cleaned[local_mask] = np.nan

        fig, axes = plt.subplots(
            2, 1,
            figsize=(15, 7),
            sharex=True,
            sharey=True
        )

        axes[0].plot(
            t, original,
            color="steelblue",
            linewidth=0.8
        )

        axes[0].scatter(
            t[local_mask],
            original[local_mask],
            color="red",
            s=4,
            label="Rejected samples"
        )

        axes[0].set_title("Before physiological SQA")
        axes[0].legend()

        axes[1].plot(
            t, cleaned,
            color="steelblue",
            linewidth=0.8
        )

        axes[1].set_title("After physiological SQA")
        axes[1].set_xlabel("Block elapsed time (s)")

        # Display sliding window increments
        for ax in axes:

            for boundary in np.arange(
                0, N / fs, 5
            ):

                if t[0] <= boundary <= t[-1]:

                    ax.axvline(
                        boundary,
                        color="grey",
                        linestyle=":",
                        alpha=0.4
                    )

            ax.set_ylabel("Pressure (mmHg)")
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"ABP | {name} | "
            f"Block {example['block_id']} | "
            f"{fs} Hz"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_SQA_{name}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Exported: {path}")

    return summary



def inspect_abp_complete_pipeline(blocks, duration_sec=20):

    records = []
    processed_blocks = []

    for block_id, block in enumerate(
        tqdm(blocks, desc="Complete ABP pipeline")
    ):

        raw = block["signal"]
        fs = block["fs"]
        N = len(raw)

        if N < 3 * fs:
            continue

        finite = np.isfinite(raw)

        ################################
        # Stage 1: Transient artifacts
        ################################

        deriv = np.gradient(raw, 1.0 / fs)

        flush_high = raw > 300
        deriv_high = np.abs(deriv) > 40000

        dwell_samples = int(0.5 * fs)

        sustained_flush = (
            np.convolve(
                raw > 200,
                np.ones(dwell_samples),
                mode="same"
            ) >= dwell_samples
        )

        artifact_mask = (
            flush_high |
            deriv_high |
            sustained_flush
        )

        expanded_mask = binary_dilation(
            artifact_mask,
            structure=np.ones(
                2 * int(3 * fs) + 1
            )
        )

        ################################
        # Stage 2: Physiological SQA
        ################################

        sqa_mask = np.zeros(N, dtype=bool)

        window_samples = int(10 * fs)
        step_samples = int(5 * fs)

        def evaluate_window(w):

            return (
                20 <= np.max(w) <= 300
                and 10 <= np.min(w) <= 150
                and np.ptp(w) >= 15
            )

        for start in range(
            0,
            N - window_samples + 1,
            step_samples
        ):

            end = start + window_samples
            w = raw[start:end]

            if (
                np.isnan(w).any()
                or np.std(w) == 0
            ):

                sqa_mask[start:end] = True
                continue

            if not evaluate_window(w):

                sqa_mask[start:end] = True

        # Preserve original tail handling
        tail_start = N - window_samples

        if tail_start > 0:

            w = raw[tail_start:]

            if (
                not np.isnan(w).any()
                and np.std(w) > 0
            ):

                if not evaluate_window(w):

                    sqa_mask[tail_start:] = True

        ################################
        # Stage 3: Combined masks
        ################################

        artifact_clean = raw.copy()
        artifact_clean[expanded_mask] = np.nan

        combined_clean = raw.copy()
        combined_clean[
            expanded_mask | sqa_mask
        ] = np.nan

        ################################
        # Stage 4: Contiguous blocks
        ################################

        valid = np.isfinite(combined_clean)

        padded = np.r_[False, valid, False]
        transitions = np.diff(padded.astype(int))

        starts = np.where(transitions == 1)[0]
        ends = np.where(transitions == -1)[0]

        duration_clean = np.full(N, np.nan)

        for s, e in zip(starts, ends):

            if e - s >= int(3 * fs):

                duration_clean[s:e] = (
                    combined_clean[s:e]
                )

        ################################
        # Stage 5: Low pass filtering
        ################################

        sos = butter(
            4,
            30 / (fs / 2),
            btype="low",
            output="sos"
        )

        filtered = np.full(N, np.nan)

        for s, e in zip(starts, ends):

            if e - s >= int(3 * fs):

                filtered[s:e] = sosfiltfilt(
                    sos,
                    combined_clean[s:e]
                )

        ################################
        # Record cumulative retention
        ################################

        stages = {
            "01_Original_samples": N,

            "02_Digital_masking":
                finite.sum(),

            "03_Artifact_masking":
                np.isfinite(artifact_clean).sum(),

            "04_Combined_SQA":
                np.isfinite(combined_clean).sum(),

            "05_Minimum_duration":
                np.isfinite(duration_clean).sum(),

            "06_Lowpass_filtering":
                np.isfinite(filtered).sum()
        }

        for stage, count in stages.items():

            records.append({
                "block_id": block_id,
                "stage": stage,
                "remaining_samples": count,
                "remaining_duration_sec": count / fs
            })

        processed_blocks.append({
            **block,
            "block_id": block_id,
            "artifact_clean": artifact_clean,
            "combined_clean": combined_clean,
            "duration_clean": duration_clean,
            "filtered": filtered
        })

    ################################
    # Cumulative summary
    ################################

    summary = (
        pd.DataFrame(records)
        .groupby("stage", as_index=False)
        .agg({
            "remaining_samples": "sum",
            "remaining_duration_sec": "sum"
        })
    )

    total = summary.iloc[0]["remaining_samples"]

    summary["Retention_pct"] = (
        100 * summary["remaining_samples"] / total
    )

    summary["Additional_rejected_samples"] = (
        -summary["remaining_samples"]
        .diff()
        .fillna(0)
    ).astype(int)

    summary["Additional_rejected_pct"] = (
        100 * summary["Additional_rejected_samples"]
        / total
    )

    print("\nComplete ABP pipeline summary:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_complete_pipeline_summary.csv"
        ),
        index=False
    )

    ################################
    # Plot selected examples
    ################################

    examples = {
        22: 362.5,   # Flush artifact
        25: 1235.0,  # Potential hypotension
        33: 1418.0,  # Loss of pulsatility
        35: 925.0,   # Extreme pressure
        38: 207.0    # Missing samples
    }

    for block in processed_blocks:

        block_id = block["block_id"]

        if block_id not in examples:
            continue

        fs = block["fs"]
        center = int(examples[block_id] * fs)
        half = int(duration_sec * fs / 2)

        start = max(0, center - half)
        end = min(
            len(block["signal"]),
            center + half
        )

        if start >= end:
            continue

        t = np.arange(start, end) / fs

        plot_stages = [
            ("Original calibrated ABP", "signal"),
            ("After artifact masking", "artifact_clean"),
            ("After combined SQA", "combined_clean"),
            ("After minimum duration", "duration_clean"),
            ("After 30 Hz low pass filter", "filtered")
        ]

        fig, axes = plt.subplots(
            5, 1,
            figsize=(16, 13),
            sharex=True,
            sharey=True
        )

        for ax, (title, key) in zip(
            axes, plot_stages
        ):

            signal = block[key][start:end]

            ax.plot(
                t, signal,
                color="steelblue",
                linewidth=0.8
            )

            valid_pct = (
                100 * np.isfinite(signal).mean()
            )

            ax.set_title(
                f"{title} | "
                f"Finite samples: {valid_pct:.1f}%"
            )

            ax.set_ylabel("mmHg")
            ax.grid(alpha=0.2)

        axes[-1].set_xlabel(
            "Block elapsed time (s)"
        )

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"Complete ABP pipeline | "
            f"Block {block_id} | {fs} Hz"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_complete_pipeline_block_{block_id}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Exported: {path}")

    return summary, processed_blocks



def wabp_125hz(abp):
    """
    Python adaptation of James Sun's wabp.m.

    Input:
        Finite ABP signal in mmHg, sampled at 125 Hz.

    Output:
        Pulse onset indices using Python zero-based indexing.
    """

    abp = np.asarray(abp, dtype=float)

    if len(abp) < 1000:
        return np.array([], dtype=int)

    if not np.isfinite(abp).all():
        raise ValueError("wabp requires a finite signal")

    # Original physiological scaling
    offset = 1600
    scale = 20

    Araw = abp * scale - offset

    # Original low pass filter
    b = [1, 0, 0, 0, 0, -2, 0, 0, 0, 0, 1]
    a = [1, -2, 1]

    A = lfilter(b, a, Araw) / 24 + 30
    A = (A[3:] + offset) / scale

    # Slope sum function
    dypos = np.diff(A)
    dypos[dypos < 0] = 0

    ssf = np.r_[
        0,
        0,
        np.convolve(np.ones(16), dypos)
    ]

    # Initial threshold estimation: 8 seconds
    avg0 = np.mean(ssf[:1000])
    threshold0 = 3 * avg0

    lockout = 0
    timer = 0

    onsets = []

    # Retain MATLAB loop indexing for translation
    for t in range(50, len(ssf) - 16):

        i = t - 1

        lockout -= 1
        timer += 1

        if lockout < 1 and ssf[i] > avg0 + 5:

            timer = 0

            max_ssf = np.max(ssf[i:i + 17])
            min_ssf = np.min(ssf[i - 16:i + 1])

            if max_ssf > min_ssf + 10:

                onset_threshold = 0.01 * max_ssf

                tt = np.arange(i - 16, i + 1)

                dssf = ssf[tt] - ssf[tt - 1]

                candidates = np.flatnonzero(
                    dssf < onset_threshold
                )

                if len(candidates):

                    beat_time = (
                        tt[candidates[-1]] - 2
                    )

                    onsets.append(beat_time)

                threshold0 += (
                    0.1 * (max_ssf - threshold0)
                )

                avg0 = threshold0 / 3

                lockout = 32

        if timer > 312:

            threshold0 -= 1
            avg0 = threshold0 / 3

    onsets = np.asarray(onsets, dtype=int)

    return onsets[
        (onsets >= 0) &
        (onsets < len(abp))
    ]


def detect_abp_onsets(signal, fs):

    signal = np.asarray(signal, dtype=float)

    valid = np.isfinite(signal)

    padded = np.r_[False, valid, False]

    transitions = np.diff(
        padded.astype(int)
    )

    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    ratio = (
        Fraction(125) / Fraction(str(fs))
    ).limit_denominator(10000)

    all_onsets = []

    for start, end in zip(starts, ends):

        # Original WABP requires approximately
        # 8 seconds for initial threshold estimation
        if end - start < int(np.ceil(8 * fs)):
            continue

        native = signal[start:end]

        # Resample exclusively for onset detection
        if fs == 125:

            abp_125 = native.copy()

        else:

            abp_125 = resample_poly(
                native,
                ratio.numerator,
                ratio.denominator,
                padtype="line"
            )

        onsets_125 = wabp_125hz(abp_125)

        # Map detections to native sample indices
        onsets_native = np.rint(
            onsets_125 * fs / 125
        ).astype(int)

        onsets_native = onsets_native[
            (onsets_native >= 0) &
            (onsets_native < len(native))
        ]

        all_onsets.extend(
            start + onsets_native
        )

    return np.unique(
        np.asarray(all_onsets, dtype=int)
    )


def inspect_abp_pulse_onsets(
    blocks,
    duration_sec=20
):

    records = []

    examples = {
        22: 362.5,
        25: 1235.0,
        33: 1418.0,
        35: 925.0,
        38: 207.0
    }

    for block_id, block in enumerate(
        tqdm(blocks, desc="ABP pulse onset detection")
    ):

        raw = block["signal"]
        fs = block["fs"]

        onsets = detect_abp_onsets(raw, fs)

        records.append({
            "block_id": block_id,
            "sampling_frequency": fs,
            "total_samples": len(raw),
            "finite_samples": np.isfinite(raw).sum(),
            "detected_onsets": len(onsets)
        })

        # Only plot our selected diagnostic examples
        if block_id not in examples:
            continue

        center = int(examples[block_id] * fs)
        half = int(duration_sec * fs / 2)

        start = max(0, center - half)
        end = min(len(raw), center + half)

        if start >= end:
            continue

        t = np.arange(start, end) / fs

        local_onsets = onsets[
            (onsets >= start) &
            (onsets < end)
        ]

        fig, axes = plt.subplots(
            2, 1,
            figsize=(16, 8),
            sharex=True,
            sharey=True
        )

        axes[0].plot(
            t,
            raw[start:end],
            color="steelblue",
            linewidth=0.8
        )

        axes[0].set_title(
            "Original calibrated ABP"
        )

        axes[1].plot(
            t,
            raw[start:end],
            color="steelblue",
            linewidth=0.8
        )

        axes[1].scatter(
            local_onsets / fs,
            raw[local_onsets],
            color="red",
            s=20,
            zorder=5,
            label="Detected pulse onset"
        )

        for onset in local_onsets:

            axes[1].axvline(
                onset / fs,
                color="red",
                linestyle=":",
                alpha=0.3
            )

        axes[1].set_title(
            f"WABP pulse onset detection | "
            f"{len(local_onsets)} detected onsets"
        )

        axes[1].legend()

        for ax in axes:

            ax.set_ylabel("Pressure (mmHg)")
            ax.grid(alpha=0.2)

        axes[1].set_xlabel(
            "Block elapsed time (s)"
        )

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"ABP pulse onset detection | "
            f"Block {block_id} | Native {fs} Hz"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_WABP_block_{block_id}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Exported: {path}")

    summary = pd.DataFrame(records)

    print("\nPulse onset detection summary:")
    print(summary.to_string(index=False))

    print(
        f"\nTotal detected onsets: "
        f"{summary['detected_onsets'].sum():,}"
    )

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_WABP_onset_summary.csv"
        ),
        index=False
    )

    return summary



def extract_abp_beat_features(signal, fs):

    signal = np.asarray(signal, dtype=float)

    valid = np.isfinite(signal)

    padded = np.r_[False, valid, False]
    transitions = np.diff(padded.astype(int))

    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    ratio = (
        Fraction(125) / Fraction(str(fs))
    ).limit_denominator(10000)

    records = []

    for run_id, (start, end) in enumerate(
        zip(starts, ends)
    ):

        if end - start < int(np.ceil(8 * fs)):
            continue

        native = signal[start:end]

        # Preserve the original 125 Hz SQA definition
        if fs == 125:
            abp = native.copy()
        else:
            abp = resample_poly(
                native,
                ratio.numerator,
                ratio.denominator,
                padtype="line"
            )

        onsets = np.unique(wabp_125hz(abp))

        if len(onsets) < 2:
            continue

        # Original negative difference calculation
        dyneg = np.diff(abp)
        dyneg[dyneg > 0] = 0

        for beat_id in range(len(onsets) - 1):

            a = int(onsets[beat_id])
            b = int(onsets[beat_id + 1])

            # Protect array boundaries
            if b <= a or b >= len(abp):
                continue

            # Original abpfeature.m:
            # 40-sample forward/backward search
            max_domain = np.arange(
                a, min(a + 40, len(abp))
            )

            min_domain = np.maximum(
                a - np.arange(40), 0
            )

            sys_idx = max_domain[
                np.argmax(abp[max_domain])
            ]

            dia_idx = min_domain[
                np.argmin(abp[min_domain])
            ]

            sbp = abp[sys_idx]
            dbp = abp[dia_idx]

            pp = sbp - dbp

            # Original inclusive onset interval
            beat = abp[a:b + 1]

            map_value = np.mean(beat)

            period_samples = b - a
            period_sec = period_samples / 125

            hr = 60 / period_sec

            negative_diffs = dyneg[a:b + 1]
            negative_diffs = negative_diffs[
                negative_diffs < 0
            ]

            mean_dyneg = (
                np.mean(negative_diffs)
                if len(negative_diffs)
                else 0.0
            )

            # Map back to native sampling positions
            native_start = start + int(
                np.rint(a * fs / 125)
            )

            native_end = min(
                end,
                start + int(np.rint(b * fs / 125))
            )

            if native_end <= native_start:
                continue

            records.append({
                "run_id": run_id,
                "beat_id": beat_id,

                "run_onset_count": len(onsets),

                "onset_125": a,
                "next_onset_125": b,

                "native_start": native_start,
                "native_end": native_end,

                "onset_time_sec": native_start / fs,

                "SBP": sbp,
                "DBP": dbp,
                "PP": pp,
                "MAP": map_value,

                "BeatPeriod_samples_125":
                    period_samples,

                "BeatPeriod_sec":
                    period_sec,

                "HR": hr,

                "Onset_pressure": abp[a],
                "Next_onset_pressure": abp[b],

                "Delta_onset_pressure": abs(
                    abp[b] - abp[a]
                ),
                "mean_dyneg": mean_dyneg,

                "mean_negative_slope":
                    mean_dyneg * 125
            })

    return pd.DataFrame(records)


def inspect_abp_beat_features(
    blocks,
    duration_sec=20
):

    all_features = []

    examples = {
        22: 362.5,
        25: 1235.0,
        33: 1418.0,
        35: 925.0,
        38: 207.0
    }

    for block_id, block in enumerate(
        tqdm(blocks, desc="ABP beat feature extraction")
    ):

        raw = block["signal"]
        fs = block["fs"]

        beats = extract_abp_beat_features(
            raw, fs
        )

        if not beats.empty:

            beats.insert(0, "block_id", block_id)

            all_features.append(beats)

        if block_id not in examples:
            continue

        center = int(examples[block_id] * fs)
        half = int(duration_sec * fs / 2)

        start = max(0, center - half)
        end = min(len(raw), center + half)

        t = np.arange(start, end) / fs

        fig, axes = plt.subplots(
            5, 1,
            figsize=(16, 13),
            sharex=True
        )

        # Original ABP
        axes[0].plot(
            t, raw[start:end],
            color="steelblue",
            linewidth=0.8
        )

        axes[0].set_title("Original calibrated ABP")
        axes[0].set_ylabel("mmHg")

        if not beats.empty:

            local = beats[
                (beats["native_start"] >= start)
                & (beats["native_start"] < end)
            ]

            for row in local.itertuples(index=False):

                a = row.native_start / fs
                b = row.native_end / fs

                # Beat-based MAP
                axes[1].hlines(
                    row.MAP, a, b,
                    color="steelblue"
                )

                # Beat-based pulse pressure
                axes[2].hlines(
                    row.PP, a, b,
                    color="steelblue"
                )

                # Beat-based heart rate
                axes[3].hlines(
                    row.HR, a, b,
                    color="steelblue"
                )

                # Mean negative pressure difference
                axes[4].hlines(
                    row.mean_dyneg, a, b,
                    color="steelblue"
                )

                axes[0].axvline(
                    a,
                    color="red",
                    linestyle=":",
                    alpha=0.3
                )

        # Reference thresholds from jSQI.m
        axes[1].axhline(
            30, color="red", linestyle="--"
        )

        axes[1].axhline(
            65, color="orange", linestyle="--"
        )

        axes[1].axhline(
            55, color="purple", linestyle="--"
        )

        axes[1].axhline(
            200, color="red", linestyle="--"
        )

        axes[1].set_title("Beat MAP")
        axes[1].set_ylabel("mmHg")

        axes[2].axhline(
            20, color="red", linestyle="--"
        )

        axes[2].set_title("Beat pulse pressure")
        axes[2].set_ylabel("mmHg")

        axes[3].axhline(
            20, color="red", linestyle="--"
        )

        axes[3].axhline(
            200, color="red", linestyle="--"
        )

        axes[3].set_title("Beat heart rate")
        axes[3].set_ylabel("bpm")

        axes[4].axhline(
            -3, color="red", linestyle="--"
        )

        axes[4].set_title(
            "Mean negative pressure difference"
        )

        axes[4].set_ylabel("mmHg/sample")

        axes[4].set_xlabel(
            "Block elapsed time (s)"
        )

        for ax in axes:
            ax.set_xlim(start / fs, end / fs)
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"ABP beat features | Block {block_id}"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_beat_features_block_{block_id}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Exported: {path}")

    if not all_features:
        print("No beat features extracted.")
        return pd.DataFrame()

    df_beats = pd.concat(
        all_features, ignore_index=True
    )

    df_beats.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_beat_features.csv"
        ),
        index=False
    )

    columns = [
        "SBP", "DBP", "PP", "MAP",
        "HR", "BeatPeriod_sec",
        "mean_dyneg"
    ]

    print("\nABP beat feature summary:")

    print(
        df_beats[columns]
        .describe(
            percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]
        )
        .round(3)
        .to_string()
    )

    print(f"\nTotal candidate beats: {len(df_beats):,}")

    return df_beats



def assess_abp_jsqi(df_beats):

    results = []

    criteria = [
        "Q1_Pressure",
        "Q2_MAP",
        "Q3_HR",
        "Q4_PP",
        "Q5_Delta_SBP",
        "Q6_Delta_DBP",
        "Q7_Delta_period",
        "Q8_Delta_onset_pressure",
        "Q9_Noise"
    ]

    for (block_id, run_id), group in df_beats.groupby(
        ["block_id", "run_id"], sort=False
    ):

        g = (
            group.sort_values("beat_id")
            .reset_index(drop=True)
            .copy()
        )

        # Original absolute thresholds
        g["Q1_Pressure"] = (
            (g["DBP"] < 20) |
            (g["SBP"] > 300)
        )

        g["Q2_MAP"] = (
            (g["MAP"] < 30) |
            (g["MAP"] > 200)
        )

        g["Q3_HR"] = (
            (g["HR"] < 20) |
            (g["HR"] > 200)
        )

        g["Q4_PP"] = g["PP"] < 20

        # Preserve original MATLAB flag alignment
        # SBP and period changes flag the later beat
        g["Q5_Delta_SBP"] = (
            g["SBP"].diff().abs() > 20
        )

        # DBP changes flag the earlier beat
        g["Q6_Delta_DBP"] = (
            g["DBP"].diff(-1).abs() > 20
        )

        g["Q7_Delta_period"] = (
            g["BeatPeriod_samples_125"]
            .diff().abs() > 62.5
        )

        # Onset pressure changes flag the earlier beat
        # Include the final onset pressure separately
        g["Q8_Delta_onset_pressure"] = (
            g["Delta_onset_pressure"] > 20
        )

        g["Q9_Noise"] = g["mean_dyneg"] < -3

        # Original logical OR
        g["Combined_bad"] = g[criteria].any(axis=1)

        bad = g["Combined_bad"].to_numpy()

        # Original 101 -> 111 rule
        isolated_good = np.zeros(len(g), dtype=bool)

        if len(g) >= 3:

            isolated_good[1:-1] = (
                bad[:-2] &
                ~bad[1:-1] &
                bad[2:]
            )

        g["Isolated_good_beat"] = isolated_good

        # Original minimum onset requirement
        g["Insufficient_onsets"] = (
            g["run_onset_count"] < 30
        )

        g["Final_bad"] = (
            g["Combined_bad"] |
            g["Isolated_good_beat"] |
            g["Insufficient_onsets"]
        )

        results.append(g)

    if not results:
        return pd.DataFrame()

    df_quality = pd.concat(
        results, ignore_index=True
    )

    records = []

    for criterion in criteria + [
        "Combined_bad",
        "Isolated_good_beat",
        "Insufficient_onsets",
        "Final_bad"
    ]:

        rejected = df_quality[criterion]

        records.append({
            "Criterion": criterion,
            "Rejected_beats": rejected.sum(),
            "Rejected_pct": 100 * rejected.mean(),
            "Rejected_duration_sec":
                df_quality.loc[
                    rejected, "BeatPeriod_sec"
                ].sum()
        })

    summary = pd.DataFrame(records)

    print("\njSQI rejection summary:")
    print(summary.round(3).to_string(index=False))

    print(f"\nTotal candidate beats: {len(df_quality):,}")

    print(
        f"Accepted beats: "
        f"{(~df_quality['Final_bad']).sum():,}"
    )

    df_quality.to_csv(
        os.path.join(
            OUTPUT_DIR, "ABP_jSQI_beat_quality.csv"
        ),
        index=False
    )

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR, "ABP_jSQI_summary.csv"
        ),
        index=False
    )

    return df_quality


def inspect_abp_jsqi_waveform(
    blocks,
    df_quality,
    duration_sec=20
):

    examples = {
        22: 362.5,
        25: 1235.0,
        33: 1418.0,
        35: 925.0,
        38: 207.0
    }

    records = []
    quality_blocks = []

    for block_id, block in enumerate(
        tqdm(blocks, desc="Applying jSQI masks")
    ):

        raw = block["signal"]
        fs = block["fs"]

        assessed = np.zeros(len(raw), dtype=bool)
        accepted = np.zeros(len(raw), dtype=bool)

        beats = df_quality[
            df_quality["block_id"] == block_id
        ]

        for row in beats.itertuples(index=False):

            a = row.native_start
            b = row.native_end

            assessed[a:b] = True

            if not row.Final_bad:
                accepted[a:b] = True

        accepted &= np.isfinite(raw)

        cleaned = np.full(len(raw), np.nan)
        cleaned[accepted] = raw[accepted]

        quality_blocks.append({
            **block,
            "filtered": cleaned
        })

        records.append({
            "block_id": block_id,
            "total_samples": len(raw),
            "finite_samples": np.isfinite(raw).sum(),
            "accepted_samples": accepted.sum(),
            "rejected_assessed_samples": (
                assessed & ~accepted & np.isfinite(raw)
            ).sum(),
            "unassessed_finite_samples": (
                ~assessed & np.isfinite(raw)
            ).sum()
        })

        if block_id not in examples:
            continue

        center = int(examples[block_id] * fs)
        half = int(duration_sec * fs / 2)

        start = max(0, center - half)
        end = min(len(raw), center + half)

        t = np.arange(start, end) / fs

        fig, axes = plt.subplots(
            3, 1,
            figsize=(16, 10),
            sharex=True,
            sharey=True
        )

        axes[0].plot(
            t, raw[start:end],
            color="steelblue", linewidth=0.8
        )

        axes[0].set_title("Original calibrated ABP")

        axes[1].plot(
            t, raw[start:end],
            color="steelblue", linewidth=0.8
        )

        # Include beats overlapping the plot,
        # even if their onset precedes the plot
        local = beats[
            (beats["native_end"] > start) &
            (beats["native_start"] < end)
        ]

        for row in local.itertuples(index=False):

            axes[1].axvspan(
                max(start, row.native_start) / fs,
                min(end, row.native_end) / fs,
                color="red" if row.Final_bad else "green",
                alpha=0.15
            )

        axes[1].set_title(
            "jSQI: Green = accepted, Red = rejected"
        )

        axes[2].plot(
            t, cleaned[start:end],
            color="steelblue", linewidth=0.8
        )

        retention = (
            100 * accepted[start:end].mean()
        )

        axes[2].set_title(
            f"After jSQI | Retention: {retention:.1f}%"
        )

        for ax in axes:
            ax.set_ylabel("Pressure (mmHg)")
            ax.set_xlim(start / fs, end / fs)
            ax.grid(alpha=0.2)

        axes[2].set_xlabel("Block elapsed time (s)")

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"jSQI assessment | Block {block_id}"
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_jSQI_block_{block_id}.png"
        )

        fig.savefig(path, dpi=300)
        plt.close(fig)

        print(f"Exported: {path}")

    summary = pd.DataFrame(records)

    print("\njSQI waveform sample summary:")
    print(summary.sum(numeric_only=True).drop("block_id"))

    retention = (
        100 * summary["accepted_samples"].sum()
        / summary["total_samples"].sum()
    )

    print(f"\nOverall sample retention: {retention:.3f}%")

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_jSQI_waveform_summary.csv"
        ),
        index=False
    )

    return summary, quality_blocks



def postprocess_abp_blocks(blocks):

    results = []

    for block in tqdm(
        blocks, desc="ABP postprocessing"
    ):

        signal = block["filtered"]
        fs = block["fs"]

        valid = np.isfinite(signal)

        transitions = np.diff(
            np.r_[False, valid, False].astype(int)
        )

        starts = np.where(transitions == 1)[0]
        ends = np.where(transitions == -1)[0]

        filtered = np.full(len(signal), np.nan)

        sos = butter(
            4,
            30 / (fs / 2),
            btype="low",
            output="sos"
        )

        for start, end in zip(starts, ends):

            # Minimum continuous duration: 3 seconds
            if end - start < int(3 * fs):
                continue

            filtered[start:end] = sosfiltfilt(
                sos,
                signal[start:end]
            )

        results.append({
            **block,
            "filtered": filtered
        })

    before = sum(
        np.isfinite(b["filtered"]).sum()
        for b in blocks
    )

    after = sum(
        np.isfinite(b["filtered"]).sum()
        for b in results
    )

    print("\nABP postprocessing summary:")
    print(f"Before postprocessing: {before:,}")
    print(f"After postprocessing:  {after:,}")
    print(f"Additional rejection:  {before-after:,}")

    return results


def extract_validation_abp_features(
    blocks,
    surgical_duration_min=None
):

    all_map = []

    thresholds = [65, 55]

    hypotension = {
        threshold: {
            "aut": 0.0,
            "duration": 0.0,
            "events": []
        }
        for threshold in thresholds
    }

    for block in blocks:

        fs = block["fs"]
        signal = block["filtered"]

        ################################
        # Two second moving average MAP
        ################################

        window = int(2 * fs)

        map_signal = (
            pd.Series(signal)
            .rolling(
                window=window,
                min_periods=window
            )
            .mean()
            .to_numpy(copy=True)
        )

        # Existing MAP validity range
        map_signal[
            (map_signal < 20) |
            (map_signal > 200)
        ] = np.nan

        valid = np.isfinite(map_signal)

        if valid.any():
            all_map.append(map_signal[valid])

        ################################
        # Hypotension assessment
        ################################

        for threshold in thresholds:

            hypo = valid & (map_signal < threshold)

            deficit = (
                threshold - map_signal[hypo]
            )

            # Area under threshold
            hypotension[threshold]["aut"] += (
                deficit.sum() / (fs * 60)
            )

            # Cumulative duration in minutes
            hypotension[threshold]["duration"] += (
                hypo.sum() / (fs * 60)
            )

            # Identify continuous episodes
            transitions = np.diff(
                np.r_[False, hypo, False].astype(int)
            )

            starts = np.where(transitions == 1)[0]
            ends = np.where(transitions == -1)[0]

            for start, end in zip(starts, ends):

                duration_sec = (end - start) / fs

                if duration_sec >= 60:

                    hypotension[threshold][
                        "events"
                    ].append(duration_sec / 60)

    ################################
    # Initialise all 15 predictors
    ################################

    features = {
        "MAP_min": np.nan,
        "MAP_p5": np.nan,
        "MAP_CV": np.nan
    }

    for threshold in thresholds:

        for name in [
            "AUT",
            "TWA",
            "hypo_dur",
            "hypo_fraction",
            "num_hypo_events",
            "len_hypo_event_avg"
        ]:

            features[f"{name}_{threshold}"] = np.nan

    if not all_map:
        return features

    ################################
    # MAP statistics
    ################################

    all_map = np.concatenate(all_map)

    features["MAP_min"] = np.min(all_map)

    features["MAP_p5"] = np.percentile(
        all_map, 5
    )

    features["MAP_CV"] = (
        np.std(all_map) / np.mean(all_map)
    )

    ################################
    # Final hypotension predictors
    ################################

    for threshold in thresholds:

        result = hypotension[threshold]

        aut = result["aut"]
        duration = result["duration"]
        events = result["events"]

        features[f"AUT_{threshold}"] = aut

        features[f"hypo_dur_{threshold}"] = duration

        features[
            f"num_hypo_events_{threshold}"
        ] = len(events)

        features[
            f"len_hypo_event_avg_{threshold}"
        ] = np.mean(events) if events else 0.0

        if (
            surgical_duration_min is not None
            and surgical_duration_min > 0
        ):

            features[f"TWA_{threshold}"] = (
                aut / surgical_duration_min
            )

            features[f"hypo_fraction_{threshold}"] = (
                100 * duration / surgical_duration_min
            )

    return features




def compare_abp_predictors(
    sebastiano_blocks,
    jsqi_blocks,
    surgical_duration_min=None
):

    features_a = extract_validation_abp_features(
        sebastiano_blocks,
        surgical_duration_min
    )

    features_b = extract_validation_abp_features(
        jsqi_blocks,
        surgical_duration_min
    )

    comparison = pd.DataFrame({
        "Sebastiano": features_a,
        "jSQI": features_b
    })

    comparison["Difference"] = (
        comparison["jSQI"]
        - comparison["Sebastiano"]
    )

    denominator = comparison["Sebastiano"].replace(
        0, np.nan
    )

    comparison["Difference_pct"] = (
        100 * comparison["Difference"]
        / denominator
    )

    comparison.index.name = "Feature"

    print("\nABP predictor comparison:")
    print(comparison.round(4).to_string())

    comparison.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_predictor_comparison.csv"
        )
    )

    return comparison



def inspect_individual_jsqi_criteria(
    blocks,
    df_quality,
    duration_sec=20
):

    quality = df_quality.copy()

    grouped = quality.groupby(
        ["block_id", "run_id"],
        sort=False
    )

    # Reproduce original jSQI metric alignment
    quality["Delta_SBP"] = (
        grouped["SBP"].diff().abs()
    )

    quality["Delta_DBP"] = (
        grouped["DBP"].diff(-1).abs()
    )

    quality["Delta_period_sec"] = (
        grouped["BeatPeriod_sec"].diff().abs()
    )

    criteria = {
        "Q1_Pressure": {
            "metrics": ["SBP", "DBP"],
            "thresholds": [20, 300],
            "ylabel": "Pressure (mmHg)"
        },

        "Q2_MAP": {
            "metrics": ["MAP"],
            "thresholds": [30, 200],
            "ylabel": "MAP (mmHg)"
        },

        "Q3_HR": {
            "metrics": ["HR"],
            "thresholds": [20, 200],
            "ylabel": "Heart rate (bpm)"
        },

        "Q4_PP": {
            "metrics": ["PP"],
            "thresholds": [20],
            "ylabel": "Pulse pressure (mmHg)"
        },

        "Q5_Delta_SBP": {
            "metrics": ["Delta_SBP"],
            "thresholds": [20],
            "ylabel": "SBP difference (mmHg)"
        },

        "Q6_Delta_DBP": {
            "metrics": ["Delta_DBP"],
            "thresholds": [20],
            "ylabel": "DBP difference (mmHg)"
        },

        "Q7_Delta_period": {
            "metrics": ["Delta_period_sec"],
            "thresholds": [0.5],
            "ylabel": "Period difference (s)"
        },

        "Q8_Delta_onset_pressure": {
            "metrics": ["Delta_onset_pressure"],
            "thresholds": [20],
            "ylabel": "Onset pressure difference (mmHg)"
        },

        "Q9_Noise": {
            "metrics": ["mean_dyneg"],
            "thresholds": [-3],
            "ylabel": "mmHg/sample at 125 Hz"
        }
    }

    criterion_names = list(criteria)
    records = []

    for criterion, config in tqdm(
        criteria.items(),
        total=len(criteria),
        desc="Individual jSQI assessment"
    ):

        rejected = quality[quality[criterion]].copy()

        if rejected.empty:
            print(f"No rejected beats: {criterion}")
            continue

        ################################
        # Select a representative example
        ################################

        # Prefer beats rejected exclusively
        # by the selected criterion
        exclusive = rejected[
            rejected[criterion_names].sum(axis=1) == 1
        ]

        if not exclusive.empty:
            candidates = exclusive
            selection = "Exclusive rejection"
        else:
            candidates = rejected
            selection = "Overlapping rejection"

        # Select a middle candidate rather than
        # automatically selecting the most extreme
        example = candidates.iloc[
            len(candidates) // 2
        ]

        block_id = int(example["block_id"])
        block = blocks[block_id]

        raw = block["signal"]
        fs = block["fs"]

        center = int(
            (example["native_start"]
             + example["native_end"]) / 2
        )

        half = int(duration_sec * fs / 2)

        start = max(0, center - half)
        end = min(len(raw), center + half)

        t = np.arange(start, end) / fs

        ################################
        # Identify all overlapping beats
        ################################

        local = quality[
            (quality["block_id"] == block_id) &
            (quality["native_end"] > start) &
            (quality["native_start"] < end)
        ]

        rejected_mask = np.zeros(
            end - start, dtype=bool
        )

        assessed_mask = np.zeros(
            end - start, dtype=bool
        )

        fig, axes = plt.subplots(
            3, 1,
            figsize=(16, 10),
            sharex=True
        )

        ################################
        # Panel A: Original ABP
        ################################

        axes[0].plot(
            t,
            raw[start:end],
            color="steelblue",
            linewidth=0.8
        )

        axes[0].set_title(
            "Original calibrated ABP"
        )

        axes[0].set_ylabel("Pressure (mmHg)")

        ################################
        # Panel B: Criterion measurements
        ################################

        colors = ["steelblue", "darkorange"]

        for _, row in local.iterrows():

            a = max(
                start, int(row["native_start"])
            )

            b = min(
                end, int(row["native_end"])
            )

            assessed_mask[
                a-start:b-start
            ] = True

            is_bad = bool(row[criterion])

            if is_bad:

                rejected_mask[
                    a-start:b-start
                ] = True

                for ax in axes[:2]:

                    ax.axvspan(
                        a / fs,
                        b / fs,
                        color="red",
                        alpha=0.15
                    )

            for i, metric in enumerate(
                config["metrics"]
            ):

                if pd.notna(row[metric]):

                    axes[1].hlines(
                        row[metric],
                        a / fs,
                        b / fs,
                        color=colors[i],
                        linewidth=1.8
                    )

        # Metric legend
        for i, metric in enumerate(
            config["metrics"]
        ):

            axes[1].plot(
                [], [],
                color=colors[i],
                label=metric
            )

        # Display original jSQI thresholds
        for threshold in config["thresholds"]:

            axes[1].axhline(
                threshold,
                color="red",
                linestyle="--",
                linewidth=1.2,
                label=f"Threshold: {threshold}"
            )

        axes[1].set_title(
            f"Individual assessment: {criterion}"
        )

        axes[1].set_ylabel(
            config["ylabel"]
        )

        axes[1].legend(loc="best")

        ################################
        # Panel C: Individual rejection
        ################################

        original = raw[start:end].copy()
        cleaned = original.copy()

        cleaned[rejected_mask] = np.nan

        axes[2].plot(
            t,
            cleaned,
            color="steelblue",
            linewidth=0.8
        )

        finite = np.isfinite(original)

        rejected_count = (
            rejected_mask & finite
        ).sum()

        retention = (
            100 * np.isfinite(cleaned).sum()
            / finite.sum()
            if finite.any() else np.nan
        )

        axes[2].set_title(
            f"After individual criterion | "
            f"Finite sample retention: "
            f"{retention:.1f}%"
        )

        axes[2].set_ylabel("Pressure (mmHg)")
        axes[2].set_xlabel(
            "Block elapsed time (s)"
        )

        ################################
        # Show unassessed waveform regions
        ################################

        unassessed = ~assessed_mask

        transitions = np.diff(
            np.r_[False, unassessed, False]
            .astype(int)
        )

        gap_starts = np.where(
            transitions == 1
        )[0]

        gap_ends = np.where(
            transitions == -1
        )[0]

        for a, b in zip(gap_starts, gap_ends):

            for ax in axes:

                ax.axvspan(
                    (start + a) / fs,
                    (start + b) / fs,
                    color="grey",
                    alpha=0.12
                )

        ################################
        # Figure formatting and export
        ################################

        for ax in axes:

            ax.set_xlim(start / fs, end / fs)
            ax.grid(alpha=0.2)

        # Identical ABP amplitude scales
        axes[2].set_ylim(axes[0].get_ylim())

        fig.suptitle(
            f"LOG_ID: {LOG_ID}\n"
            f"ABP | {criterion} | "
            f"Block {block_id} | {fs} Hz\n"
            f"{selection}",
            fontsize=12
        )

        fig.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            f"ABP_jSQI_{criterion}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        ################################
        # Record diagnostic information
        ################################

        record = {
            "LOG_ID": LOG_ID,
            "Criterion": criterion,
            "Block_ID": block_id,
            "Beat_ID": int(example["beat_id"]),
            "Selection": selection,
            "Rejected_beats_total": len(rejected),
            "Exclusive_rejected_beats": len(exclusive),
            "Example_start_sec": start / fs,
            "Example_end_sec": end / fs,
            "Example_rejected_samples": rejected_count,
            "Example_retention_pct": retention
        }

        for metric in config["metrics"]:
            record[metric] = example[metric]

        records.append(record)

        print(f"Exported: {path}")

    summary = pd.DataFrame(records)

    print("\nIndividual jSQI diagnostic summary:")
    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ABP_jSQI_individual_diagnostics.csv"
        ),
        index=False
    )

    return summary


def restrict_waveform_to_surgery(
    blocks,
    in_or,
    out_or
):

    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)

    # Convert MOVER local surgical timestamps to UTC
    if in_or.tzinfo is None:
        in_or = in_or.tz_localize(
            "America/Los_Angeles"
        )

    if out_or.tzinfo is None:
        out_or = out_or.tz_localize(
            "America/Los_Angeles"
        )

    in_or = in_or.tz_convert("UTC")
    out_or = out_or.tz_convert("UTC")

    if out_or <= in_or:
        raise ValueError("Invalid surgical timestamps")

    surgical_duration_min = (
        out_or - in_or
    ).total_seconds() / 60

    restricted = []

    for block in tqdm(
        blocks, desc="Intraoperative restriction"
    ):

        fs = block["fs"]
        signal = block["signal"]

        block_start = pd.Timestamp(
            block["timestamp"]
        )

        start = max(
            0,
            int(np.ceil(
                (in_or - block_start)
                .total_seconds() * fs
            ))
        )

        end = min(
            len(signal),
            int(np.ceil(
                (out_or - block_start)
                .total_seconds() * fs
            ))
        )

        # Exclude blocks outside the surgical period
        if start >= end:
            continue

        clipped = signal[start:end].copy()

        restricted.append({
            **block,

            "timestamp": (
                block_start
                + pd.to_timedelta(
                    start / fs, unit="s"
                )
            ),

            "signal": clipped,
            "duration_sec": len(clipped) / fs
        })

    original_duration = sum(
        len(b["signal"]) / b["fs"]
        for b in blocks
    )

    restricted_duration = sum(
        len(b["signal"]) / b["fs"]
        for b in restricted
    )

    finite_duration = sum(
        np.isfinite(b["signal"]).sum() / b["fs"]
        for b in restricted
    )

    print("\nIntraoperative waveform summary:")
    print(f"IN OR (UTC):  {in_or}")
    print(f"OUT OR (UTC): {out_or}")

    print(
        f"Surgical duration: "
        f"{surgical_duration_min:.2f} min"
    )

    print(
        f"Original blocks: {len(blocks)}"
    )

    print(
        f"Intraoperative blocks: {len(restricted)}"
    )

    print(
        f"Original sample duration: "
        f"{original_duration / 60:.2f} min"
    )

    print(
        f"Intraoperative sample duration: "
        f"{restricted_duration / 60:.2f} min"
    )

    print(
        f"Finite intraoperative sample duration: "
        f"{finite_duration / 60:.2f} min"
    )

    return restricted, surgical_duration_min



def prepare_abp_validation_candidates():

    df = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df["IN_OR_DTTM"] = pd.to_datetime(
        df["IN_OR_DTTM"]
    )

    df["OUT_OR_DTTM"] = pd.to_datetime(
        df["OUT_OR_DTTM"]
    )

    df_candidates = (
        df.groupby("LOG_ID")
        .agg(
            MRN=("MRN", "first"),
            IN_OR_DTTM=("IN_OR_DTTM", "first"),
            OUT_OR_DTTM=("OUT_OR_DTTM", "first"),
            waveform_files=("filename", "nunique"),
            recording_type=(
                "recording_type",
                lambda x: "+".join(
                    sorted(set(x.dropna()))
                )
            ),
            MRN_count=("MRN", "nunique"),
            in_or_count=("IN_OR_DTTM", "nunique"),
            out_or_count=("OUT_OR_DTTM", "nunique")
        )
        .reset_index()
    )

    # Exclude inconsistent surgical records
    df_candidates = df_candidates.loc[
        (df_candidates["MRN_count"] == 1)
        & (df_candidates["in_or_count"] == 1)
        & (df_candidates["out_or_count"] == 1)
    ].copy()

    df_candidates["surgical_duration_min"] = (
        df_candidates["OUT_OR_DTTM"]
        - df_candidates["IN_OR_DTTM"]
    ).dt.total_seconds() / 60

    df_candidates = df_candidates.loc[
        df_candidates["surgical_duration_min"] > 0
    ].copy()

    # Classify surgical duration
    df_candidates["duration_group"] = pd.cut(
        df_candidates["surgical_duration_min"],
        bins=[0, 60, 180, np.inf],
        labels=["Short", "Medium", "Long"],
        right=True,
        include_lowest=True
    )

    # Exclude the previously investigated LOG_ID
    df_candidates = df_candidates.loc[
        df_candidates["LOG_ID"] !=
        "33604777b94a49f4"
    ].copy()

    print("\nABP validation candidate pool:")

    print(
        f"Unique LOG_IDs: "
        f"{df_candidates['LOG_ID'].nunique():,}"
    )

    print(
        f"Unique patients: "
        f"{df_candidates['MRN'].nunique():,}"
    )

    print("\nRecording type and duration distribution:")

    print(
        pd.crosstab(
            df_candidates["recording_type"],
            df_candidates["duration_group"],
            margins=True
        ).to_string()
    )

    print("\nSurgical duration summary:")

    print(
        df_candidates["surgical_duration_min"]
        .describe()
        .round(2)
    )

    return df_candidates


def inspect_abp_channels(filepath):

    channels = set()

    with gzip.open(filepath, "rb") as f:

        for _, element in ET.iterparse(
            f, events=("start",)
        ):

            if element.tag.split("}")[-1] == "mg":

                channel = element.attrib.get("name")

                if channel in {"INVP1", "GE_ART"}:
                    channels.add(channel)

                if len(channels) == 2:
                    break

    return channels



def select_abp_validation_cohort(
    df_candidates,
    random_state=42
):

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    grouped = df_aligned.groupby("LOG_ID")

    targets = {
        ("INVP1", "Short"): 3,
        ("INVP1", "Medium"): 4,
        ("INVP1", "Long"): 3,
        ("GE_ART", "Short"): 3,
        ("GE_ART", "Medium"): 4,
        ("GE_ART", "Long"): 3
    }

    selected = []
    used_patients = set()
    inspected_channels = {}
    inspection_errors = []

    for (channel, duration_group), target in targets.items():

        pool = df_candidates.loc[
            df_candidates["duration_group"]
            == duration_group
        ].sample(
            frac=1,
            random_state=random_state
        )

        count = 0

        for row in tqdm(
            pool.itertuples(index=False),
            total=len(pool),
            desc=f"Selecting {channel} | {duration_group}"
        ):

            if row.MRN in used_patients:
                continue

            log_id = row.LOG_ID

            if log_id not in inspected_channels:

                files = (
                    grouped.get_group(log_id)
                    .drop_duplicates("filename")
                    .sort_values("waveform_start")
                )

                available = set()
                failed = False

                for file in files.itertuples(index=False):

                    try:
                        available.update(
                            inspect_abp_channels(
                                file.filepath
                            )
                        )

                    except Exception as e:

                        inspection_errors.append({
                            "LOG_ID": log_id,
                            "filename": file.filename,
                            "error": str(e)
                        })

                        failed = True

                    if len(available) == 2:
                        break

                inspected_channels[log_id] = (
                    available, failed
                )

            available, failed = inspected_channels[log_id]

            if channel not in available:
                continue

            record = row._asdict()

            record["validation_channel"] = channel

            record["available_abp_channels"] = (
                "+".join(sorted(available))
            )

            record["inspection_error"] = failed

            selected.append(record)

            used_patients.add(row.MRN)

            count += 1

            if count == target:
                break

        print(
            f"{channel} | {duration_group}: "
            f"{count}/{target} selected"
        )

    df_selected = pd.DataFrame(selected)

    if df_selected.empty:
        print("No validation candidates selected.")
        return df_selected

    print("\nSelected validation cohort:")

    print(
        df_selected[
            [
                "LOG_ID",
                "validation_channel",
                "available_abp_channels",
                "recording_type",
                "surgical_duration_min",
                "duration_group",
                "waveform_files"
            ]
        ].to_string(index=False)
    )

    print("\nValidation cohort distribution:")

    print(
        pd.crosstab(
            df_selected["validation_channel"],
            df_selected["duration_group"],
            margins=True
        ).to_string()
    )

    print(
        f"\nUnique LOG_IDs: "
        f"{df_selected['LOG_ID'].nunique()}"
    )

    print(
        f"Unique patients: "
        f"{df_selected['MRN'].nunique()}"
    )

    print(
        f"Inspected procedures: "
        f"{len(inspected_channels)}"
    )

    print(
        f"File inspection errors: "
        f"{len(inspection_errors)}"
    )

    return df_selected



def save_initial_abp_validation_cohort():

    validation_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "initial_20"
    )

    os.makedirs(validation_dir, exist_ok=True)

    path = os.path.join(
        validation_dir,
        "ABP_validation_cohort.parquet"
    )

    if os.path.exists(path):

        df_validation = pd.read_parquet(path)

        print("\nLoaded existing validation cohort:")
        print(f"LOG_IDs: {len(df_validation)}")

        return df_validation

    selected = {
        "INVP1": [
            "759317c513770c32",
            "00585ef339b09007",
            "19dfbe0c339eb252",
            "59999885b2c16828",
            "b8d342035c14f9f4",
            "6ba258f1aea872d3",
            "dbf55a1733062d64",
            "ba7a6239ff34b205",
            "d123e79a635b5825",
            "0a313cce5f8421fc"
        ],

        "GE_ART": [
            "f9bf0095d4d32cfe",
            "588a8094e5f86276",
            "eb73f06a5e866cc1",
            "8e29f82639888bd9",
            "093182c51e29abbf",
            "b2bf1cbd2e94edc5",
            "d4149ef67890634c",
            "b3e5eb9ad1980b39",
            "76566e8e7cbde451",
            "51515e8cbfa711c4"
        ]
    }

    records = [
        {
            "LOG_ID": log_id,
            "validation_channel": channel
        }
        for channel, ids in selected.items()
        for log_id in ids
    ]

    df_selected = pd.DataFrame(records)

    df_candidates = prepare_abp_validation_candidates()

    df_validation = df_selected.merge(
        df_candidates,
        on="LOG_ID",
        how="left",
        validate="one_to_one"
    )

    assert len(df_validation) == 20
    assert df_validation["MRN"].nunique() == 20
    assert df_validation["IN_OR_DTTM"].notna().all()
    assert df_validation["OUT_OR_DTTM"].notna().all()

    df_validation.to_parquet(
        path, index=False
    )

    print(f"\nValidation cohort saved: {path}")

    return df_validation


def run_initial_abp_validation(df_validation):

    global LOG_ID, OUTPUT_DIR

    import time

    validation_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "INVP1_MAP_consolidation"
    )

    os.makedirs(validation_dir, exist_ok=True)

    summary_path = os.path.join(
        validation_dir,
        "ABP_validation_summary.csv"
    )

    features_path = os.path.join(
        validation_dir,
        "ABP_validation_features.parquet"
    )

    criteria_path = os.path.join(
        validation_dir,
        "ABP_jSQI_criteria_summary.csv"
    )

    errors_path = os.path.join(
        validation_dir,
        "ABP_validation_errors.csv"
    )

    summary_records = []
    feature_records = []
    criteria_records = []
    error_records = []

    criteria = [
        "Q1_Pressure",
        "Q2_MAP",
        "Q3_HR",
        "Q4_PP",
        "Q5_Delta_SBP",
        "Q6_Delta_DBP",
        "Q7_Delta_period",
        "Q8_Delta_onset_pressure",
        "Q9_Noise"
    ]

    previous_log_id = LOG_ID
    previous_output_dir = OUTPUT_DIR

    try:

        for row in tqdm(
            df_validation.itertuples(index=False),
            total=len(df_validation),
            desc="Initial ABP validation",
            unit="procedure"
        ):

            start_time = time.perf_counter()

            LOG_ID = row.LOG_ID
            channel = row.validation_channel

            OUTPUT_DIR = os.path.join(
                validation_dir, LOG_ID
            )

            os.makedirs(
                OUTPUT_DIR, exist_ok=True
            )

            try:

                ################################
                # 1. Decode and reconstruct
                ################################

                df_segments = load_waveform_segments(
                    LOG_ID
                )

                blocks = reconstruct_waveform_blocks(
                    df_segments,
                    channel
                )

                ################################
                # 2. Restrict to surgical period
                ################################

                blocks, surgery_min = (
                    restrict_waveform_to_surgery(
                        blocks,
                        row.IN_OR_DTTM,
                        row.OUT_OR_DTTM
                    )
                )

                total_samples = sum(
                    len(b["signal"])
                    for b in blocks
                )

                finite_samples = sum(
                    np.isfinite(b["signal"]).sum()
                    for b in blocks
                )

                sampling_rates = sorted({
                    b["fs"] for b in blocks
                })

                ################################
                # 3. Assess structural overlaps
                ################################

                intervals = sorted([
                    (
                        pd.Timestamp(b["timestamp"]),
                        pd.Timestamp(b["timestamp"])
                        + pd.to_timedelta(
                            len(b["signal"]) / b["fs"],
                            unit="s"
                        )
                    )
                    for b in blocks
                ])

                overlap_sec = 0.0
                previous_end = None

                for a, b in intervals:

                    if previous_end is not None:

                        overlap_sec += max(
                            0.0,
                            (
                                min(previous_end, b) - a
                            ).total_seconds()
                        )

                    previous_end = (
                        b if previous_end is None
                        else max(previous_end, b)
                    )

                ################################
                # 4. Extract candidate beats
                ################################

                beat_tables = []

                for block_id, block in enumerate(
                    blocks
                ):

                    beats = extract_abp_beat_features(
                        block["signal"],
                        block["fs"]
                    )

                    if not beats.empty:

                        beats.insert(
                            0, "block_id", block_id
                        )

                        beat_tables.append(beats)

                df_beats = (
                    pd.concat(
                        beat_tables,
                        ignore_index=True
                    )
                    if beat_tables
                    else pd.DataFrame()
                )

                ################################
                # 5. Apply jSQI
                ################################

                if not df_beats.empty:

                    df_quality = assess_abp_jsqi(
                        df_beats
                    )

                else:

                    df_quality = pd.DataFrame()

                total_beats = len(df_quality)

                rejected_beats = (
                    int(df_quality["Final_bad"].sum())
                    if total_beats else 0
                )

                accepted_beats = (
                    total_beats - rejected_beats
                )

                ################################
                # 6. Record individual criteria
                ################################

                for criterion in criteria + [
                    "Combined_bad",
                    "Isolated_good_beat",
                    "Insufficient_onsets",
                    "Final_bad"
                ]:

                    rejected = (
                        int(
                            df_quality[criterion].sum()
                        )
                        if total_beats else 0
                    )

                    criteria_records.append({
                        "LOG_ID": LOG_ID,
                        "channel": channel,
                        "criterion": criterion,
                        "total_beats": total_beats,
                        "rejected_beats": rejected,
                        "rejected_pct": (
                            100 * rejected / total_beats
                            if total_beats else np.nan
                        )
                    })

                ################################
                # 7. Apply beat masks
                ################################

                quality_blocks = []

                assessed_samples = 0
                accepted_samples = 0

                for block_id, block in enumerate(
                    blocks
                ):

                    raw = block["signal"]

                    assessed = np.zeros(
                        len(raw), dtype=bool
                    )

                    accepted = np.zeros(
                        len(raw), dtype=bool
                    )

                    if total_beats:

                        local = df_quality.loc[
                            df_quality["block_id"]
                            == block_id
                        ]

                        for beat in local.itertuples(
                            index=False
                        ):

                            a = int(beat.native_start)
                            b = int(beat.native_end)

                            assessed[a:b] = True

                            if not beat.Final_bad:
                                accepted[a:b] = True

                    finite = np.isfinite(raw)

                    assessed &= finite
                    accepted &= finite

                    cleaned = np.full(
                        len(raw), np.nan
                    )

                    cleaned[accepted] = raw[accepted]

                    assessed_samples += assessed.sum()
                    accepted_samples += accepted.sum()

                    quality_blocks.append({
                        **block,
                        "filtered": cleaned
                    })

                ################################
                # 8. Postprocessing
                ################################

                processed = postprocess_abp_blocks(
                    quality_blocks
                )


                df_map = consolidate_abp_map_timeseries(
                    processed,
                    min_coverage=0.90,
                    allowed_channels=("INVP1",)
                )

                df_map.to_parquet(
                    os.path.join(
                        OUTPUT_DIR,
                        f"{LOG_ID}_consolidated_MAP_1s.parquet"
                    ),
                    index=False
                )

                final_samples = sum(
                    np.isfinite(
                        b["filtered"]
                    ).sum()
                    for b in processed
                )

                ################################
                # 9. Calculate valid MAP coverage
                ################################

                valid_map_sec = 0.0

                for block in processed:

                    fs = block["fs"]

                    map_signal = (
                        pd.Series(
                            block["filtered"]
                        )
                        .rolling(
                            window=int(2 * fs),
                            min_periods=int(2 * fs)
                        )
                        .mean()
                        .to_numpy(copy=True)
                    )

                    valid_map = (
                        np.isfinite(map_signal)
                        & (map_signal >= 20)
                        & (map_signal <= 200)
                    )

                    valid_map_sec += (
                        valid_map.sum() / fs
                    )

                ################################
                # 10. Extract all 15 predictors
                ################################

                features = (
                    extract_validation_abp_features(
                        processed,
                        surgical_duration_min=surgery_min
                    )
                )

                available_features = sum(
                    pd.notna(v)
                    for v in features.values()
                )

                ################################
                # 11. Validation status
                ################################

                if total_samples == 0:
                    status = "No_intraoperative_ABP"

                elif finite_samples == 0:
                    status = "No_finite_samples"

                elif total_beats == 0:
                    status = "No_candidate_beats"

                elif valid_map_sec == 0:
                    status = "No_valid_MAP"

                elif overlap_sec > 0:
                    status = "Review_overlap"

                else:
                    status = "Processed"

                ################################
                # 12. Record validation results
                ################################

                summary_records.append({
                    "LOG_ID": LOG_ID,
                    "channel": channel,
                    "duration_group": row.duration_group,
                    "surgery_minutes": surgery_min,

                    "sampling_rates": ",".join(
                        str(fs) for fs in sampling_rates
                    ),

                    "reconstructed_blocks": len(blocks),
                    "structural_overlap_sec": overlap_sec,

                    "total_samples": total_samples,
                    "finite_samples": finite_samples,

                    "invalid_samples":
                        total_samples - finite_samples,

                    "invalid_pct": (
                        100 * (
                            total_samples - finite_samples
                        ) / total_samples
                        if total_samples else np.nan
                    ),

                    "candidate_beats": total_beats,
                    "accepted_beats": accepted_beats,
                    "rejected_beats": rejected_beats,

                    "beat_rejection_pct": (
                        100 * rejected_beats / total_beats
                        if total_beats else np.nan
                    ),

                    "assessed_samples": assessed_samples,

                    "unassessed_finite_samples":
                        finite_samples - assessed_samples,

                    "jsqi_accepted_samples":
                        accepted_samples,

                    "postprocessing_rejected_samples":
                        accepted_samples - final_samples,

                    "final_samples": final_samples,

                    "final_retention_pct": (
                        100 * final_samples / total_samples
                        if total_samples else np.nan
                    ),

                    "valid_MAP_minutes":
                        valid_map_sec / 60,

                    "MAP_coverage_pct":
                        100 * valid_map_sec
                        / (surgery_min * 60),

                    "available_predictors":
                        available_features,

                    "processing_time_sec":
                        time.perf_counter() - start_time,

                    "status": status
                })

                feature_records.append({
                    "LOG_ID": LOG_ID,
                    "channel": channel,
                    "surgery_minutes": surgery_min,
                    "status": status,

                    "MAP_coverage_pct":
                        100 * valid_map_sec
                        / (surgery_min * 60),

                    **features
                })

                print(
                    f"\n{LOG_ID} | {channel} | "
                    f"{status} | "
                    f"{available_features}/15 predictors"
                )

            except Exception as e:

                error_records.append({
                    "LOG_ID": LOG_ID,
                    "channel": channel,
                    "error": str(e)
                })

                print(f"\nERROR: {LOG_ID}: {e}")

            ################################
            # Save checkpoint after each LOG_ID
            ################################

            pd.DataFrame(
                summary_records
            ).to_csv(
                summary_path, index=False
            )

            pd.DataFrame(
                feature_records
            ).to_parquet(
                features_path, index=False
            )

            pd.DataFrame(
                criteria_records
            ).to_csv(
                criteria_path, index=False
            )

            pd.DataFrame(
                error_records,
                columns=["LOG_ID", "channel", "error"]
            ).to_csv(
                errors_path, index=False
            )

    finally:

        LOG_ID = previous_log_id
        OUTPUT_DIR = previous_output_dir

    df_summary = pd.DataFrame(summary_records)

    print("\nInitial ABP validation completed.")

    if not df_summary.empty:

        print(
            df_summary[
                [
                    "LOG_ID",
                    "channel",
                    "sampling_rates",
                    "beat_rejection_pct",
                    "final_retention_pct",
                    "MAP_coverage_pct",
                    "structural_overlap_sec",
                    "available_predictors",
                    "status"
                ]
            ].round(3).to_string(index=False)
        )

        print("\nValidation status:")
        print(df_summary["status"].value_counts())

    print(f"\nProcessing errors: {len(error_records)}")

    return df_summary



def inspect_ge_art_raw(df_segments, log_id):

    df = df_segments.loc[
        df_segments["channel"] == "GE_ART"
    ].copy()

    if df.empty:
        print("No GE_ART segments found.")
        return

    raw = np.concatenate(
        df["raw_values"].tolist()
    )

    calibrated = np.concatenate([
        np.asarray(row.raw_values, dtype=float)
        * row.gain_corrected + row.offset
        for row in df.itertuples(index=False)
    ])

    ################################
    # 1. Digital sample distribution
    ################################

    print("\nGE_ART raw sample summary:")

    print(f"Total samples: {len(raw):,}")
    print(f"Unique digital values: {len(np.unique(raw)):,}")
    print(f"Minimum: {raw.min()}")
    print(f"Maximum: {raw.max()}")
    print(f"Mean: {raw.mean():.4f}")
    print(f"SD: {raw.std():.4f}")

    for value in [-32768, -32767, 0]:

        count = np.sum(raw == value)

        print(
            f"Digital value {value}: "
            f"{count:,} "
            f"({100 * count / len(raw):.4f}%)"
        )

    print("\n20 most frequent digital values:")

    print(
        pd.Series(raw)
        .value_counts()
        .head(20)
    )

    ################################
    # 2. Calibration parameters
    ################################

    print("\nCalibration parameters:")

    print(
        df[
            [
                "sample_rate_hz",
                "gain_original",
                "gain_corrected",
                "offset"
            ]
        ].drop_duplicates().to_string(index=False)
    )

    ################################
    # 3. Calibrated pressure summary
    ################################

    print("\nCalibrated pressure percentiles (mmHg):")

    percentiles = [0, 1, 5, 25, 50, 75, 95, 99, 100]

    for p, value in zip(
        percentiles,
        np.percentile(calibrated, percentiles)
    ):

        print(f"P{p:03d}: {value:.4f}")

    print("\nCalibrated pressure distribution:")

    conditions = {
        "Below 0 mmHg": calibrated < 0,
        "0 to 10 mmHg": (
            (calibrated >= 0)
            & (calibrated < 10)
        ),
        "10 to 20 mmHg": (
            (calibrated >= 10)
            & (calibrated < 20)
        ),
        "20 to 300 mmHg": (
            (calibrated >= 20)
            & (calibrated <= 300)
        ),
        "Above 300 mmHg": calibrated > 300
    }

    for name, mask in conditions.items():

        print(
            f"{name}: {mask.sum():,} "
            f"({100 * mask.mean():.4f}%)"
        )

    ################################
    # 4. Plot original waveform
    ################################

    fs = float(df["sample_rate_hz"].iloc[0])

    fig, axes = plt.subplots(
        4, 1, figsize=(16, 12)
    )

    # Overview using sequential sample time
    stride = max(1, len(raw) // 200000)

    t = np.arange(
        0, len(raw), stride
    ) / fs / 60

    axes[0].plot(
        t, raw[::stride], linewidth=0.5
    )

    axes[0].set_title("Original digital waveform")
    axes[0].set_ylabel("Digital value")
    axes[0].set_xlabel("Sequential sample time (min)")

    axes[1].plot(
        t, calibrated[::stride], linewidth=0.5
    )

    axes[1].set_title("Calibrated pressure waveform")
    axes[1].set_ylabel("Pressure (mmHg)")
    axes[1].set_xlabel("Sequential sample time (min)")

    # First 10 seconds
    n = min(len(raw), int(10 * fs))
    t_zoom = np.arange(n) / fs

    axes[2].plot(
        t_zoom, calibrated[:n]
    )

    axes[2].set_title("Calibrated waveform: first 10 seconds")
    axes[2].set_ylabel("Pressure (mmHg)")
    axes[2].set_xlabel("Time (sec)")

    # Digital sample distribution
    axes[3].hist(raw, bins=100)
    axes[3].set_yscale("log")
    axes[3].set_title("Original digital sample distribution")
    axes[3].set_xlabel("Digital value")
    axes[3].set_ylabel("Frequency (log scale)")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"GE_ART raw waveform investigation | {log_id}"
    )

    plt.tight_layout()

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "GE_ART_investigation",
        log_id
    )

    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(
        output_dir,
        f"{log_id}_GE_ART_raw_diagnostics.png"
    )

    fig.savefig(
        path, dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nExported: {path}")



def inspect_ge_art_frequency(df_segments, log_id):

    from scipy.signal import welch

    df = df_segments.loc[
        df_segments["channel"] == "GE_ART"
    ].copy()

    if df.empty:
        return

    fs = float(df["sample_rate_hz"].iloc[0])

    # Inspect the first 10 seconds
    raw = np.concatenate(
        df["raw_values"].tolist()
    ).astype(float)

    raw = raw[:int(10 * fs)]

    ################################
    # Correlation and sample pattern
    ################################

    lag1 = np.corrcoef(
        raw[:-1], raw[1:]
    )[0, 1]

    lag2 = np.corrcoef(
        raw[:-2], raw[2:]
    )[0, 1]

    even = raw[0::2]
    odd = raw[1::2]

    print("\nGE_ART frequency investigation:")
    print(f"LOG_ID: {log_id}")
    print(f"Sampling frequency: {fs} Hz")

    print(f"Lag 1 correlation: {lag1:.4f}")
    print(f"Lag 2 correlation: {lag2:.4f}")

    print(f"Even sample mean: {even.mean():.4f}")
    print(f"Odd sample mean: {odd.mean():.4f}")

    print("\nFirst 40 digital samples:")
    print(raw[:40].astype(int))

    ################################
    # Power spectral density
    ################################

    frequencies, power = welch(
        raw,
        fs=fs,
        nperseg=min(1024, len(raw))
    )

    dominant_idx = np.argmax(power[1:]) + 1

    dominant_frequency = frequencies[
        dominant_idx
    ]

    nyquist_power_pct = (
        100
        * power[frequencies >= 0.9 * fs / 2].sum()
        / power.sum()
        if power.sum() > 0 else np.nan
    )

    print(
        f"Dominant frequency: "
        f"{dominant_frequency:.4f} Hz"
    )

    print(
        f"Power between 81 and 90 Hz: "
        f"{nyquist_power_pct:.4f}%"
    )

    ################################
    # Diagnostic visualisation
    ################################

    fig, axes = plt.subplots(
        4, 1, figsize=(16, 12)
    )

    # First 0.2 seconds with individual samples
    n = int(0.2 * fs)

    axes[0].plot(
        np.arange(n) / fs,
        raw[:n],
        marker="o",
        markersize=4
    )

    axes[0].set_title(
        "Original digital samples: first 0.2 seconds"
    )

    axes[0].set_ylabel("Digital value")
    axes[0].set_xlabel("Time (sec)")

    # Odd and even indexed samples
    axes[1].plot(
        np.arange(0, len(raw), 2) / fs,
        even,
        label="Even indexed samples"
    )

    axes[1].plot(
        np.arange(1, len(raw), 2) / fs,
        odd,
        label="Odd indexed samples"
    )

    axes[1].set_title(
        "Odd and even sample sequences"
    )

    axes[1].set_ylabel("Digital value")
    axes[1].set_xlabel("Time (sec)")
    axes[1].legend()

    # Adjacent pair mean: diagnostic only
    n_pairs = min(len(even), len(odd))

    pair_mean = (
        even[:n_pairs] + odd[:n_pairs]
    ) / 2

    axes[2].plot(
        (2 * np.arange(n_pairs) + 0.5) / fs,
        pair_mean
    )

    axes[2].set_title(
        "Adjacent sample average (diagnostic only)"
    )

    axes[2].set_ylabel("Digital value")
    axes[2].set_xlabel("Time (sec)")

    # Power spectral density
    axes[3].semilogy(
        frequencies,
        power + np.finfo(float).tiny
    )

    axes[3].axvline(
        dominant_frequency,
        color="red",
        linestyle="--",
        label=f"Peak: {dominant_frequency:.2f} Hz"
    )

    axes[3].set_title("Power spectral density")
    axes[3].set_xlabel("Frequency (Hz)")
    axes[3].set_ylabel("Power / Hz")
    axes[3].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"GE_ART frequency investigation | {log_id}"
    )

    plt.tight_layout()

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "GE_ART_investigation",
        log_id
    )

    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(
        output_dir,
        f"{log_id}_GE_ART_frequency_diagnostics.png"
    )

    fig.savefig(
        path, dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nExported: {path}")


def inspect_ge_art_recoverability(
    df_segments,
    log_id
):

    from scipy.signal import butter, sosfiltfilt

    df = df_segments.loc[
        df_segments["channel"] == "GE_ART"
    ].copy()

    if df.empty:
        return

    fs = float(df["sample_rate_hz"].iloc[0])
    gain = float(df["gain_corrected"].iloc[0])
    offset = float(df["offset"].iloc[0])

    raw = np.concatenate(
        df["raw_values"].tolist()
    ).astype(float)

    # Diagnostic inspection: first 20 seconds
    raw = raw[:int(20 * fs)]

    calibrated = raw * gain + offset

    ################################
    # Separate alternating samples
    ################################

    even = calibrated[0::2]
    odd = calibrated[1::2]

    n_pairs = min(len(even), len(odd))

    pair_mean = (
        even[:n_pairs] + odd[:n_pairs]
    ) / 2

    ################################
    # Diagnostic low pass filtering
    ################################

    sos = butter(
        4,
        30,
        btype="lowpass",
        fs=fs,
        output="sos"
    )

    lowpass = sosfiltfilt(
        sos, calibrated
    )

    ################################
    # Print pressure statistics
    ################################

    signals = {
        "Original": calibrated,
        "Even samples": even,
        "Odd samples": odd,
        "Pair average": pair_mean,
        "Lowpass 30 Hz": lowpass
    }

    print(f"\nGE_ART recoverability: {log_id}")

    records = []

    for name, signal in signals.items():

        records.append({
            "Signal": name,
            "Min": np.min(signal),
            "P5": np.percentile(signal, 5),
            "Median": np.median(signal),
            "P95": np.percentile(signal, 95),
            "Max": np.max(signal),
            "SD": np.std(signal)
        })

    print(
        pd.DataFrame(records)
        .round(3)
        .to_string(index=False)
    )

    ################################
    # Diagnostic figures
    ################################

    fig, axes = plt.subplots(
        5, 1,
        figsize=(16, 14),
        sharex=True
    )

    t = np.arange(len(calibrated)) / fs

    axes[0].plot(t, calibrated)
    axes[0].set_title("Original calibrated GE_ART")

    axes[1].plot(t[0::2], even)
    axes[1].set_title("Even indexed samples")

    axes[2].plot(t[1::2], odd)
    axes[2].set_title("Odd indexed samples")

    axes[3].plot(
        (2 * np.arange(n_pairs) + 0.5) / fs,
        pair_mean
    )

    axes[3].set_title(
        "Adjacent sample average (diagnostic only)"
    )

    axes[4].plot(t, lowpass)

    axes[4].set_title(
        "Lowpass 30 Hz (diagnostic only)"
    )

    for ax in axes:

        ax.set_ylabel("Pressure (mmHg)")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Sequential time (sec)")

    fig.suptitle(
        f"GE_ART recoverability | LOG_ID: {log_id}"
    )

    plt.tight_layout()

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "GE_ART_investigation",
        log_id
    )

    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(
        output_dir,
        f"{log_id}_GE_ART_recoverability.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nExported: {path}")




def inspect_ge_art_batch(df_validation):

    records = []

    df_selected = df_validation.loc[
        df_validation["validation_channel"] == "GE_ART"
    ]

    for row in tqdm(
        df_selected.itertuples(index=False),
        total=len(df_selected),
        desc="GE_ART integrity assessment"
    ):

        df_segments = load_waveform_segments(
            row.LOG_ID
        )

        df = df_segments.loc[
            df_segments["channel"] == "GE_ART"
        ]

        for segment in df.itertuples(index=False):

            raw = np.asarray(
                segment.raw_values,
                dtype=float
            )

            if len(raw) < 3:
                continue

            fs = segment.sample_rate_hz

            calibrated = (
                raw * segment.gain_corrected
                + segment.offset
            )

            # Consecutive sample correlation
            lag1 = np.nan

            if (
                np.std(raw[:-1]) > 0
                and np.std(raw[1:]) > 0
            ):

                lag1 = np.corrcoef(
                    raw[:-1], raw[1:]
                )[0, 1]

            # Correlation at two sample intervals
            lag2 = np.nan

            if (
                np.std(raw[:-2]) > 0
                and np.std(raw[2:]) > 0
            ):

                lag2 = np.corrcoef(
                    raw[:-2], raw[2:]
                )[0, 1]

            records.append({
                "LOG_ID": row.LOG_ID,
                "filename": segment.filename,
                "timestamp": segment.timestamp,
                "fs": fs,
                "samples": len(raw),
                "duration_sec": len(raw) / fs,

                "raw_min": raw.min(),
                "raw_max": raw.max(),
                "raw_mean": raw.mean(),
                "raw_sd": raw.std(),

                "lag1": lag1,
                "lag2": lag2,

                "saturation_pct": (
                    100 * np.mean(
                        (raw == 2047)
                        | (raw == -2048)
                    )
                ),

                "pressure_median":
                    np.median(calibrated),

                "pressure_min":
                    calibrated.min(),

                "pressure_max":
                    calibrated.max(),

                "pressure_range":
                    np.ptp(calibrated),

                "near_zero_pct": (
                    100 * np.mean(
                        np.abs(calibrated) < 5
                    )
                ),

                "physiological_range_pct": (
                    100 * np.mean(
                        (calibrated >= 20)
                        & (calibrated <= 300)
                    )
                )
            })

    df_integrity = pd.DataFrame(records)

    # Diagnostic flags, not SQA rejection rules
    df_integrity["alternating_pattern"] = (
        (df_integrity["lag1"] <= -0.95)
        & (df_integrity["lag2"] >= 0.95)
    )

    df_integrity["near_zero_segment"] = (
        df_integrity["near_zero_pct"] >= 95
    )

    df_integrity["saturated_segment"] = (
        df_integrity["saturation_pct"] > 0
    )

    df_summary = (
        df_integrity.groupby("LOG_ID")
        .agg(
            segments=("samples", "size"),

            recorded_minutes=(
                "duration_sec",
                lambda x: x.sum() / 60
            ),

            alternating_pct=(
                "alternating_pattern",
                lambda x: 100 * x.mean()
            ),

            near_zero_pct=(
                "near_zero_segment",
                lambda x: 100 * x.mean()
            ),

            saturated_pct=(
                "saturated_segment",
                lambda x: 100 * x.mean()
            ),

            median_lag1=("lag1", "median"),
            median_lag2=("lag2", "median"),

            median_pressure=(
                "pressure_median", "median"
            ),

            median_pressure_range=(
                "pressure_range", "median"
            )
        )
        .reset_index()
    )

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "GE_ART_investigation"
    )

    os.makedirs(output_dir, exist_ok=True)

    df_integrity.to_parquet(
        os.path.join(
            output_dir,
            "GE_ART_segment_integrity.parquet"
        ),
        index=False
    )

    df_summary.to_csv(
        os.path.join(
            output_dir,
            "GE_ART_integrity_summary.csv"
        ),
        index=False
    )

    print("\nGE_ART integrity summary:")

    print(
        df_summary.round(3)
        .to_string(index=False)
    )

    return df_integrity, df_summary


def verify_ge_art_decoding(log_id):

    import base64
    import gzip
    import xml.etree.ElementTree as ET

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files = (
        df_aligned.loc[
            df_aligned["LOG_ID"] == log_id
        ]
        .drop_duplicates("filename")
    )

    def set_bit(v, index, x):

        mask = 1 << index
        v &= ~mask

        if x:
            v |= mask

        return v

    compared_segments = 0
    compared_samples = 0
    mismatch_samples = 0
    odd_byte_payloads = 0

    original_examples = []
    numpy_examples = []

    for row in tqdm(
        df_files.itertuples(index=False),
        total=len(df_files),
        desc="Verifying GE_ART decoding"
    ):

        with gzip.open(row.filepath, "rb") as f:

            root = ET.parse(f).getroot()

        for mg in root.iter():

            if mg.tag.split("}")[-1] != "mg":
                continue

            if mg.attrib.get("name") != "GE_ART":
                continue

            fields = {
                m.attrib.get("name"): m.text
                for m in mg
            }

            if not fields.get("Wave"):
                continue

            wave = base64.b64decode(
                fields["Wave"]
            )

            if len(wave) % 2 != 0:
                odd_byte_payloads += 1
                continue

            ################################
            # Original MOVER implementation
            ################################

            original = []

            for i in range(0, len(wave) - 1, 2):

                t = wave[i] + wave[i + 1] * 256

                t = (
                    set_bit(t, 15, 0)
                    + (-32768) * (t >> 15)
                )

                original.append(t)

            original = np.asarray(
                original, dtype=np.int16
            )

            ################################
            # Our NumPy implementation
            ################################

            numpy_decoded = np.frombuffer(
                wave,
                dtype="<i2"
            )

            ################################
            # Compare
            ################################

            compared_segments += 1
            compared_samples += len(original)

            mismatch_samples += np.sum(
                original != numpy_decoded
            )

            if not original_examples:

                original_examples = (
                    original[:20].tolist()
                )

                numpy_examples = (
                    numpy_decoded[:20].tolist()
                )

    print("\nGE_ART decoder verification")
    print(f"LOG_ID: {log_id}")

    print(
        f"Compared segments: "
        f"{compared_segments:,}"
    )

    print(
        f"Compared samples: "
        f"{compared_samples:,}"
    )

    print(
        f"Mismatched samples: "
        f"{mismatch_samples:,}"
    )

    print(
        f"Odd byte payloads skipped: "
        f"{odd_byte_payloads:,}"
    )

    if compared_samples > 0:

        print(
            f"Agreement: "
            f"{100 * (1 - mismatch_samples / compared_samples):.6f}%"
        )

    print("\nOriginal decoder:")
    print(original_examples)

    print("\nNumPy decoder:")
    print(numpy_examples)



def inspect_waveform_channel_distribution(df_files):

    records = []

    grouped = df_files.groupby(
        ["dataset_part", "recording_type"]
    )

    for (part, recording_type), group in grouped:

        sampled = group.sample(
            n=min(10, len(group)),
            random_state=42
        )

        for row in tqdm(
            sampled.itertuples(index=False),
            total=len(sampled),
            desc=f"{part} | {recording_type}"
        ):

            channels = set()

            with gzip.open(row.filepath, "rb") as f:

                for _, element in ET.iterparse(
                    f, events=("end",)
                ):

                    if element.tag.split("}")[-1] == "mg":

                        channel = element.attrib.get("name")

                        if channel:
                            channels.add(channel)

                        element.clear()

            for channel in sorted(channels):

                records.append({
                    "dataset_part": part,
                    "recording_type": recording_type,
                    "filename": row.filename,
                    "channel": channel
                })

    df_channels = pd.DataFrame(records)

    print("\nDetected waveform channels:")

    print(
        df_channels.groupby(
            [
                "dataset_part",
                "recording_type",
                "channel"
            ]
        )["filename"]
        .nunique()
        .unstack(fill_value=0)
        .to_string()
    )

    return df_channels



def inspect_ip_channel_integrity(df_validation):

    records = []

    selected = df_validation.loc[
        df_validation["validation_channel"] == "GE_ART"
    ]

    for row in tqdm(
        selected.itertuples(index=False),
        total=len(selected),
        desc="IP channel integrity"
    ):

        df_segments = load_waveform_segments(
            row.LOG_ID
        )

        df_ip = df_segments.loc[
            df_segments["channel"].isin(
                ["GE_ART", "GE_ECG"]
            )
        ]

        for segment in df_ip.itertuples(index=False):

            raw = np.asarray(
                segment.raw_values,
                dtype=float
            )

            if len(raw) < 3:
                continue

            def correlation(lag):

                a = raw[:-lag]
                b = raw[lag:]

                if a.std() == 0 or b.std() == 0:
                    return np.nan

                return np.corrcoef(a, b)[0, 1]

            lag1 = correlation(1)
            lag2 = correlation(2)

            records.append({
                "LOG_ID": row.LOG_ID,
                "filename": segment.filename,
                "timestamp": segment.timestamp,
                "channel": segment.channel,
                "fs": segment.sample_rate_hz,

                "samples": len(raw),
                "raw_min": raw.min(),
                "raw_max": raw.max(),
                "raw_median": np.median(raw),
                "raw_sd": raw.std(),

                "lag1": lag1,
                "lag2": lag2,

                "alternating_pattern": (
                    lag1 <= -0.95
                    and lag2 >= 0.95
                ),

                "flatline": np.ptp(raw) == 0,

                "saturation_pct": (
                    100 * np.mean(
                        (raw == 2047)
                        | (raw == -2048)
                    )
                ),

                "sentinel_pct": (
                    100 * np.mean(
                        (raw == -32767)
                        | (raw == -32768)
                    )
                )
            })

    df_integrity = pd.DataFrame(records)

    df_summary = (
        df_integrity.groupby(
            ["LOG_ID", "channel"]
        )
        .agg(
            segments=("samples", "size"),

            median_lag1=("lag1", "median"),
            median_lag2=("lag2", "median"),

            alternating_pct=(
                "alternating_pattern",
                lambda x: 100 * x.mean()
            ),

            flatline_pct=(
                "flatline",
                lambda x: 100 * x.mean()
            ),

            median_raw_sd=("raw_sd", "median"),

            mean_saturation_pct=(
                "saturation_pct", "mean"
            ),

            mean_sentinel_pct=(
                "sentinel_pct", "mean"
            )
        )
        .reset_index()
    )

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "IP_channel_investigation"
    )

    os.makedirs(output_dir, exist_ok=True)

    df_integrity.to_parquet(
        os.path.join(
            output_dir,
            "IP_channel_integrity.parquet"
        ),
        index=False
    )

    df_summary.to_csv(
        os.path.join(
            output_dir,
            "IP_channel_integrity_summary.csv"
        ),
        index=False
    )

    print("\nIP channel integrity summary:")

    print(
        df_summary.round(3)
        .to_string(index=False)
    )

    print("\nAlternating pattern comparison:")

    print(
        df_summary.pivot(
            index="LOG_ID",
            columns="channel",
            values="alternating_pct"
        ).round(3).to_string()
    )

    return df_integrity, df_summary




def inspect_patient_recording_types(patient_ids):

    ################################
    # 1. Load existing data
    ################################

    df_mapping = pd.read_csv(
        CSV_M_ID_MAPPING,
        dtype=str
    )

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    for col in ["waveform_start", "waveform_end"]:

        df_aligned[col] = pd.to_datetime(
            df_aligned[col],
            utc=True,
            errors="coerce"
        )

    summary_records = []
    overlap_records = []

    ################################
    # 2. Merge overlapping intervals
    ################################

    def merge_intervals(intervals):

        merged = []

        for start, end in sorted(intervals):

            if pd.isna(start) or pd.isna(end):
                continue

            if end <= start:
                continue

            if merged and start <= merged[-1][1]:

                merged[-1][1] = max(
                    merged[-1][1], end
                )

            else:

                merged.append([start, end])

        return merged

    ################################
    # 3. Investigate each identifier
    ################################

    for identifier in patient_ids:

        print("\n" + "=" * 70)
        print(f"Input identifier: {identifier}")
        print("=" * 70)

        mapping = df_mapping.loc[
            (df_mapping["PAT_ID"] == identifier)
            | (df_mapping["LOG_ID"] == identifier),
            ["PAT_ID", "LOG_ID", "MRN"]
        ].drop_duplicates()

        if mapping.empty:

            print("No matching identifier found.")
            continue

        print("\nIdentifier mapping:")
        print(mapping.to_string(index=False))

        ################################
        # 4. Retrieve aligned recordings
        ################################

        df = df_aligned.merge(
            mapping[["PAT_ID", "LOG_ID"]],
            on=["PAT_ID", "LOG_ID"],
            how="inner"
        )

        if df.empty:

            print("No aligned waveform files found.")
            continue

        for (pat_id, log_id), group in df.groupby(
            ["PAT_ID", "LOG_ID"]
        ):

            group = group.drop_duplicates(
                ["filename", "recording_type"]
            )

            cb = group.loc[
                group["recording_type"] == "CB"
            ]

            ip = group.loc[
                group["recording_type"] == "IP"
            ]

            ################################
            # 5. Recording intervals
            ################################

            cb_intervals = merge_intervals(
                zip(
                    cb["waveform_start"],
                    cb["waveform_end"]
                )
            )

            ip_intervals = merge_intervals(
                zip(
                    ip["waveform_start"],
                    ip["waveform_end"]
                )
            )

            cb_minutes = sum(
                (end - start).total_seconds() / 60
                for start, end in cb_intervals
            )

            ip_minutes = sum(
                (end - start).total_seconds() / 60
                for start, end in ip_intervals
            )

            ################################
            # 6. Calculate temporal overlap
            ################################

            overlapping = []

            for cb_start, cb_end in cb_intervals:

                for ip_start, ip_end in ip_intervals:

                    start = max(cb_start, ip_start)
                    end = min(cb_end, ip_end)

                    if start < end:

                        overlapping.append(
                            (start, end)
                        )

            overlapping = merge_intervals(
                overlapping
            )

            overlap_minutes = sum(
                (end - start).total_seconds() / 60
                for start, end in overlapping
            )

            ################################
            # 7. Classify recording relationship
            ################################

            if cb.empty and ip.empty:
                status = "No CB or IP"

            elif ip.empty:
                status = "CB only"

            elif cb.empty:
                status = "IP only"

            elif overlap_minutes == 0:
                status = "CB and IP non-overlapping"

            elif (
                np.isclose(overlap_minutes, cb_minutes)
                and np.isclose(overlap_minutes, ip_minutes)
            ):
                status = "CB and IP fully overlapping"

            else:
                status = "CB and IP partially overlapping"

            ################################
            # 8. Record results
            ################################

            record = {
                "input_identifier": identifier,
                "PAT_ID": pat_id,
                "LOG_ID": log_id,

                "CB_files": len(cb),
                "IP_files": len(ip),

                "CB_start": cb["waveform_start"].min(),
                "CB_end": cb["waveform_end"].max(),

                "IP_start": ip["waveform_start"].min(),
                "IP_end": ip["waveform_end"].max(),

                "CB_minutes": cb_minutes,
                "IP_minutes": ip_minutes,
                "overlap_minutes": overlap_minutes,

                "CB_overlap_pct": (
                    100 * overlap_minutes / cb_minutes
                    if cb_minutes > 0 else np.nan
                ),

                "IP_overlap_pct": (
                    100 * overlap_minutes / ip_minutes
                    if ip_minutes > 0 else np.nan
                ),

                "recording_relationship": status
            }

            summary_records.append(record)

            for start, end in overlapping:

                overlap_records.append({
                    "PAT_ID": pat_id,
                    "LOG_ID": log_id,
                    "overlap_start": start,
                    "overlap_end": end,
                    "overlap_minutes": (
                        end - start
                    ).total_seconds() / 60
                })

            ################################
            # 9. Display results
            ################################

            print(f"\nPAT_ID: {pat_id}")
            print(f"LOG_ID: {log_id}")

            print(f"\nCB files: {len(cb)}")
            print(f"CB start: {record['CB_start']}")
            print(f"CB end:   {record['CB_end']}")
            print(f"CB duration: {cb_minutes:.2f} min")

            print(f"\nIP files: {len(ip)}")
            print(f"IP start: {record['IP_start']}")
            print(f"IP end:   {record['IP_end']}")
            print(f"IP duration: {ip_minutes:.2f} min")

            print(
                f"\nOverlapping duration: "
                f"{overlap_minutes:.2f} min"
            )

            print(f"Recording relationship: {status}")

    ################################
    # 10. Consolidate and export
    ################################

    df_summary = pd.DataFrame(summary_records)

    df_overlaps = pd.DataFrame(
        overlap_records,
        columns=[
            "PAT_ID",
            "LOG_ID",
            "overlap_start",
            "overlap_end",
            "overlap_minutes"
        ]
    ).drop_duplicates()

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "recording_type_investigation"
    )

    os.makedirs(output_dir, exist_ok=True)

    summary_path = os.path.join(
        output_dir,
        "CB_IP_recording_summary.csv"
    )

    overlap_path = os.path.join(
        output_dir,
        "CB_IP_overlapping_intervals.csv"
    )

    df_summary.to_csv(summary_path, index=False)
    df_overlaps.to_csv(overlap_path, index=False)

    print("\n" + "=" * 70)
    print("CB and IP recording investigation summary")
    print("=" * 70)

    if not df_summary.empty:

        print(
            df_summary[
                [
                    "PAT_ID",
                    "LOG_ID",
                    "CB_files",
                    "IP_files",
                    "CB_minutes",
                    "IP_minutes",
                    "overlap_minutes",
                    "recording_relationship"
                ]
            ].round(3).to_string(index=False)
        )

    print(f"\nCSV exported: {summary_path}")
    print(f"CSV exported: {overlap_path}")

    return df_summary, df_overlaps


def inspect_synchronized_cb_ip(
    log_id,
    duration_sec=20,
    n_windows=3
):

    ################################
    # 1. Retrieve aligned file information
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files = (
        df_aligned.loc[
            df_aligned["LOG_ID"] == log_id
        ]
        .drop_duplicates("filename")
        .copy()
    )

    if df_files.empty:

        print(f"No aligned files for {log_id}")
        return

    pat_id = df_files["PAT_ID"].iloc[0]

    print("\n" + "=" * 70)
    print(f"LOG_ID: {log_id}")
    print(f"PAT_ID: {pat_id}")
    print("=" * 70)

    ################################
    # 2. Decode original waveform data
    ################################

    df = load_waveform_segments(log_id)

    if df.empty:

        print("No decoded waveform segments.")
        return

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=["timestamp"]
    ).copy()

    df["duration_sec"] = (
        df["decoded_points"]
        / df["sample_rate_hz"]
    )

    df["segment_end"] = (
        df["timestamp"]
        + pd.to_timedelta(
            df["duration_sec"],
            unit="s"
        )
    )

    ################################
    # 3. Verify timestamp discrepancy
    ################################

    df_xml = (
        df.groupby("filename")
        .agg(
            xml_start=("timestamp", "min"),
            xml_end=("segment_end", "max")
        )
        .reset_index()
    )

    df_timestamp = df_files[
        [
            "filename",
            "recording_type",
            "waveform_start",
            "waveform_end"
        ]
    ].merge(
        df_xml,
        on="filename",
        how="left"
    )

    df_timestamp["waveform_start"] = (
        pd.to_datetime(
            df_timestamp["waveform_start"],
            utc=True
        )
    )

    df_timestamp["difference_hours"] = (
        df_timestamp["xml_start"]
        - df_timestamp["waveform_start"]
    ).dt.total_seconds() / 3600

    print("\nTimestamp comparison:")

    print(
        df_timestamp[
            [
                "recording_type",
                "waveform_start",
                "xml_start",
                "difference_hours"
            ]
        ].round(4).to_string(index=False)
    )

    ################################
    # 4. Summarise actual channels
    ################################

    channels = [
        "INVP1",
        "GE_ART",
        "ECG1",
        "GE_ECG",
        "PLETH"
    ]

    df = df.loc[
        df["channel"].isin(channels)
    ].copy()

    print("\nDecoded channel availability:")

    print(
        df.groupby("channel")
        .agg(
            segments=("channel", "size"),
            samples=("decoded_points", "sum"),
            sampling_rate=("sample_rate_hz", "unique"),
            first_timestamp=("timestamp", "min"),
            last_timestamp=("segment_end", "max")
        )
        .to_string()
    )

    ################################
    # 5. Identify common XML time windows
    ################################

    def merge_intervals(intervals):

        merged = []

        for start, end in sorted(intervals):

            if end <= start:
                continue

            if merged and start <= merged[-1][1]:

                merged[-1][1] = max(
                    merged[-1][1], end
                )

            else:

                merged.append([start, end])

        return merged

    cb = df.loc[
        df["channel"].isin(
            ["INVP1", "ECG1", "PLETH"]
        )
    ]

    ip = df.loc[
        df["channel"].isin(
            ["GE_ART", "GE_ECG"]
        )
    ]

    cb_intervals = merge_intervals(
        zip(cb["timestamp"], cb["segment_end"])
    )

    ip_intervals = merge_intervals(
        zip(ip["timestamp"], ip["segment_end"])
    )

    common_intervals = []

    for cb_start, cb_end in cb_intervals:

        for ip_start, ip_end in ip_intervals:

            start = max(cb_start, ip_start)
            end = min(cb_end, ip_end)

            if start < end:

                common_intervals.append(
                    (start, end)
                )

    common_intervals = merge_intervals(
        common_intervals
    )

    overlap_sec = sum(
        (end - start).total_seconds()
        for start, end in common_intervals
    )

    print(
        f"\nCommon XML recording duration: "
        f"{overlap_sec / 60:.3f} min"
    )

    ################################
    # 6. Prepare output directory
    ################################

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "CB_IP_synchronized",
        log_id
    )

    os.makedirs(output_dir, exist_ok=True)

    df_timestamp.to_csv(
        os.path.join(
            output_dir,
            f"{log_id}_timestamp_comparison.csv"
        ),
        index=False
    )

    if not common_intervals:

        print("No common decoded XML intervals.")
        return

    ################################
    # 7. Select three diagnostic windows
    ################################

    # Select windows around 10%, 50% and 90%
    # of cumulative common recording duration

    fractions = np.linspace(
        0.1, 0.9, n_windows
    )

    windows = []

    for fraction in fractions:

        target = overlap_sec * fraction
        cumulative = 0.0

        for start, end in common_intervals:

            length = (
                end - start
            ).total_seconds()

            if cumulative + length >= target:

                window_start = (
                    start
                    + pd.to_timedelta(
                        target - cumulative,
                        unit="s"
                    )
                    - pd.to_timedelta(
                        duration_sec / 2,
                        unit="s"
                    )
                )

                window_end = (
                    window_start
                    + pd.to_timedelta(
                        duration_sec,
                        unit="s"
                    )
                )

                windows.append(
                    (window_start, window_end)
                )

                break

            cumulative += length

    ################################
    # 8. Export synchronized raw waveforms
    ################################

    plot_channels = {
        "INVP1": "INVP1 | CB | Arterial pressure",
        "GE_ART": "GE_ART | IP | Arterial pressure",
        "ECG1": "ECG1 | CB | ECG",
        "GE_ECG": "GE_ECG | IP | ECG",
        "PLETH": "PLETH | CB | PPG"
    }

    records = []

    for window_id, (start, end) in enumerate(
        windows, start=1
    ):

        fig, axes = plt.subplots(
            5, 1,
            figsize=(18, 14),
            sharex=True
        )

        for ax, (channel, title) in zip(
            axes,
            plot_channels.items()
        ):

            selected = df.loc[
                (df["channel"] == channel)
                & (df["timestamp"] < end)
                & (df["segment_end"] > start)
            ].sort_values("timestamp")

            sample_count = 0
            sentinel_count = 0

            for segment in selected.itertuples(
                index=False
            ):

                raw = np.asarray(
                    segment.raw_values,
                    dtype=float
                )

                fs = float(
                    segment.sample_rate_hz
                )

                t = (
                    segment.timestamp - start
                ).total_seconds() + np.arange(
                    len(raw)
                ) / fs

                inside = (
                    (t >= 0)
                    & (t < duration_sec)
                )

                raw = raw[inside]
                t = t[inside]

                if len(raw) == 0:
                    continue

                calibrated = (
                    raw * segment.gain_corrected
                    + segment.offset
                )

                sentinel = (
                    (raw == -32767)
                    | (raw == -32768)
                )

                sample_count += len(raw)
                sentinel_count += sentinel.sum()

                # Plot original samples without
                # connecting separate segments
                ax.plot(
                    t,
                    calibrated,
                    color="black",
                    linewidth=0.6
                )

                # Highlight suspected digital
                # sentinel values without removing them
                if sentinel.any():

                    ax.scatter(
                        t[sentinel],
                        calibrated[sentinel],
                        color="red",
                        s=2
                    )

            ax.set_title(
                f"{title} | "
                f"{sample_count:,} samples"
            )

            if channel in ["INVP1", "GE_ART"]:

                ax.set_ylabel("Pressure (mmHg)")

            else:

                ax.set_ylabel("Native units")

            if sample_count == 0:

                ax.text(
                    0.5, 0.5,
                    "No waveform samples",
                    transform=ax.transAxes,
                    ha="center",
                    va="center"
                )

            ax.grid(alpha=0.3)
            ax.set_xlim(0, duration_sec)

            records.append({
                "PAT_ID": pat_id,
                "LOG_ID": log_id,
                "window_id": window_id,
                "window_start_utc": start,
                "window_end_utc": end,
                "channel": channel,
                "samples": sample_count,
                "sentinel_samples": sentinel_count,

                "sentinel_pct": (
                    100 * sentinel_count / sample_count
                    if sample_count else np.nan
                )
            })

        axes[-1].set_xlabel(
            "Elapsed time from XML window start (sec)"
        )

        fig.suptitle(
            f"LOG_ID: {log_id} | PAT_ID: {pat_id}\n"
            f"XML window: {start} to {end}\n"
            "Original calibrated waveforms before SQA"
        )

        plt.tight_layout()

        path = os.path.join(
            output_dir,
            f"{log_id}_{pat_id}_"
            f"CB_IP_window_{window_id:02d}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"\nExported: {path}")

    ################################
    # 9. Export window statistics
    ################################

    df_windows = pd.DataFrame(records)

    df_windows.to_csv(
        os.path.join(
            output_dir,
            f"{log_id}_window_summary.csv"
        ),
        index=False
    )

    print("\nDiagnostic window summary:")

    print(
        df_windows[
            [
                "window_id",
                "channel",
                "samples",
                "sentinel_pct"
            ]
        ].round(3).to_string(index=False)
    )

    return df_timestamp, df_windows


def inspect_original_archive_availability(log_ids):

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files = (
        df_aligned.loc[
            df_aligned["LOG_ID"].isin(log_ids)
        ]
        .drop_duplicates(["LOG_ID", "filename"])
    )

    records = []

    for row in tqdm(
        df_files.itertuples(index=False),
        total=len(df_files),
        desc="Inspecting original XML archives"
    ):

        try:

            with gzip.open(row.filepath, "rb") as f:
                root = ET.parse(f).getroot()

            cpc_records = list(root.iter("cpc"))
            devices = list(root.iter("device"))
            groups = list(root.iter("mg"))

            models = {
                d.attrib.get("model", "")
                for d in devices
            }

            makes = {
                d.attrib.get("make", "")
                for d in devices
            }

            alarms = {
                a.attrib.get("name", "")
                for a in root.iter("a")
            }

            channels = set()
            wave_groups = 0
            empty_wave_groups = 0

            for mg in groups:

                channel = mg.attrib.get("name")

                for m in mg:

                    if m.attrib.get("name") != "Wave":
                        continue

                    if m.text and m.text.strip():

                        channels.add(channel)
                        wave_groups += 1

                    else:

                        empty_wave_groups += 1

            timestamps = pd.to_datetime(
                [
                    c.attrib.get("datetime")
                    for c in cpc_records
                ],
                utc=True,
                errors="coerce",
                format="mixed"
            )

            record = {
                "LOG_ID": row.LOG_ID,
                "PAT_ID": row.PAT_ID,
                "filename": row.filename,
                "recording_type": row.recording_type,

                "xml_start": timestamps.min(),
                "xml_end": timestamps.max(),

                "cpc_records": len(cpc_records),
                "device_records": len(devices),
                "measurement_groups": len(groups),

                "wave_groups": wave_groups,
                "empty_wave_groups": empty_wave_groups,

                "channels": "+".join(
                    sorted(c for c in channels if c)
                ),

                "device_make": "+".join(sorted(makes)),
                "device_model": "+".join(sorted(models)),
                "alarms": "+".join(sorted(alarms)),

                "has_waveform": wave_groups > 0,
                "has_nodata_alarm": "NODATA" in alarms,
                "has_nodata_model": "NoData" in models,

                "error": ""
            }

            records.append(record)

        except Exception as e:

            records.append({
                "LOG_ID": row.LOG_ID,
                "PAT_ID": row.PAT_ID,
                "filename": row.filename,
                "recording_type": row.recording_type,
                "error": str(e)
            })

    df_result = pd.DataFrame(records)

    print("\nOriginal XML archive availability:")

    print(
        df_result[
            [
                "LOG_ID",
                "recording_type",
                "cpc_records",
                "measurement_groups",
                "wave_groups",
                "channels",
                "device_model",
                "has_nodata_alarm",
                "error"
            ]
        ].to_string(index=False)
    )

    df_valid = df_result.loc[
        df_result["error"] == ""
    ]

    df_summary = (
        df_valid.groupby(
            ["LOG_ID", "recording_type"]
        )
        .agg(
            archives=("filename", "size"),
            archives_with_waveform=("has_waveform", "sum"),
            archives_with_nodata_alarm=("has_nodata_alarm", "sum"),
            archives_with_nodata_model=("has_nodata_model", "sum"),
            total_wave_groups=("wave_groups", "sum")
        )
        .reset_index()
    )

    df_summary["archives_without_waveform"] = (
        df_summary["archives"]
        - df_summary["archives_with_waveform"]
    )

    print("\nArchive availability summary:")

    print(
        df_summary.to_string(index=False)
    )

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "recording_type_investigation"
    )

    os.makedirs(output_dir, exist_ok=True)

    df_result.to_csv(
        os.path.join(
            output_dir,
            "original_XML_archive_availability.csv"
        ),
        index=False
    )

    df_summary.to_csv(
        os.path.join(
            output_dir,
            "original_XML_archive_summary.csv"
        ),
        index=False
    )

    return df_result, df_summary



def inspect_decoded_timestamp_integrity(log_id):

    print("\n" + "=" * 70)
    print(f"LOG_ID: {log_id}")
    print("=" * 70)

    ################################
    # 1. Load decoded segments
    ################################

    df = load_waveform_segments(log_id)

    if df.empty:
        print("No decoded segments.")
        return

    df = df.copy()

    print("\nTimestamp data type:")
    print(df["timestamp"].dtype)

    print("\nChannels BEFORE timestamp conversion:")

    print(
        df.groupby("channel")
        .agg(
            segments=("channel", "size"),
            samples=("decoded_points", "sum"),
            missing_timestamps=("timestamp", lambda x: x.isna().sum())
        )
        .to_string()
    )

    ################################
    # 2. Compare timestamp parsing
    ################################

    df["timestamp_default"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    df["timestamp_mixed"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce",
        format="mixed"
    )

    df["default_invalid"] = (
        df["timestamp_default"].isna()
    )

    df["mixed_invalid"] = (
        df["timestamp_mixed"].isna()
    )

    df["recovered_timestamp"] = (
        df["default_invalid"]
        & ~df["mixed_invalid"]
    )

    ################################
    # 3. Summarise by channel
    ################################

    df_summary = (
        df.groupby("channel")
        .agg(
            total_segments=("channel", "size"),
            default_invalid=("default_invalid", "sum"),
            mixed_invalid=("mixed_invalid", "sum"),
            recovered=("recovered_timestamp", "sum")
        )
        .reset_index()
    )

    print("\nTimestamp parsing comparison:")

    print(
        df_summary.to_string(index=False)
    )

    ################################
    # 4. Display original timestamps
    ################################

    print("\nOriginal timestamp examples by channel:")

    for channel, group in df.groupby("channel"):

        print(f"\nChannel: {channel}")

        print(
            group[
                [
                    "timestamp",
                    "timestamp_default",
                    "timestamp_mixed"
                ]
            ].head(3).to_string(index=False)
        )

    ################################
    # 5. Display recovered timestamps
    ################################

    recovered = df.loc[
        df["recovered_timestamp"]
    ]

    print(
        f"\nRecovered timestamps: {len(recovered):,}"
    )

    if not recovered.empty:

        print(
            recovered[
                [
                    "filename",
                    "channel",
                    "timestamp",
                    "timestamp_default",
                    "timestamp_mixed"
                ]
            ].head(10).to_string(index=False)
        )

    return df_summary


def count_waveform_channel_availability():

    channels = {
        "INVP1", "GE_ART",
        "ECG1", "GE_ECG", "PLETH"
    }

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_files = df_aligned.drop_duplicates(
        ["LOG_ID", "filepath"]
    )

    records = []
    errors = []

    for log_id, group in tqdm(
        df_files.groupby("LOG_ID"),
        total=df_files["LOG_ID"].nunique(),
        desc="Checking waveform availability"
    ):

        available = set()
        inspected = 0
        failed = 0

        for row in group.itertuples(index=False):

            try:

                with gzip.open(row.filepath, "rb") as f:

                    root = ET.parse(f).getroot()

                inspected += 1

                for mg in root.iter("mg"):

                    channel = mg.get("name")

                    if channel not in channels:
                        continue

                    wave = mg.find("m[@name='Wave']")

                    if (
                        wave is not None
                        and wave.text
                        and wave.text.strip()
                    ):

                        available.add(channel)

                if available == channels:
                    break

            except Exception as e:

                failed += 1

                errors.append({
                    "LOG_ID": log_id,
                    "filename": row.filename,
                    "error": str(e)
                })

        records.append({
            "LOG_ID": log_id,
            "INVP1": "INVP1" in available,
            "GE_ART": "GE_ART" in available,
            "ECG1": "ECG1" in available,
            "GE_ECG": "GE_ECG" in available,
            "PLETH": "PLETH" in available,
            "archives_inspected": inspected,
            "archive_errors": failed
        })

    df_availability = pd.DataFrame(records)

    total = len(df_availability)

    df_summary = pd.DataFrame([
        {
            "channel": channel,
            "LOG_IDs": int(
                df_availability[channel].sum()
            ),
            "percentage": (
                100 * df_availability[channel].mean()
            )
        }
        for channel in [
            "INVP1", "GE_ART",
            "ECG1", "GE_ECG", "PLETH"
        ]
    ])

    invp1 = df_availability["INVP1"]
    ge_art = df_availability["GE_ART"]

    print(f"\nTotal LOG_IDs: {total:,}")

    print("\nWaveform channel availability:")

    print(
        df_summary.round(2).to_string(index=False)
    )

    print("\nABP channel distribution:")

    print(f"INVP1 only: {(invp1 & ~ge_art).sum():,}")
    print(f"GE_ART only: {(ge_art & ~invp1).sum():,}")
    print(f"Both channels: {(invp1 & ge_art).sum():,}")
    print(f"Either channel: {(invp1 | ge_art).sum():,}")
    print(f"Neither channel: {(~invp1 & ~ge_art).sum():,}")

    print(f"\nArchive inspection errors: {len(errors):,}")

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "channel_availability"
    )

    os.makedirs(output_dir, exist_ok=True)

    df_availability.to_parquet(
        os.path.join(
            output_dir,
            "waveform_channel_availability.parquet"
        ),
        index=False
    )

    df_summary.to_csv(
        os.path.join(
            output_dir,
            "waveform_channel_availability_summary.csv"
        ),
        index=False
    )

    pd.DataFrame(
        errors,
        columns=["LOG_ID", "filename", "error"]
    ).to_csv(
        os.path.join(
            output_dir,
            "waveform_channel_availability_errors.csv"
        ),
        index=False
    )

    return df_availability, df_summary




def select_usable_invp1_cohort(
    target=20,
    max_candidates=200,
    min_finite_sec=60,
    random_state=42
):

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "INVP1_usable_cohort"
    )

    os.makedirs(output_dir, exist_ok=True)

    cohort_path = os.path.join(
        output_dir,
        "INVP1_usable_cohort.parquet"
    )

    screening_path = os.path.join(
        output_dir,
        "INVP1_screening_summary.csv"
    )

    if os.path.exists(cohort_path):

        df_selected = pd.read_parquet(cohort_path)

        print(
            f"Loaded existing usable cohort: "
            f"{len(df_selected)} procedures"
        )

        return df_selected

    ################################
    # Prepare candidate procedures
    ################################

    df_candidates = prepare_abp_validation_candidates()

    df_previous = save_initial_abp_validation_cohort()

    df_candidates = df_candidates.loc[
        ~df_candidates["LOG_ID"].isin(
            df_previous["LOG_ID"]
        )
        & ~df_candidates["MRN"].isin(
            df_previous["MRN"]
        )
        & df_candidates["recording_type"].str.contains(
            "CB", na=False
        )
    ].copy()

    df_candidates = df_candidates.sample(
        frac=1,
        random_state=random_state
    ).head(max_candidates)

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_cb = df_aligned.loc[
        df_aligned["recording_type"] == "CB"
    ].drop_duplicates(
        ["LOG_ID", "filepath"]
    )

    grouped = df_cb.groupby("LOG_ID")

    selected = []
    screening = []
    used_patients = set()

    ################################
    # Screen candidates
    ################################

    for row in tqdm(
        df_candidates.itertuples(index=False),
        total=len(df_candidates),
        desc="Screening usable INVP1",
        unit="procedure"
    ):

        if row.MRN in used_patients:
            continue

        log_id = row.LOG_ID

        if log_id not in grouped.groups:
            continue

        files = grouped.get_group(log_id)

        # Inspect middle archive first,
        # followed by remaining archives
        files = files.sort_values(
            "waveform_start"
        ).reset_index(drop=True)

        middle = len(files) // 2

        order = sorted(
            range(len(files)),
            key=lambda i: abs(i - middle)
        )

        finite_sec = 0.0
        total_sec = 0.0
        inspected = 0
        errors = []

        in_or = pd.Timestamp(row.IN_OR_DTTM)
        out_or = pd.Timestamp(row.OUT_OR_DTTM)

        if in_or.tzinfo is None:
            in_or = in_or.tz_localize(
                "America/Los_Angeles"
            )

        if out_or.tzinfo is None:
            out_or = out_or.tz_localize(
                "America/Los_Angeles"
            )

        in_or = in_or.tz_convert("UTC")
        out_or = out_or.tz_convert("UTC")

        for idx in order:

            file = files.iloc[idx]

            try:

                segments = decode_waveform_file(
                    file["filepath"]
                )

                inspected += 1

                for seg in segments:

                    if seg["channel"] != "INVP1":
                        continue

                    fs = float(
                        seg["sample_rate_hz"]
                    )

                    if fs <= 0:
                        continue

                    timestamp = pd.to_datetime(
                        seg["timestamp"],
                        utc=True,
                        errors="coerce"
                    )

                    if pd.isna(timestamp):
                        continue

                    raw = np.asarray(
                        seg["raw_values"],
                        dtype=float
                    )

                    # Restrict samples to surgical period
                    start = max(
                        0,
                        int(np.ceil(
                            (in_or - timestamp)
                            .total_seconds() * fs
                        ))
                    )

                    end = min(
                        len(raw),
                        int(np.ceil(
                            (out_or - timestamp)
                            .total_seconds() * fs
                        ))
                    )

                    if start >= end:
                        continue

                    raw = raw[start:end]

                    total_sec += len(raw) / fs

                    valid = ~np.isin(
                        raw, [-32767, -32768]
                    )

                    calibrated = (
                        raw * seg["gain_corrected"]
                        + seg["offset"]
                    )

                    valid &= np.isfinite(calibrated)

                    finite_sec += valid.sum() / fs

                if finite_sec >= min_finite_sec:
                    break

            except Exception as e:

                errors.append(str(e))

        accepted = finite_sec >= min_finite_sec

        screening.append({
            "LOG_ID": log_id,
            "archives_inspected": inspected,
            "screened_sample_sec": total_sec,
            "finite_sample_sec": finite_sec,
            "finite_pct": (
                100 * finite_sec / total_sec
                if total_sec > 0 else np.nan
            ),
            "selected": accepted,
            "errors": "; ".join(errors)
        })

        if accepted:

            record = row._asdict()

            record["validation_channel"] = "INVP1"
            record["screening_finite_sec"] = finite_sec

            selected.append(record)

            used_patients.add(row.MRN)

            print(
                f"\nSelected {len(selected)}/{target}: "
                f"{log_id} | "
                f"{finite_sec:.1f} finite seconds"
            )

        # Save screening progress
        pd.DataFrame(screening).to_csv(
            screening_path,
            index=False
        )

        if selected:

            pd.DataFrame(selected).to_parquet(
                cohort_path.replace(
                    ".parquet", "_partial.parquet"
                ),
                index=False
            )

        if len(selected) >= target:
            break

    df_selected = pd.DataFrame(selected)

    if len(df_selected) >= target:

        df_selected.to_parquet(
            cohort_path,
            index=False
        )

    print(f"\nScreened procedures: {len(screening)}")
    print(f"Selected procedures: {len(df_selected)}")

    return df_selected



def consolidate_abp_map_timeseries(
    blocks,
    min_coverage=0.90,
    allowed_channels=("INVP1",)
):

    records = []

    for block_id, block in enumerate(
        tqdm(blocks, desc="Consolidating MAP")
    ):

        channel = block["channel"]

        if channel not in allowed_channels:
            continue

        fs = float(block["fs"])

        signal = np.asarray(
            block["filtered"],
            dtype=float
        )

        start = pd.to_datetime(
            block["timestamp"],
            utc=True
        )

        if len(signal) == 0:
            continue

        ################################
        # Existing MAP calculation
        ################################

        window = int(2 * fs)

        map_signal = (
            pd.Series(signal)
            .rolling(
                window=window,
                min_periods=window
            )
            .mean()
            .to_numpy(copy=True)
        )

        map_signal[
            (map_signal < 20) |
            (map_signal > 200)
        ] = np.nan

        ################################
        # Assign samples to UTC seconds
        ################################

        timestamps = start + pd.to_timedelta(
            np.arange(len(signal)) / fs,
            unit="s"
        )

        df_block = pd.DataFrame({
            "timestamp": timestamps.floor("s"),
            "MAP": map_signal
        })

        df_second = (
            df_block.groupby("timestamp")
            .agg(
                MAP=("MAP", "mean"),
                valid_samples=("MAP", "count")
            )
            .reset_index()
        )

        df_second["coverage"] = (
            df_second["valid_samples"] / fs
        ).clip(upper=1.0)

        df_second.loc[
            df_second["coverage"] < min_coverage,
            "MAP"
        ] = np.nan

        df_second["channel"] = channel
        df_second["block_id"] = block_id

        records.append(df_second)

    if not records:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "MAP",
                "n_blocks",
                "n_channels",
                "MAP_spread"
            ]
        )

    ################################
    # Consolidate overlapping blocks
    ################################

    df_all = pd.concat(
        records,
        ignore_index=True
    )

    time_index = pd.date_range(
        start=df_all["timestamp"].min(),
        end=df_all["timestamp"].max(),
        freq="1s"
    )

    df_valid = df_all.dropna(
        subset=["MAP"]
    )

    # Resolve overlaps within each channel first
    df_channel = (
        df_valid.groupby(
            ["timestamp", "channel"]
        )
        .agg(
            MAP=("MAP", "mean"),
            n_blocks=("block_id", "nunique")
        )
        .reset_index()
    )

    # Equal contribution from each valid channel
    df_map = (
        df_channel.groupby("timestamp")
        .agg(
            MAP=("MAP", "mean"),
            n_blocks=("n_blocks", "sum"),
            n_channels=("channel", "nunique")
        )
    )

    # Retain disagreement information
    spread = (
        df_valid.groupby("timestamp")["MAP"].max()
        - df_valid.groupby("timestamp")["MAP"].min()
    )

    df_map["MAP_spread"] = spread

    ################################
    # Preserve missing seconds
    ################################

    df_map = df_map.reindex(time_index)

    df_map.index.name = "timestamp"

    for col in ["n_blocks", "n_channels"]:

        df_map[col] = (
            df_map[col]
            .fillna(0)
            .astype(int)
        )

    df_map = df_map.reset_index()

    ################################
    # Summary
    ################################

    print("\nConsolidated MAP summary:")

    print(
        f"Total seconds: {len(df_map):,}"
    )

    print(
        f"Valid MAP seconds: "
        f"{df_map['MAP'].notna().sum():,}"
    )

    print(
        f"Missing MAP seconds: "
        f"{df_map['MAP'].isna().sum():,}"
    )

    print(
        f"Overlapping valid seconds: "
        f"{(df_map['n_blocks'] > 1).sum():,}"
    )

    print(
        f"Multiple channel seconds: "
        f"{(df_map['n_channels'] > 1).sum():,}"
    )

    return df_map


def extract_consolidated_abp_features(
    df_map,
    surgical_duration_min
):

    df_map = df_map.sort_values("timestamp").copy()

    if df_map["timestamp"].duplicated().any():
        raise ValueError("Duplicated MAP timestamps")

    # Ensure missing intervals remain missing
    df_map = (
        df_map.set_index("timestamp")
        .asfreq("1s")
    )

    map_signal = df_map["MAP"].to_numpy(
        dtype=float,
        copy=True
    )

    valid = (
        np.isfinite(map_signal)
        & (map_signal >= 20)
        & (map_signal <= 200)
    )

    thresholds = [65, 55]

    ################################
    # Initialise 15 predictors
    ################################

    features = {
        "MAP_min": np.nan,
        "MAP_p5": np.nan,
        "MAP_CV": np.nan
    }

    for threshold in thresholds:

        for name in [
            "AUT",
            "TWA",
            "hypo_dur",
            "hypo_fraction",
            "num_hypo_events",
            "len_hypo_event_avg"
        ]:

            features[f"{name}_{threshold}"] = np.nan

    if not valid.any():
        return features

    ################################
    # MAP statistics
    ################################

    valid_map = map_signal[valid]

    features["MAP_min"] = np.min(valid_map)

    features["MAP_p5"] = np.percentile(
        valid_map, 5
    )

    features["MAP_CV"] = (
        np.std(valid_map) / np.mean(valid_map)
    )

    ################################
    # Hypotension predictors
    ################################

    for threshold in thresholds:

        hypo = valid & (map_signal < threshold)

        deficit = threshold - map_signal[hypo]

        # Each observation represents one second
        aut = deficit.sum() / 60

        duration = hypo.sum() / 60

        ################################
        # Continuous hypotensive events
        ################################

        transitions = np.diff(
            np.r_[False, hypo, False].astype(int)
        )

        starts = np.where(transitions == 1)[0]
        ends = np.where(transitions == -1)[0]

        event_durations_sec = ends - starts

        # Existing minimum event duration: 60 sec
        events = (
            event_durations_sec[
                event_durations_sec >= 60
            ] / 60
        )

        ################################
        # Record predictors
        ################################

        features[f"AUT_{threshold}"] = aut

        features[f"hypo_dur_{threshold}"] = duration

        features[f"num_hypo_events_{threshold}"] = (
            len(events)
        )

        features[f"len_hypo_event_avg_{threshold}"] = (
            np.mean(events) if len(events) else 0.0
        )

        if surgical_duration_min > 0:

            features[f"TWA_{threshold}"] = (
                aut / surgical_duration_min
            )

            features[f"hypo_fraction_{threshold}"] = (
                100 * duration / surgical_duration_min
            )

    return features


def select_usable_ge_art_cohort(
    target=10,
    max_candidates=200,
    max_archives=3,
    min_candidate_sec=60,
    random_state=42
):

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "GE_ART_usable_cohort"
    )

    os.makedirs(output_dir, exist_ok=True)

    cohort_path = os.path.join(
        output_dir,
        "GE_ART_usable_cohort.parquet"
    )

    screening_path = os.path.join(
        output_dir,
        "GE_ART_screening_summary.csv"
    )

    if os.path.exists(cohort_path):

        df_selected = pd.read_parquet(cohort_path)

        print(
            f"Loaded GE_ART cohort: "
            f"{len(df_selected)} procedures"
        )

        return df_selected

    ################################
    # 1. Prepare candidate pool
    ################################

    df_candidates = prepare_abp_validation_candidates()

    df_previous = save_initial_abp_validation_cohort()

    df_candidates = df_candidates.loc[
        df_candidates["recording_type"].str.contains(
            "IP", na=False
        )
        & ~df_candidates["LOG_ID"].isin(
            df_previous["LOG_ID"]
        )
    ].copy()

    df_candidates = (
        df_candidates
        .sample(frac=1, random_state=random_state)
        .drop_duplicates("MRN")
        .head(max_candidates)
    )

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_ip = df_aligned.loc[
        df_aligned["recording_type"] == "IP"
    ].drop_duplicates(
        ["LOG_ID", "filepath"]
    )

    grouped = df_ip.groupby("LOG_ID")

    selected = []
    screening = []

    ################################
    # 2. Screen GE_ART recordings
    ################################

    for row in tqdm(
        df_candidates.itertuples(index=False),
        total=len(df_candidates),
        desc="Screening GE_ART",
        unit="procedure"
    ):

        log_id = row.LOG_ID

        if log_id not in grouped.groups:
            continue

        files = (
            grouped.get_group(log_id)
            .sort_values("waveform_start")
            .reset_index(drop=True)
        )

        # Sample archives across the procedure
        indices = np.unique(
            np.linspace(
                0,
                len(files) - 1,
                min(max_archives, len(files)),
                dtype=int
            )
        )

        total_segments = 0
        near_zero_segments = 0
        alternating_segments = 0
        saturated_segments = 0
        candidate_segments = 0

        candidate_sec = 0.0

        inspected = 0
        errors = []

        in_or = pd.Timestamp(row.IN_OR_DTTM)
        out_or = pd.Timestamp(row.OUT_OR_DTTM)

        if in_or.tzinfo is None:
            in_or = in_or.tz_localize(
                "America/Los_Angeles"
            )

        if out_or.tzinfo is None:
            out_or = out_or.tz_localize(
                "America/Los_Angeles"
            )

        in_or = in_or.tz_convert("UTC")
        out_or = out_or.tz_convert("UTC")

        for idx in indices:

            file = files.iloc[idx]

            try:

                segments = decode_waveform_file(
                    file["filepath"]
                )

                inspected += 1

                for seg in segments:

                    if seg["channel"] != "GE_ART":
                        continue

                    fs = float(
                        seg["sample_rate_hz"]
                    )

                    if not np.isfinite(fs) or fs <= 0:
                        continue

                    timestamp = pd.to_datetime(
                        seg["timestamp"],
                        utc=True,
                        errors="coerce"
                    )

                    if pd.isna(timestamp):
                        continue

                    raw = np.asarray(
                        seg["raw_values"],
                        dtype=float
                    )

                    # Restrict to intraoperative segments
                    if timestamp < in_or:
                        continue

                    if (
                        timestamp
                        + pd.Timedelta(
                            seconds=len(raw) / fs
                        )
                        > out_or
                    ):
                        continue

                    if len(raw) < 10:
                        continue

                    total_segments += 1

                    ################################
                    # Digital integrity
                    ################################

                    if np.isin(
                        raw, [-32767, -32768]
                    ).any():
                        continue

                    pressure = (
                        raw * seg["gain_corrected"]
                        + seg["offset"]
                    )

                    if not np.isfinite(pressure).all():
                        continue

                    ################################
                    # Near-zero signal
                    ################################

                    if (
                        np.mean(
                            np.abs(pressure) < 5
                        ) >= 0.95
                    ):

                        near_zero_segments += 1

                        continue

                    ################################
                    # Saturation
                    ################################

                    if np.isin(
                        raw, [-2048, 2047]
                    ).any():

                        saturated_segments += 1

                        continue

                    ################################
                    # Alternating sample abnormality
                    ################################

                    if np.std(raw) == 0:
                        continue

                    if (
                        np.std(raw[:-2]) == 0
                        or np.std(raw[2:]) == 0
                        or np.std(raw[:-1]) == 0
                        or np.std(raw[1:]) == 0
                    ):
                        continue

                    lag1 = np.corrcoef(
                        raw[:-1],
                        raw[1:]
                    )[0, 1]

                    lag2 = np.corrcoef(
                        raw[:-2],
                        raw[2:]
                    )[0, 1]

                    if lag1 <= -0.95 and lag2 >= 0.95:

                        alternating_segments += 1

                        continue

                    ################################
                    # Preliminary physiological screen
                    ################################

                    mean_pressure = np.mean(pressure)

                    pulse_range = (
                        np.percentile(pressure, 95)
                        - np.percentile(pressure, 5)
                    )

                    plausible = (
                        30 <= mean_pressure <= 200
                        and 10 <= pulse_range <= 200
                        and lag1 >= 0.80
                        and pressure.min() >= 0
                        and pressure.max() <= 300
                    )

                    if plausible:

                        candidate_segments += 1

                        candidate_sec += len(raw) / fs

                if candidate_sec >= min_candidate_sec:
                    break

            except Exception as e:

                errors.append(str(e))

        accepted = (
            candidate_sec >= min_candidate_sec
        )

        screening.append({
            "LOG_ID": log_id,
            "archives_inspected": inspected,
            "total_segments": total_segments,
            "near_zero_segments": near_zero_segments,
            "alternating_segments": alternating_segments,
            "saturated_segments": saturated_segments,
            "candidate_segments": candidate_segments,
            "candidate_sample_sec": candidate_sec,
            "selected": accepted,
            "errors": "; ".join(errors)
        })

        if accepted:

            record = row._asdict()

            record["validation_channel"] = "GE_ART"

            record["screening_candidate_sec"] = (
                candidate_sec
            )

            selected.append(record)

            print(
                f"\nSelected {len(selected)}/{target}: "
                f"{log_id} | "
                f"{candidate_sec:.1f} candidate seconds"
            )

        ################################
        # Save screening checkpoints
        ################################

        pd.DataFrame(screening).to_csv(
            screening_path,
            index=False
        )

        if selected:

            pd.DataFrame(selected).to_parquet(
                cohort_path.replace(
                    ".parquet",
                    "_partial.parquet"
                ),
                index=False
            )

        if len(selected) >= target:
            break

    df_selected = pd.DataFrame(selected)

    if selected:

        df_selected.to_parquet(
            cohort_path,
            index=False
        )

    print(f"\nScreened procedures: {len(screening)}")
    print(f"Selected procedures: {len(df_selected)}")

    return df_selected



def inspect_original_waveform_data(
    log_id,
    filename,
    channel="GE_ART",
    n_fragments=3
):

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_file = df_aligned.loc[
        (df_aligned["LOG_ID"] == log_id)
        & (df_aligned["filename"] == filename)
    ]

    if df_file.empty:
        raise ValueError(f"File not found: {filename}")

    filepath = df_file["filepath"].iloc[0]

    ################################
    # 1. Uncompress original XML
    ################################

    with gzip.open(filepath, "rb") as f:

        root = ET.parse(f).getroot()

    print("\n" + "=" * 70)
    print("ORIGINAL UNCOMPRESSED XML")
    print("=" * 70)

    count = 0

    for cpc in root.iter("cpc"):

        for mg in cpc.iter("mg"):

            if mg.get("name") != channel:
                continue

            print(f"\nFragment: {count + 1}")
            print(f"CPC attributes: {cpc.attrib}")

            print(
                ET.tostring(
                    mg,
                    encoding="unicode"
                )
            )

            count += 1

            if count >= n_fragments:
                break

        if count >= n_fragments:
            break

    ################################
    # 2. Decode original digital samples
    ################################

    segments = decode_waveform_file(filepath)

    segments = [
        seg for seg in segments
        if seg["channel"] == channel
    ][:n_fragments]

    records = []

    for i, seg in enumerate(segments):

        raw = np.asarray(seg["raw_values"])

        fs = float(seg["sample_rate_hz"])

        timestamp = pd.to_datetime(
            seg["timestamp"],
            utc=True
        )

        gain = seg["gain_corrected"]
        offset = seg["offset"]

        pressure = raw * gain + offset

        print("\n" + "=" * 70)
        print(f"DECODED FRAGMENT {i + 1}")
        print("=" * 70)

        print(f"Channel: {seg['channel']}")
        print(f"Original timestamp: {seg['timestamp']}")
        print(f"Declared frequency: {fs} Hz")
        print(f"Expected points: {seg['expected_points']}")
        print(f"Decoded points: {len(raw)}")
        print(f"Original gain: {seg['gain_original']}")
        print(f"Corrected gain: {gain}")
        print(f"Offset: {offset}")

        print("\nOriginal digital samples:")

        print(raw.tolist())

        print("\nCalibrated pressure (mmHg):")

        print(pressure.tolist())

        sample_index = np.arange(len(raw))

        sample_timestamps = (
            timestamp
            + pd.to_timedelta(
                sample_index / fs,
                unit="s"
            )
        )

        df_fragment = pd.DataFrame({
            "LOG_ID": log_id,
            "filename": filename,
            "channel": channel,
            "fragment_index": i,
            "fragment_timestamp": timestamp,
            "sample_index": sample_index,
            "declared_fs": fs,
            "sample_timestamp_assumed": sample_timestamps,
            "raw_digital_value": raw,
            "gain_corrected": gain,
            "offset": offset,
            "pressure_mmHg": pressure
        })

        records.append(df_fragment)

        print("\nSample-level data:")

        print(
            df_fragment[
                [
                    "sample_index",
                    "sample_timestamp_assumed",
                    "raw_digital_value",
                    "pressure_mmHg"
                ]
            ].head(10).to_string(index=False)
        )

    ################################
    # 3. Export decoded raw data
    ################################

    if not records:
        raise ValueError(f"No {channel} fragments found")

    df_raw = pd.concat(
        records,
        ignore_index=True
    )

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "GE_ART_physiological_validation",
        log_id
    )

    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        f"{log_id}_{channel}_raw_samples.csv"
    )

    df_raw.to_csv(output_path, index=False)

    print(f"\nExported: {output_path}")

    return df_raw




def inspect_ge_art_map_interpolation(
    df,
    filename,
    n_fragments=20,
    max_gap_sec=1.0,
    assumed_fs=180
):

    ################################
    # 1. Select original fragments
    ################################

    df_art = df.loc[
        (df["channel"] == "GE_ART")
        & (df["filename"] == filename)
    ].sort_values("timestamp").reset_index(drop=True)

    if df_art.empty:
        raise ValueError("No GE_ART fragments found")

    start_idx = max(
        0,
        len(df_art) // 2 - n_fragments // 2
    )

    df_art = df_art.iloc[
        start_idx:start_idx + n_fragments
    ].reset_index(drop=True)

    t0 = df_art["timestamp"].iloc[0]

    fragments = []
    gap_records = []
    map_records = []

    fig, axes = plt.subplots(
        3, 1,
        figsize=(18, 12),
        sharex=True
    )

    ################################
    # 2. Original waveform and MAP
    ################################

    for i, row in df_art.iterrows():

        raw = np.asarray(
            row["raw_values"],
            dtype=float
        )

        pressure = (
            raw * row["gain_corrected"]
            + row["offset"]
        )

        start = (
            row["timestamp"] - t0
        ).total_seconds()

        duration = len(raw) / assumed_fs
        end = start + duration

        times = (
            start
            + np.arange(len(raw)) / assumed_fs
        )

        # Identify invalid digital samples
        invalid = np.isin(
            raw,
            [-32767, -32768]
        )

        pressure[invalid] = np.nan

        # Preliminary plausibility screening
        valid = (
            len(raw) >= 10
            and np.isfinite(pressure).all()
        )

        if valid:

            mean_pressure = np.mean(pressure)

            pulse_range = (
                np.percentile(pressure, 95)
                - np.percentile(pressure, 5)
            )

            lag1 = (
                np.corrcoef(raw[:-1], raw[1:])[0, 1]
                if np.std(raw[:-1]) > 0
                and np.std(raw[1:]) > 0
                else np.nan
            )

            valid = (
                30 <= mean_pressure <= 200
                and 10 <= pulse_range <= 200
                and lag1 >= 0.80
                and pressure.min() >= 0
                and pressure.max() <= 300
                and not np.isin(
                    raw, [-2048, 2047]
                ).any()
            )

        map_value = (
            float(np.mean(pressure))
            if valid
            else np.nan
        )

        # Panel A: original calibrated ABP
        axes[0].plot(
            times,
            pressure,
            color="steelblue",
            linewidth=0.9
        )

        # Panel B: observed MAP proxy
        if valid:

            axes[1].plot(
                [start, end],
                [map_value, map_value],
                color="steelblue",
                linewidth=2
            )

            # Panel C: preserve observed MAP
            axes[2].plot(
                [start, end],
                [map_value, map_value],
                color="steelblue",
                linewidth=2
            )

        fragments.append({
            "fragment_index": i,
            "timestamp": row["timestamp"],
            "start_sec": start,
            "end_sec": end,
            "MAP": map_value,
            "valid": valid
        })

        for t in times:

            map_records.append({
                "time_sec": t,
                "MAP": map_value,
                "source": (
                    "observed_fragment_mean"
                    if valid else "invalid"
                ),
                "imputed": False
            })

    ################################
    # 3. Linear MAP interpolation
    ################################

    for i in range(len(fragments) - 1):

        previous = fragments[i]
        following = fragments[i + 1]

        gap = (
            following["start_sec"]
            - previous["end_sec"]
        )

        eligible = (
            previous["valid"]
            and following["valid"]
            and 0 < gap <= max_gap_sec
        )

        gap_records.append({
            "previous_fragment": i,
            "following_fragment": i + 1,
            "gap_sec": gap,
            "MAP_before": previous["MAP"],
            "MAP_after": following["MAP"],
            "interpolated": eligible
        })

        if gap <= 0:
            continue

        for ax in axes:

            ax.axvspan(
                previous["end_sec"],
                following["start_sec"],
                color="grey",
                alpha=0.08
            )

        if not eligible:
            continue

        n_missing = int(
            round(gap * assumed_fs)
        )

        if n_missing < 1:
            continue

        # Place synthetic samples inside the gap
        fractions = (
            np.arange(1, n_missing + 1)
            / (n_missing + 1)
        )

        gap_times = (
            previous["end_sec"]
            + fractions * gap
        )

        # Sebastiano-inspired linear interpolation
        gap_map = (
            previous["MAP"]
            + fractions * (
                following["MAP"]
                - previous["MAP"]
            )
        )

        axes[2].plot(
            np.concatenate((
                [previous["end_sec"]],
                gap_times,
                [following["start_sec"]]
            )),
            np.concatenate((
                [previous["MAP"]],
                gap_map,
                [following["MAP"]]
            )),
            color="darkorange",
            linestyle="--",
            linewidth=2
        )

        for t, value in zip(gap_times, gap_map):

            map_records.append({
                "time_sec": t,
                "MAP": value,
                "source": "linear_interpolation",
                "imputed": True
            })

    ################################
    # 4. Plot formatting
    ################################

    axes[0].set_title(
        "A. Original timestamp-based ABP"
    )

    axes[1].set_title(
        "B. Fragment mean pressure without interpolation"
    )

    axes[2].set_title(
        "C. Fragment mean pressure with linear interpolation"
    )

    axes[0].set_ylabel("ABP (mmHg)")

    for ax in axes[1:]:

        ax.set_ylabel("MAP proxy (mmHg)")

        ax.axhline(
            65,
            color="red",
            linestyle=":",
            label="MAP 65 mmHg"
        )

        ax.axhline(
            55,
            color="purple",
            linestyle=":",
            label="MAP 55 mmHg"
        )

        ax.legend(loc="upper right")

    for ax in axes:
        ax.grid(alpha=0.2)

    axes[2].set_xlabel(
        "Elapsed original recording time (seconds)"
    )

    fig.suptitle(
        f"LOG_ID: {LOG_ID}\n"
        f"{filename}\n"
        f"Assumed frequency: {assumed_fs} Hz | "
        f"Maximum MAP gap: {max_gap_sec} s"
    )

    fig.tight_layout()

    ################################
    # 5. Export results
    ################################

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    prefix = os.path.join(
        OUTPUT_DIR,
        f"{LOG_ID}_GE_ART_MAP_interpolation"
    )

    fig.savefig(
        f"{prefix}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    df_fragments = pd.DataFrame(fragments)
    df_gaps = pd.DataFrame(gap_records)

    df_map = (
        pd.DataFrame(map_records)
        .sort_values("time_sec")
        .reset_index(drop=True)
    )

    df_fragments.to_csv(
        f"{prefix}_fragments.csv",
        index=False
    )

    df_gaps.to_csv(
        f"{prefix}_gaps.csv",
        index=False
    )

    df_map.to_csv(
        f"{prefix}_samples.csv",
        index=False
    )

    ################################
    # 6. Print summary
    ################################

    print("\nFragment summary:")
    print(df_fragments.to_string(index=False))

    print("\nGap interpolation summary:")
    print(df_gaps.to_string(index=False))

    total_duration = (
        df_fragments["end_sec"].max()
        - df_fragments["start_sec"].min()
    )

    observed_sec = (
        df_fragments.loc[
            df_fragments["valid"], "end_sec"
        ]
        - df_fragments.loc[
            df_fragments["valid"], "start_sec"
        ]
    ).sum()

    imputed_sec = df_gaps.loc[
        df_gaps["interpolated"],
        "gap_sec"
    ].sum()

    print("\nMAP reconstruction summary:")

    print(
        f"Total duration: {total_duration:.3f} s"
    )

    print(
        f"Observed fragment duration: {observed_sec:.3f} s"
    )

    print(
        f"Interpolated duration: {imputed_sec:.3f} s"
    )

    print(
        f"Interpolated fraction: "
        f"{100 * imputed_sec / total_duration:.2f}%"
    )

    print(f"\nExported: {prefix}.png")

    return df_map, df_fragments, df_gaps



def extract_ge_art_map_intervals(
    df,
    in_or,
    out_or,
    max_gap_sec=1.0,
    use_autocorrelation=False
):

    ################################
    # 1. Prepare surgical timestamps
    ################################

    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)

    if in_or.tzinfo is None:
        in_or = in_or.tz_localize(
            "America/Los_Angeles"
        )

    if out_or.tzinfo is None:
        out_or = out_or.tz_localize(
            "America/Los_Angeles"
        )

    in_or = in_or.tz_convert("UTC")
    out_or = out_or.tz_convert("UTC")

    surgery_sec = ( out_or - in_or ).total_seconds()

    if surgery_sec <= 0:
        raise ValueError("Invalid surgical duration")

    df_art = (
        df.loc[df["channel"] == "GE_ART"]
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )

    observed = []
    interpolated = []

    previous = None
    last_end = 0.0

    ################################
    # 2. Adapted SQA and MAP extraction
    ################################

    for row in df_art.itertuples(index=False):

        fs = float(row.sample_rate_hz)

        if not np.isfinite(fs) or fs <= 0:
            previous = None
            continue

        raw = np.asarray(
            row.raw_values,
            dtype=float
        )

        start = (
            row.timestamp - in_or
        ).total_seconds()

        end = start + len(raw) / fs

        # Retain complete intraoperative fragments
        if start < 0 or end > surgery_sec:
            continue

        if end <= start:
            continue

        ################################
        # Apply adapted GE_ART SQA
        ################################

        quality = assess_ge_art_fragment(
            raw=raw,
            fs=fs,
            gain=row.gain_corrected,
            offset=row.offset,
            use_autocorrelation=use_autocorrelation
        )

        ################################
        # Handle rejected fragments
        ################################

        if quality["status"] == "Rejected":

            previous = None
            continue

        ################################
        # Handle partially accepted fragments
        ################################

        if quality["status"] == "Accepted_partial":

            # Do not interpolate across rejected cardiac cycles
            previous = None

            for interval in quality["accepted_intervals"]:

                cycle_start = (start + interval["start_sec"])

                cycle_end = (start + interval["end_sec"])

                map_value = float(interval["MAP"])

                if not np.isfinite(map_value):
                    continue

                # Preserve surgical and overlap boundaries
                cycle_start = max(
                    cycle_start,
                    last_end,
                    0.0
                )

                cycle_end = min(
                    cycle_end,
                    surgery_sec
                )

                if cycle_end <= cycle_start:
                    continue

                current = {

                    "start_sec": cycle_start,
                    "end_sec": cycle_end,
                    "MAP_start": map_value,
                    "MAP_end": map_value,
                    "source": "observed",
                    "SQA_status": "Accepted_partial",
                    "MAP_method": "Cardiac_cycle_mean"
                }

                observed.append(current)

                last_end = cycle_end

            previous = None

            continue

        ################################
        # Handle fully accepted fragments
        ################################

        map_value = float(quality["MAP"])

        if not np.isfinite(map_value):
            previous = None
            continue

        ################################
        # 3. Handle overlapping intervals
        ################################

        start = max(start, last_end)

        if end <= start:
            continue

        current = {
            "start_sec": start,
            "end_sec": end,
            "MAP_start": map_value,
            "MAP_end": map_value,
            "source": "observed",
            "SQA_status": quality["status"],
            "MAP_method": quality["MAP_method"]
        }

        ################################
        # 4. Linear MAP interpolation
        ################################

        if previous is not None:

            gap = (
                start - previous["end_sec"]
            )

            if 0 < gap <= max_gap_sec:

                interpolated.append({
                    "start_sec":previous["end_sec"],
                    "end_sec": start,

                    "MAP_start": previous["MAP_end"],
                    "MAP_end": map_value,

                    "source": "interpolated",
                    "SQA_status": "Not_applicable",
                    "MAP_method": "Linear_interpolation"
                })

        observed.append(current)

        previous = current
        last_end = end

    ################################
    # 5. Consolidate MAP intervals
    ################################

    columns = [
        "start_sec",
        "end_sec",
        "MAP_start",
        "MAP_end",
        "source",
        "SQA_status",
        "MAP_method"
    ]

    df_observed = pd.DataFrame(
        observed,
        columns=columns
    )

    df_interpolated = pd.DataFrame(
        interpolated,
        columns=columns
    )

    df_combined = (
        pd.concat(
            [df_observed, df_interpolated],
            ignore_index=True
        )
        .sort_values("start_sec")
        .reset_index(drop=True)
    )

    for table in [df_observed, df_combined]:

        table["duration_sec"] = (
            table["end_sec"]
            - table["start_sec"]
        )

    ################################
    # 6. Validate interval consistency
    ################################

    if not df_combined.empty:

        starts = df_combined[
            "start_sec"
        ].to_numpy()

        ends = df_combined[
            "end_sec"
        ].to_numpy()

        if np.any(ends <= starts):

            raise ValueError(
                "Invalid MAP interval duration"
            )

        if np.any(
            starts[1:] < ends[:-1] - 1e-6
        ):

            raise ValueError(
                "Overlapping MAP intervals"
            )

        if (
            df_combined["duration_sec"].sum()
            > surgery_sec + 1e-6
        ):

            raise ValueError(
                "MAP coverage exceeds surgical duration"
            )

    return (
        df_observed,
        df_combined,
        surgery_sec
    )


def extract_ge_art_interval_features(
    df_map,
    surgery_sec,
    min_event_sec=60.0
):

    ################################
    # Initialise 15 predictors
    ################################

    features = {
        "MAP_min": np.nan,
        "MAP_p5": np.nan,
        "MAP_CV": np.nan
    }

    for threshold in [65, 55]:

        for name in [
            "AUT",
            "TWA",
            "hypo_dur",
            "hypo_fraction",
            "num_hypo_events",
            "len_hypo_event_avg"
        ]:

            features[
                f"{name}_{threshold}"
            ] = np.nan

    if df_map.empty:
        return features

    df_map = (
        df_map.sort_values("start_sec")
        .reset_index(drop=True)
    )

    a = df_map["MAP_start"].to_numpy()
    b = df_map["MAP_end"].to_numpy()
    w = df_map["duration_sec"].to_numpy()

    ################################
    # 1. Duration-weighted MAP statistics
    ################################

    features["MAP_min"] = min(
        a.min(),
        b.min()
    )

    mean_map = np.sum(
        w * (a + b) / 2
    ) / np.sum(w)

    mean_squared = np.sum(
        w * (a*a + a*b + b*b) / 3
    ) / np.sum(w)

    variance = max(
        0,
        mean_squared - mean_map**2
    )

    features["MAP_CV"] = (
        np.sqrt(variance) / mean_map
    )

    ################################
    # Duration-weighted fifth percentile
    ################################

    lower = np.minimum(a, b)
    upper = np.maximum(a, b)

    constant = lower == upper
    changing = ~constant

    def weighted_cdf(value):

        fractions = np.zeros(len(a))

        fractions[constant] = (
            lower[constant] <= value
        ).astype(float)

        fractions[changing] = np.clip(
            (
                value - lower[changing]
            ) / (
                upper[changing]
                - lower[changing]
            ),
            0,
            1
        )

        return (
            np.sum(w * fractions)
            / np.sum(w)
        )

    lo = lower.min()
    hi = upper.max()

    for _ in range(50):

        mid = (lo + hi) / 2

        if weighted_cdf(mid) >= 0.05:
            hi = mid
        else:
            lo = mid

    features["MAP_p5"] = hi

    ################################
    # 2. Hypotension burden
    ################################

    for threshold in [65, 55]:

        aut = 0.0
        hypo_sec = 0.0
        events = []

        event_start = None
        event_end = None

        for row in df_map.itertuples(index=False):

            start = row.start_sec
            end = row.end_sec

            duration = end - start

            d0 = threshold - row.MAP_start
            d1 = threshold - row.MAP_end

            ################################
            # Find hypotensive subinterval
            ################################

            if d0 <= 0 and d1 <= 0:

                if event_start is not None:

                    events.append(
                        event_end - event_start
                    )

                    event_start = None
                    event_end = None

                continue

            elif d0 > 0 and d1 > 0:

                h_start = start
                h_end = end

                area = (
                    duration * (d0 + d1) / 2
                )

            elif d0 > 0:

                fraction = d0 / (d0 - d1)

                h_start = start

                h_end = (
                    start + duration * fraction
                )

                area = (
                    (h_end - h_start) * d0 / 2
                )

            else:

                fraction = d1 / (d1 - d0)

                h_end = end

                h_start = (
                    end - duration * fraction
                )

                area = (
                    (h_end - h_start) * d1 / 2
                )

            hypo_sec += h_end - h_start
            aut += area

            ################################
            # Consolidate consecutive events
            ################################

            if event_start is None:

                event_start = h_start
                event_end = h_end

            elif abs(
                h_start - event_end
            ) <= 1e-6:

                event_end = h_end

            else:

                events.append(
                    event_end - event_start
                )

                event_start = h_start
                event_end = h_end

        if event_start is not None:

            events.append(
                event_end - event_start
            )

        events = [
            event / 60
            for event in events
            if event >= min_event_sec
        ]

        ################################
        # Convert to final predictors
        ################################

        features[f"AUT_{threshold}"] = (
            aut / 60
        )

        features[f"TWA_{threshold}"] = (
            aut / surgery_sec
        )

        features[f"hypo_dur_{threshold}"] = (
            hypo_sec / 60
        )

        features[f"hypo_fraction_{threshold}"] = (
            100 * hypo_sec / surgery_sec
        )

        features[f"num_hypo_events_{threshold}"] = (
            len(events)
        )

        features[f"len_hypo_event_avg_{threshold}"] = (
            np.mean(events) if events else 0.0
        )

    return features




def inspect_ge_art_complete_cycles(
    df,
    in_or,
    out_or
):

    from scipy.signal import find_peaks

    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)

    if in_or.tzinfo is None:
        in_or = in_or.tz_localize(
            "America/Los_Angeles"
        )

    if out_or.tzinfo is None:
        out_or = out_or.tz_localize(
            "America/Los_Angeles"
        )

    in_or = in_or.tz_convert("UTC")
    out_or = out_or.tz_convert("UTC")

    df_art = (
        df.loc[df["channel"] == "GE_ART"]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    records = []

    for row in df_art.itertuples(index=False):

        fs = float(row.sample_rate_hz)

        if not np.isfinite(fs) or fs <= 0:
            continue

        raw = np.asarray(
            row.raw_values,
            dtype=float
        )

        start = row.timestamp

        end = start + pd.Timedelta(
            seconds=len(raw) / fs
        )

        # Only inspect complete intraoperative fragments
        if start < in_or or end > out_or:
            continue

        if (
            len(raw) < 10
            or np.isin(
                raw,
                [-32767, -32768, -2048, 2047]
            ).any()
        ):
            continue

        pressure = (
            raw * row.gain_corrected
            + row.offset
        )

        if not np.isfinite(pressure).all():
            continue

        ################################
        # Preliminary fragment screening
        ################################

        mean_pressure = np.mean(pressure)

        pulse_range = (
            np.percentile(pressure, 95)
            - np.percentile(pressure, 5)
        )

        if (
            np.std(raw[:-1]) == 0
            or np.std(raw[1:]) == 0
        ):
            continue

        lag1 = np.corrcoef(
            raw[:-1],
            raw[1:]
        )[0, 1]

        valid = (
            30 <= mean_pressure <= 200
            and 10 <= pulse_range <= 200
            and lag1 >= 0.80
            and pressure.min() >= 0
            and pressure.max() <= 300
        )

        if not valid:
            continue

        ################################
        # Detect candidate diastolic troughs
        ################################

        troughs, _ = find_peaks(
            -pressure,
            distance=max(
                1, int(np.ceil(0.3 * fs))
            ),
            prominence=10
        )

        systolic_peaks, _ = find_peaks(
            pressure,
            distance=max(
                1, int(np.ceil(0.3 * fs))
            ),
            prominence=10
        )

        ################################
        # Identify candidate complete cycles
        ################################

        complete_cycles = 0

        cycle_maps = []
        cycle_periods = []

        for a, b in zip(
            troughs[:-1],
            troughs[1:]
        ):

            period = (b - a) / fs

            if not 0.3 <= period <= 3.0:
                continue

            # Require a systolic peak between troughs
            peaks_inside = systolic_peaks[
                (systolic_peaks > a)
                & (systolic_peaks < b)
            ]

            if len(peaks_inside) != 1:
                continue

            cycle = pressure[a:b]

            if len(cycle) == 0:
                continue

            complete_cycles += 1

            cycle_maps.append(
                np.mean(cycle)
            )

            cycle_periods.append(period)

        records.append({
            "LOG_ID": LOG_ID,
            "filename": row.filename,
            "timestamp": start,
            "sampling_frequency": fs,
            "fragment_duration_sec": len(raw) / fs,
            "fragment_mean_MAP": mean_pressure,
            "detected_troughs": len(troughs),
            "detected_systolic_peaks":
                len(systolic_peaks),
            "complete_cycles": complete_cycles,

            "cycle_mean_MAP": (
                np.average(
                    cycle_maps,
                    weights=cycle_periods
                )
                if cycle_maps else np.nan
            ),

            "cycle_duration_sec": (
                sum(cycle_periods)
            ),

            "cycle_mean_period_sec": (
                np.mean(cycle_periods)
                if cycle_periods else np.nan
            )
        })

    df_cycles = pd.DataFrame(records)

    return df_cycles




def assess_ge_art_fragment(
    raw,
    fs,
    gain,
    offset,
    use_autocorrelation=False
):

    from scipy.signal import find_peaks

    raw = np.asarray(raw, dtype=float)

    result = {
        "status": "Rejected",
        "MAP": np.nan,
        "MAP_method": None,
        "complete_cycles": 0,
        "accepted_cycles": 0,
        "accepted_intervals": [],
        "rejection_reason": None
    }

    # None means criterion is not assessable
    for q in range(1, 10):
        result[f"Q{q}"] = None

    ################################
    # 1. Digital integrity screening
    ################################

    if (
        len(raw) < 10
        or not np.isfinite(fs)
        or fs <= 0
    ):

        result["rejection_reason"] = "Invalid_fragment"

        return result

    if np.isin(
        raw,
        [-32767, -32768]
    ).any():

        result["rejection_reason"] = "Digital_sentinel"

        return result

    if np.isin(
        raw,
        [-2048, 2047]
    ).any():

        result["rejection_reason"] = "Suspected_saturation"

        return result

    ################################
    # Convert digital values to mmHg
    ################################

    pressure = raw * gain + offset

    if not np.isfinite(pressure).all():

        result["rejection_reason"] = "Nonfinite_pressure"

        return result

    ################################
    # Near-zero waveform screening
    ################################

    if np.mean(np.abs(pressure) < 5) >= 0.95:

        result["rejection_reason"] = "Near_zero"

        return result

    ################################
    # Flatline screening
    ################################

    if (
        np.std(raw[:-1]) == 0
        or np.std(raw[1:]) == 0
    ):

        result["rejection_reason"] = "Flatline"

        return result

    ################################
    # Optional autocorrelation screening
    ################################

    if use_autocorrelation:

        lag1 = np.corrcoef(
            raw[:-1],
            raw[1:]
        )[0, 1]

        if not np.isfinite(lag1) or lag1 < 0.80:

            result["rejection_reason"] = (
                "Low_autocorrelation"
            )

            return result

    ################################
    # 2. Preliminary pressure screening
    ################################

    fragment_map = np.mean(pressure)

    pulse_range = (
        np.percentile(pressure, 95)
        - np.percentile(pressure, 5)
    )

    if not (
        30 <= fragment_map <= 200
        and 10 <= pulse_range <= 200
        and pressure.min() >= 0
        and pressure.max() <= 300
    ):

        result["rejection_reason"] = (
            "Pressure_plausibility"
        )

        return result

    ################################
    # 3. Candidate cardiac cycle detection
    ################################

    min_distance = max(
        1,
        int(np.ceil(0.3 * fs))
    )

    troughs, _ = find_peaks(
        -pressure,
        distance=min_distance,
        prominence=10
    )

    systolic_peaks, _ = find_peaks(
        pressure,
        distance=min_distance,
        prominence=10
    )

    beats = []

    for a, b in zip(
        troughs[:-1],
        troughs[1:]
    ):

        period = (b - a) / fs

        peaks_inside = systolic_peaks[
            (systolic_peaks > a)
            & (systolic_peaks < b)
        ]

        if len(peaks_inside) != 1:
            continue

        cycle = pressure[a:b + 1]

        if len(cycle) < 3:
            continue

        sbp = np.max(cycle)
        dbp = np.min(cycle)

        pp = sbp - dbp

        cycle_map = np.mean(
            pressure[a:b]
        )

        hr = 60 / period

        ################################
        # Q9: Native frequency derivative
        ################################

        dy = np.diff(cycle)

        negative_dy = dy[dy < 0]

        mean_dyneg = (
            np.mean(negative_dy) * fs / 125
            if len(negative_dy) > 0
            else 0.0
        )

        ################################
        # Individual cardiac cycle criteria
        ################################

        beats.append({

            "start": a,

            "end": b,

            "SBP": sbp,

            "DBP": dbp,

            "MAP": cycle_map,

            "PP": pp,

            "HR": hr,

            "period": period,

            "Q1": bool(
                dbp < 20 or sbp > 300
            ),

            "Q2": bool(
                cycle_map < 30
                or cycle_map > 200
            ),

            "Q3": bool(
                hr < 20 or hr > 200
            ),

            "Q4": bool(
                pp < 20
            ),

            "Q5": None,

            "Q6": None,

            "Q7": None,

            "Q8": bool(
                abs(
                    pressure[b] - pressure[a]
                ) > 20
            ),

            "Q9": bool(
                mean_dyneg < -3
            )
        })

    result["complete_cycles"] = len(beats)

    ################################
    # 4. Complete cardiac cycles
    ################################

    if beats:

        ################################
        # Consecutive beat criteria
        ################################

        # Never compare across recording gaps

        for previous, current in zip(
            beats[:-1],
            beats[1:]
        ):

            if previous["end"] != current["start"]:
                continue

            current["Q5"] = bool(
                abs(
                    current["SBP"]
                    - previous["SBP"]
                ) > 20
            )

            previous["Q6"] = bool(
                abs(
                    current["DBP"]
                    - previous["DBP"]
                ) > 20
            )

            current["Q7"] = bool(
                abs(
                    current["period"]
                    - previous["period"]
                ) > 0.5
            )

        ################################
        # Identify accepted cardiac cycles
        ################################

        criteria = [
            f"Q{q}"
            for q in range(1, 10)
        ]

        accepted_beats = []

        for beat in beats:

            failed = any(
                beat[q] is True
                for q in criteria
            )

            if not failed:

                accepted_beats.append(beat)

        result["accepted_cycles"] = len(
            accepted_beats
        )

        ################################
        # Summarise assessable criteria
        ################################

        for q in criteria:

            evaluated = [
                beat[q]
                for beat in beats
                if beat[q] is not None
            ]

            result[q] = (
                any(evaluated)
                if evaluated
                else None
            )

        ################################
        # Reject only if no cardiac cycle passes
        ################################

        if not accepted_beats:

            result["rejection_reason"] = (
                "Beat_quality_failure"
            )

            return result

        ################################
        # Preserve accepted cardiac cycle intervals
        ################################

        result["accepted_intervals"] = [

            {
                "start_sec": beat["start"] / fs,

                "end_sec": beat["end"] / fs,

                "MAP": float(beat["MAP"])
            }

            for beat in accepted_beats
        ]

        ################################
        # Duration-weighted MAP
        ################################

        result["MAP"] = float(
            np.average(
                [
                    beat["MAP"]
                    for beat in accepted_beats
                ],
                weights=[
                    beat["period"]
                    for beat in accepted_beats
                ]
            )
        )

        result["MAP_method"] = "Cardiac_cycle_mean"

        ################################
        # Determine fragment acceptance status
        ################################

        if len(accepted_beats) == len(beats):

            result["status"] = "Accepted_complete"

        else:

            result["status"] = "Accepted_partial"

        return result

    ################################
    # 5. Incomplete cardiac cycles
    ################################

    # This section is reached only when no
    # complete cardiac cycles were identified.

    dy = np.diff(pressure)

    negative_dy = dy[dy < 0]

    mean_dyneg = (
        np.mean(negative_dy) * fs / 125
        if len(negative_dy) > 0
        else 0.0
    )

    ################################
    # Assess available jSQI criteria
    ################################

    result["Q1"] = bool(pressure.min() < 20 or pressure.max() > 300)
    result["Q2"] = bool(fragment_map < 30 or fragment_map > 200)
    result["Q9"] = bool(mean_dyneg < -3)

    ################################
    # Reject incomplete fragments
    # only if assessable criteria fail
    ################################

    if any(result[q] is True  for q in ["Q1", "Q2", "Q9"]):
        result["rejection_reason"] = ("Fragment_quality_failure")
        return result

    ################################
    # Accept incomplete fragment
    ################################
    result["status"] = "Accepted_incomplete"
    result["MAP"] = fragment_map
    result["MAP_method"] = "Fragment_mean"

    return result


def convert_invp1_map_to_intervals(df_map):

    df = df_map.copy()

    if "timestamp" not in df.columns:
        df = df.reset_index()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise"
    )

    df = (
        df.sort_values("timestamp")
        .reset_index(drop=True)
    )

    if df["timestamp"].duplicated().any():

        raise ValueError(
            "Duplicated INVP1 MAP timestamps"
        )

    valid = (
        np.isfinite(df["MAP"])
        & df["MAP"].between(20, 200)
    )

    df = df.loc[valid].copy()

    intervals = pd.DataFrame({

        "start_timestamp":
            df["timestamp"],

        "end_timestamp":
            df["timestamp"]
            + pd.Timedelta(seconds=1),

        "MAP_start":
            df["MAP"],

        "MAP_end":
            df["MAP"],

        "source":
            "observed",

        "channel":
            "INVP1"
    })

    return intervals.reset_index(drop=True)


def assess_map_interval_overlap(
    df_invp1,
    df_ge_art,
    in_or,
    out_or
):

    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)

    if in_or.tzinfo is None:
        in_or = in_or.tz_localize(
            "America/Los_Angeles"
        )

    if out_or.tzinfo is None:
        out_or = out_or.tz_localize(
            "America/Los_Angeles"
        )

    in_or = in_or.tz_convert("UTC")
    out_or = out_or.tz_convert("UTC")

    surgery_sec = (
        out_or - in_or
    ).total_seconds()

    if surgery_sec <= 0:
        raise ValueError("Invalid surgical duration")

    ################################
    # Prepare interval boundaries
    ################################

    def prepare_intervals(df):

        df = df.copy()

        df["start_timestamp"] = pd.to_datetime(
            df["start_timestamp"],
            utc=True,
            errors="raise"
        )

        df["end_timestamp"] = pd.to_datetime(
            df["end_timestamp"],
            utc=True,
            errors="raise"
        )

        starts = (
            df["start_timestamp"] - in_or
        ).dt.total_seconds().to_numpy()

        ends = (
            df["end_timestamp"] - in_or
        ).dt.total_seconds().to_numpy()

        starts = np.maximum(starts, 0)
        ends = np.minimum(ends, surgery_sec)

        valid = ends > starts

        intervals = np.column_stack([
            starts[valid],
            ends[valid]
        ])

        intervals = intervals[
            np.argsort(intervals[:, 0])
        ]

        if np.any(
            intervals[1:, 0]
            < intervals[:-1, 1] - 1e-6
        ):

            raise ValueError(
                "Overlapping intervals within channel"
            )

        return intervals

    ################################
    # Separate observed and
    # interpolated MAP
    ################################

    invp1 = prepare_intervals(df_invp1)

    ge_observed = prepare_intervals(
        df_ge_art.loc[
            df_ge_art["source"] == "observed"
        ]
    )

    ge_interpolated = prepare_intervals(
        df_ge_art.loc[
            df_ge_art["source"] == "interpolated"
        ]
    )

    ge_total = prepare_intervals(df_ge_art)

    ################################
    # Calculate interval duration
    ################################

    def total_duration(intervals):

        return np.sum(
            intervals[:, 1]
            - intervals[:, 0]
        )

    ################################
    # Calculate intersection duration
    ################################

    def intersection_duration(a, b):

        i = 0
        j = 0
        overlap = 0.0

        while i < len(a) and j < len(b):

            start = max(
                a[i, 0],
                b[j, 0]
            )

            end = min(
                a[i, 1],
                b[j, 1]
            )

            if end > start:
                overlap += end - start

            if a[i, 1] <= b[j, 1]:
                i += 1
            else:
                j += 1

        return overlap

    ################################
    # Individual channel coverage
    ################################

    invp1_sec = total_duration(invp1)

    ge_observed_sec = total_duration(
        ge_observed
    )

    ge_interpolated_sec = total_duration(
        ge_interpolated
    )

    ge_total_sec = total_duration(
        ge_total
    )

    ################################
    # Simultaneous MAP availability
    ################################

    observed_overlap_sec = (
        intersection_duration(
            invp1,
            ge_observed
        )
    )

    interpolated_overlap_sec = (
        intersection_duration(
            invp1,
            ge_interpolated
        )
    )

    ################################
    # Potential consolidated coverage
    ################################

    combined_observed_sec = (
        invp1_sec
        + ge_observed_sec
        - observed_overlap_sec
    )

    combined_total_sec = (
        invp1_sec
        + ge_total_sec
        - observed_overlap_sec
        - interpolated_overlap_sec
    )

    best_observed_sec = max(
        invp1_sec,
        ge_observed_sec
    )

    best_total_sec = max(
        invp1_sec,
        ge_total_sec
    )

    def coverage(seconds):
        return 100 * seconds / surgery_sec

    ################################
    # Return feasibility metrics
    ################################

    return {

        "surgery_minutes":
            surgery_sec / 60,

        "INVP1_observed_coverage_pct":
            coverage(invp1_sec),

        "GE_ART_observed_coverage_pct":
            coverage(ge_observed_sec),

        "GE_ART_interpolated_coverage_pct":
            coverage(ge_interpolated_sec),

        "GE_ART_total_coverage_pct":
            coverage(ge_total_sec),

        "observed_overlap_min":
            observed_overlap_sec / 60,

        "interpolated_overlap_min":
            interpolated_overlap_sec / 60,

        "observed_overlap_pct":
            coverage(observed_overlap_sec),

        "combined_observed_coverage_pct":
            coverage(combined_observed_sec),

        "combined_total_coverage_pct":
            coverage(combined_total_sec),

        "best_single_observed_coverage_pct":
            coverage(best_observed_sec),

        "best_single_total_coverage_pct":
            coverage(best_total_sec),

        "observed_coverage_gain_pp":
            coverage(
                combined_observed_sec
                - best_observed_sec
            ),

        "total_coverage_gain_pp":
            coverage(
                combined_total_sec
                - best_total_sec
            ),

        "best_observed_channel": (
            "None"
            if best_observed_sec == 0
            else "INVP1"
            if invp1_sec >= ge_observed_sec
            else "GE_ART"
        )
    }



def select_dual_channel_cohort(
    target=1000,
    random_state=42
):

    ################################
    # 1. Prepare candidate pool
    ################################

    df_candidates = (
        prepare_abp_validation_candidates()
    )

    df_candidates = (
        df_candidates.loc[
            df_candidates["recording_type"]
            == "CB+IP"
        ]
        .drop_duplicates("LOG_ID")
        .sample(
            frac=1,
            random_state=random_state
        )
        .reset_index(drop=True)
    )

    print("\nDual-channel candidate pool:")

    print(
        f"Candidate LOG_IDs: "
        f"{df_candidates['LOG_ID'].nunique():,}"
    )

    print(
        f"Unique patients: "
        f"{df_candidates['MRN'].nunique():,}"
    )

    ################################
    # 2. Load aligned waveform inventory
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned = df_aligned.loc[
        df_aligned["LOG_ID"].isin(
            df_candidates["LOG_ID"]
        )
    ].copy()

    grouped = df_aligned.groupby("LOG_ID")

    ################################
    # 3. Prepare output directory
    ################################

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_validation",
        "ART_dual_channel_1000"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    cohort_path = os.path.join(
        output_dir,
        "ART_dual_channel_cohort.parquet"
    )

    screening_path = os.path.join(
        output_dir,
        "ART_dual_channel_screening.csv"
    )

    ################################
    # 4. Resume previous screening
    ################################

    selected = []
    screening = []
    inspected_ids = set()

    if os.path.exists(cohort_path):

        selected = pd.read_parquet(
            cohort_path
        ).to_dict("records")

    if os.path.exists(screening_path):

        screening = pd.read_csv(
            screening_path,
            dtype={"LOG_ID": str}
        ).to_dict("records")

        inspected_ids = {
            record["LOG_ID"]
            for record in screening
        }

    print(
        f"\nPreviously selected: "
        f"{len(selected):,}"
    )

    print(
        f"Previously inspected: "
        f"{len(inspected_ids):,}"
    )

    ################################
    # 5. Cache archive inspection results
    ################################

    archive_cache = {}

    required_channels = {
        "INVP1",
        "GE_ART"
    }

    ################################
    # 6. Inspect candidate procedures
    ################################

    pending = df_candidates.loc[
        ~df_candidates["LOG_ID"].isin(
            inspected_ids
        )
    ]

    progress = tqdm(
        pending.itertuples(index=False),
        total=len(pending),
        desc="Selecting dual-channel LOG_IDs",
        unit="procedure"
    )

    for row in progress:

        if len(selected) >= target:
            break

        log_id = row.LOG_ID

        files = (
            grouped.get_group(log_id)
            .drop_duplicates("filepath")
            .sort_values("waveform_start")
        )

        available = set()

        inspected_files = 0
        inspection_errors = 0

        ################################
        # Inspect middle CB/IP archives first
        ################################

        priority_indices = []

        for recording_type in ["CB", "IP"]:

            subset = files.loc[
                files["recording_type"]
                == recording_type
            ]

            if not subset.empty:

                priority_indices.append(
                    subset.index[len(subset) // 2]
                )

        remaining_indices = [
            idx for idx in files.index
            if idx not in priority_indices
        ]

        ordered_files = files.loc[
            priority_indices
            + remaining_indices
        ]

        ################################
        # Verify actual XML channel names
        ################################

        for file in ordered_files.itertuples(
            index=False
        ):

            filepath = file.filepath

            try:

                if filepath not in archive_cache:

                    archive_cache[filepath] = (
                        inspect_abp_channels(
                            filepath
                        )
                    )

                available.update(
                    archive_cache[filepath]
                )

                inspected_files += 1

            except Exception:

                inspection_errors += 1

            if required_channels.issubset(
                available
            ):
                break

        ################################
        # Record channel availability
        ################################

        has_invp1 = "INVP1" in available

        has_ge_art = "GE_ART" in available

        has_both = has_invp1 and has_ge_art

        screening.append({

            "LOG_ID": log_id,

            "has_INVP1": has_invp1,

            "has_GE_ART": has_ge_art,

            "has_both_channels": has_both,

            "inspected_files": inspected_files,

            "inspection_errors": inspection_errors
        })

        if has_both:

            record = row._asdict()

            record.update({

                "has_INVP1": True,

                "has_GE_ART": True,

                "available_abp_channels":
                    "INVP1+GE_ART",

                "inspected_files":
                    inspected_files
            })

            selected.append(record)

        progress.set_postfix({

            "selected": (
                f"{len(selected)}/{target}"
            ),

            "screened": len(screening)
        })

        ################################
        # 7. Save periodic checkpoints
        ################################

        if (
            len(screening) % 50 == 0
            or len(selected) >= target
        ):

            if selected:

                pd.DataFrame(
                    selected
                ).to_parquet(
                    cohort_path,
                    index=False
                )

            pd.DataFrame(
                screening
            ).to_csv(
                screening_path,
                index=False
            )

    ################################
    # 8. Final cohort
    ################################

    df_selected = pd.DataFrame(selected)

    df_screening = pd.DataFrame(screening)

    if not df_selected.empty:

        df_selected.to_parquet(
            cohort_path,
            index=False
        )

    if not df_screening.empty:

        df_screening.to_csv(
            screening_path,
            index=False
        )

    ################################
    # 9. Final summary
    ################################

    print("\nDual-channel selection summary:")

    print(
        f"Target LOG_IDs: {target:,}"
    )

    print(
        f"Screened LOG_IDs: "
        f"{len(df_screening):,}"
    )

    print(
        f"Selected LOG_IDs: "
        f"{len(df_selected):,}"
    )

    if not df_selected.empty:

        print(
            f"Unique patients: "
            f"{df_selected['MRN'].nunique():,}"
        )

        print(
            "\nSurgical duration distribution:"
        )

        print(
            df_selected[
                "surgical_duration_min"
            ].describe().round(2)
        )

        print(
            "\nDuration groups:"
        )

        print(
            df_selected["duration_group"]
            .value_counts()
            .to_string()
        )

    if not df_screening.empty:

        print(
            f"\nDual-channel identification rate: "
            f"{100 * len(df_selected) / len(df_screening):.2f}%"
        )

        print(
            f"Archive inspection errors: "
            f"{df_screening['inspection_errors'].sum():,}"
        )

    print(f"\nExported to: {output_dir}")

    return df_selected


def load_art_segments_for_screening(df_files):

    target_channels = {
        "INVP1",
        "GE_ART"
    }

    segments = []

    df_files = (
        df_files
        .drop_duplicates("filepath")
        .sort_values("waveform_start")
    )

    for row in df_files.itertuples(index=False):

        for seg in decode_waveform_file(
            row.filepath
        ):

            if seg["channel"] not in target_channels:
                continue

            segments.append({
                **seg,
                "filename": row.filename
            })

    if not segments:

        return pd.DataFrame(
            columns=[
                "channel",
                "timestamp",
                "filename",
                "raw_values",
                "sample_rate_hz"
            ]
        )

    df = pd.DataFrame(segments)

    ################################
    # Preserve original timestamps
    ################################

    df["timestamp_original"] = (
        df["timestamp"].copy()
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp_original"],
        format="ISO8601",
        utc=True,
        errors="coerce"
    )

    if df["timestamp"].isna().any():

        raise ValueError(
            "Invalid ART waveform timestamps"
        )

    return df



def screen_invp1_coverage(
    df_segments,
    in_or,
    out_or,
    return_intervals=False,
    timestamp_aligned=False
):

    ################################
    # 1. Reconstruct INVP1 blocks
    ################################

    if timestamp_aligned:
        blocks = reconstruct_invp1_timestamp_blocks(
            df_segments,
            "INVP1"
        )

    else:
        blocks = reconstruct_waveform_blocks(
            df_segments,
            "INVP1"
        )

    if not blocks:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 2. Restrict to surgical period
    ################################

    blocks, surgery_min = (
        restrict_waveform_to_surgery(
            blocks,
            in_or,
            out_or
        )
    )

    if not blocks:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 3. Check finite samples
    ################################

    finite_samples = sum(
        np.isfinite(
            block["signal"]
        ).sum()
        for block in blocks
    )

    if finite_samples == 0:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 4. Extract candidate beats
    ################################

    beat_tables = []

    for block_id, block in enumerate(blocks):

        beats = extract_abp_beat_features(
            block["signal"],
            block["fs"]
        )

        if not beats.empty:

            beats.insert(
                0,
                "block_id",
                block_id
            )

            beat_tables.append(beats)

    if not beat_tables:
        return pd.DataFrame() if return_intervals else 0.0

    df_beats = pd.concat(
        beat_tables,
        ignore_index=True
    )

    ################################
    # 5. Apply existing jSQI
    ################################

    df_quality = assess_abp_jsqi(
        df_beats
    )

    if df_quality.empty:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 6. Retain accepted beats
    ################################

    quality_blocks = []

    for block_id, block in enumerate(blocks):

        raw = block["signal"]

        accepted = np.zeros(
            len(raw),
            dtype=bool
        )

        local = df_quality.loc[
            (df_quality["block_id"] == block_id)
            & (~df_quality["Final_bad"])
        ]

        for beat in local.itertuples(index=False):

            a = int(beat.native_start)
            b = int(beat.native_end)

            accepted[a:b] = True

        accepted &= np.isfinite(raw)

        cleaned = np.full(
            len(raw),
            np.nan
        )

        cleaned[accepted] = raw[accepted]

        quality_blocks.append({
            **block,
            "filtered": cleaned
        })

    ################################
    # 7. Existing ABP postprocessing
    ################################

    processed = postprocess_abp_blocks(
        quality_blocks
    )

    if not processed:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 8. Consolidate valid INVP1 MAP
    ################################

    df_map = consolidate_abp_map_timeseries(
        processed,
        min_coverage=0.90,
        allowed_channels=("INVP1",)
    )

    if df_map.empty:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 9. Convert to nonoverlapping
    #    MAP intervals
    ################################

    intervals = convert_invp1_map_to_intervals(
        df_map
    )

    if intervals.empty:
        return pd.DataFrame() if return_intervals else 0.0

    ################################
    # 10. Calculate observed duration
    ################################

    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)

    if in_or.tzinfo is None:
        in_or = in_or.tz_localize(
            "America/Los_Angeles"
        )

    if out_or.tzinfo is None:
        out_or = out_or.tz_localize(
            "America/Los_Angeles"
        )

    in_or = in_or.tz_convert("UTC")
    out_or = out_or.tz_convert("UTC")

    starts = (
        intervals["start_timestamp"] - in_or
    ).dt.total_seconds().to_numpy()

    ends = (
        intervals["end_timestamp"] - in_or
    ).dt.total_seconds().to_numpy()

    surgery_sec = (
        out_or - in_or
    ).total_seconds()

    starts = np.maximum(starts, 0)
    ends = np.minimum(ends, surgery_sec)

    observed_sec = np.maximum(
        ends - starts,
        0
    ).sum()

    if observed_sec > surgery_sec + 1e-6:

        raise ValueError(
            "INVP1 coverage exceeds surgical duration"
        )

    if return_intervals:

        intervals = intervals.copy()

        intervals["start_sec"] = starts
        intervals["end_sec"] = ends

        intervals["duration_sec"] = (
            intervals["end_sec"]
            - intervals["start_sec"]
        )

        intervals = intervals.loc[
            intervals["duration_sec"] > 0
        ].reset_index(drop=True)

        return intervals

    return float(observed_sec)


def screen_ge_art_coverage(
    df_segments,
    in_or,
    out_or
):

    (
        df_observed,
        _,
        surgery_sec
    ) = extract_ge_art_map_intervals(
        df_segments,
        in_or=in_or,
        out_or=out_or,
        max_gap_sec=0.0
    )

    if df_observed.empty:
        return 0.0

    observed_sec = (
        df_observed["duration_sec"].sum()
    )

    if observed_sec > surgery_sec + 1e-6:

        raise ValueError(
            "GE_ART coverage exceeds surgical duration"
        )

    return float(observed_sec)    


def screen_art_channels_full_cohort(
    checkpoint_every=10,
    retry_errors=False,
    min_coverage_pct=0.0
):

    import contextlib
    from pathlib import Path

    ################################
    # 1. Output configuration
    ################################

    output_dir = (
        Path(CACHE_PATH)
        / "waveform_validation"
        / "ART_channel_selection"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "ART_channel_selection.csv"
    )

    temporary_path = (
        output_dir
        / "ART_channel_selection.tmp.csv"
    )

    if checkpoint_every < 1:
        raise ValueError(
            "checkpoint_every must be positive"
        )

    if not 0 <= min_coverage_pct <= 100:
        raise ValueError(
            "Invalid minimum coverage threshold"
        )

    ################################
    # 2. Load aligned inventory once
    ################################

    df_aligned = pd.read_parquet(
        PARQUET_M_WAVEFORM_ALIGNED_TS
    )

    df_aligned = df_aligned.loc[
        df_aligned["LOG_ID"].notna()
    ].copy()

    df_aligned["LOG_ID"] = (
        df_aligned["LOG_ID"].astype(str)
    )

    df_aligned["IN_OR_DTTM"] = pd.to_datetime(
        df_aligned["IN_OR_DTTM"],
        errors="coerce"
    )

    df_aligned["OUT_OR_DTTM"] = pd.to_datetime(
        df_aligned["OUT_OR_DTTM"],
        errors="coerce"
    )

    grouped = df_aligned.groupby(
        "LOG_ID",
        sort=False
    )

    all_ids = sorted(grouped.groups.keys())

    total_procedures = len(all_ids)

    print("\nART channel screening")
    print("=====================")

    print(
        f"Total LOG_IDs: {total_procedures:,}"
    )

    print(
        f"Minimum coverage threshold: "
        f"{min_coverage_pct:.2f}%"
    )

    ################################
    # 3. Resume existing results
    ################################

    records = {}

    if output_path.exists():

        df_previous = pd.read_csv(
            output_path,
            dtype={"LOG_ID": str}
        )

        if df_previous["LOG_ID"].duplicated().any():

            raise ValueError(
                "Duplicate LOG_IDs in existing registry"
            )

        if not np.allclose(
            df_previous["min_coverage_pct"],
            min_coverage_pct
        ):

            raise ValueError(
                "Existing registry uses a different "
                "minimum coverage threshold"
            )

        records = {
            row["LOG_ID"]: row
            for row in df_previous.to_dict("records")
            if row["LOG_ID"] in grouped.groups
        }

    ################################
    # 4. Prepare pending procedures
    ################################

    pending_ids = []

    for log_id in all_ids:

        if log_id not in records:

            pending_ids.append(log_id)

        elif (
            retry_errors
            and records[log_id]["ART_selection_status"]
            == "Processing_error"
        ):

            pending_ids.append(log_id)

    print(
        f"Previously processed: {len(records):,}"
    )

    print(
        f"Pending procedures: {len(pending_ids):,}"
    )

    ################################
    # Process known validation cases
    # first on a new run
    ################################

    priority_ids = [
        "278a881bcabf19b7",
        "9ecc1889cb4ac438",
        "d1fc26017be3cc30"
    ]

    pending_ids = (
        [
            log_id
            for log_id in priority_ids
            if log_id in pending_ids
        ]
        +
        [
            log_id
            for log_id in pending_ids
            if log_id not in priority_ids
        ]
    )

    ################################
    # 5. Safe checkpoint function
    ################################

    def save_checkpoint():

        if not records:
            return

        df_checkpoint = pd.DataFrame(
            list(records.values())
        )

        df_checkpoint = (
            df_checkpoint
            .sort_values("LOG_ID")
            .reset_index(drop=True)
        )

        df_checkpoint.to_csv(
            temporary_path,
            index=False
        )

        # Atomic replacement protects the
        # previous CSV if writing is interrupted
        os.replace(
            temporary_path,
            output_path
        )

    ################################
    # 6. Progress monitoring
    ################################

    session_processed = 0

    consecutive_errors = 0

    progress = tqdm(
        pending_ids,
        desc="ART channel screening",
        unit="procedure",
        dynamic_ncols=True
    )

    ################################
    # 7. Screen each LOG_ID
    ################################

    try:

        with open(
            os.devnull,
            "w"
        ) as quiet:

            for log_id in progress:

                record = {

                    "LOG_ID": log_id,

                    "recording_type": None,

                    "surgery_minutes": np.nan,

                    "INVP1_available": None,
                    "GE_ART_available": None,

                    "INVP1_SQA_pass": None,
                    "GE_ART_SQA_pass": None,

                    "INVP1_observed_sec": np.nan,
                    "GE_ART_observed_sec": np.nan,

                    "INVP1_coverage_pct": np.nan,
                    "GE_ART_coverage_pct": np.nan,

                    "INVP1_status": "Not_assessed",
                    "GE_ART_status": "Not_assessed",

                    "ART_selected_channel": None,

                    "ART_observed_coverage_pct":
                        np.nan,

                    "ART_observed_missing_pct":
                        np.nan,

                    "ART_selection_status":
                        "Not_assessed",

                    "min_coverage_pct":
                        min_coverage_pct,

                    "error": None
                }

                try:

                    df_files = grouped.get_group(
                        log_id
                    )

                    ################################
                    # 8. Validate surgical metadata
                    ################################

                    in_values = (
                        df_files["IN_OR_DTTM"]
                        .dropna()
                        .unique()
                    )

                    out_values = (
                        df_files["OUT_OR_DTTM"]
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
                        "MRN" in df_files.columns
                        and df_files["MRN"].nunique() != 1
                    ):

                        raise ValueError(
                            "Inconsistent patient identifier"
                        )

                    in_or = pd.Timestamp(
                        in_values[0]
                    )

                    out_or = pd.Timestamp(
                        out_values[0]
                    )

                    if in_or.tzinfo is None:

                        in_or = in_or.tz_localize(
                            "America/Los_Angeles"
                        )

                    if out_or.tzinfo is None:

                        out_or = out_or.tz_localize(
                            "America/Los_Angeles"
                        )

                    in_or = in_or.tz_convert("UTC")
                    out_or = out_or.tz_convert("UTC")

                    surgery_sec = (
                        out_or - in_or
                    ).total_seconds()

                    if surgery_sec <= 0:

                        raise ValueError(
                            "Invalid surgical duration"
                        )

                    record["surgery_minutes"] = (
                        surgery_sec / 60
                    )

                    record["recording_type"] = (
                        "+".join(
                            sorted(
                                df_files["recording_type"]
                                .dropna()
                                .astype(str)
                                .unique()
                            )
                        )
                    )

                    ################################
                    # 9. Decode ART channels
                    ################################

                    df_segments = (
                        load_art_segments_for_screening(
                            df_files
                        )
                    )

                    available = set(
                        df_segments["channel"]
                    )

                    record["INVP1_available"] = (
                        "INVP1" in available
                    )

                    record["GE_ART_available"] = (
                        "GE_ART" in available
                    )

                    ################################
                    # 10. Independently assess
                    #     each ART channel
                    ################################

                    channel_errors = []

                    screeners = {

                        "INVP1":
                            screen_invp1_coverage,

                        "GE_ART":
                            screen_ge_art_coverage
                    }

                    for channel, screener in (
                        screeners.items()
                    ):

                        if channel not in available:

                            record[
                                f"{channel}_status"
                            ] = "Unavailable"

                            record[
                                f"{channel}_SQA_pass"
                            ] = False

                            record[
                                f"{channel}_observed_sec"
                            ] = 0.0

                            record[
                                f"{channel}_coverage_pct"
                            ] = 0.0

                            continue

                        try:

                            df_channel = (
                                df_segments.loc[
                                    df_segments["channel"]
                                    == channel
                                ]
                            )

                            ################################
                            # Suppress verbose internal
                            # validation output
                            ################################

                            with (
                                contextlib.redirect_stdout(
                                    quiet
                                ),
                                contextlib.redirect_stderr(
                                    quiet
                                )
                            ):

                                observed_sec = screener(
                                    df_channel,
                                    in_or,
                                    out_or
                                )

                            if (
                                not np.isfinite(observed_sec)
                                or observed_sec < 0
                                or observed_sec
                                > surgery_sec + 1e-6
                            ):

                                raise ValueError(
                                    "Invalid MAP coverage"
                                )

                            coverage_pct = min(
                                100.0,
                                100 * observed_sec
                                / surgery_sec
                            )

                            passed = (
                                observed_sec > 0
                                and coverage_pct
                                >= min_coverage_pct
                            )

                            record[
                                f"{channel}_observed_sec"
                            ] = observed_sec

                            record[
                                f"{channel}_coverage_pct"
                            ] = coverage_pct

                            record[
                                f"{channel}_SQA_pass"
                            ] = passed

                            if passed:

                                status = "Pass"

                            elif observed_sec == 0:

                                status = "No_valid_MAP"

                            else:

                                status = "Low_coverage"

                            record[
                                f"{channel}_status"
                            ] = status

                        except Exception as e:

                            record[
                                f"{channel}_status"
                            ] = "Error"

                            channel_errors.append(
                                f"{channel}: "
                                f"{type(e).__name__}: {e}"
                            )

                    ################################
                    # 11. Do not select if a channel
                    #     could not be assessed
                    ################################

                    if channel_errors:

                        raise RuntimeError(
                            " | ".join(channel_errors)
                        )

                    ################################
                    # 12. Select best eligible channel
                    ################################

                    invp1_pass = record[
                        "INVP1_SQA_pass"
                    ]

                    ge_art_pass = record[
                        "GE_ART_SQA_pass"
                    ]

                    invp1_sec = record[
                        "INVP1_observed_sec"
                    ]

                    ge_art_sec = record[
                        "GE_ART_observed_sec"
                    ]

                    selected = None

                    if invp1_pass and ge_art_pass:

                        # Compare unrounded durations.
                        # GE_ART preferred if identical.

                        if invp1_sec > ge_art_sec:

                            selected = "INVP1"

                        else:

                            selected = "GE_ART"

                        status = "Both_pass"

                    elif invp1_pass:

                        selected = "INVP1"

                        status = "INVP1_only_pass"

                    elif ge_art_pass:

                        selected = "GE_ART"

                        status = "GE_ART_only_pass"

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

                    if selected is not None:

                        selected_coverage = record[
                            f"{selected}_coverage_pct"
                        ]

                        record[
                            "ART_observed_coverage_pct"
                        ] = selected_coverage

                        record[
                            "ART_observed_missing_pct"
                        ] = (
                            100 - selected_coverage
                        )

                    else:

                        record[
                            "ART_observed_coverage_pct"
                        ] = 0.0

                        record[
                            "ART_observed_missing_pct"
                        ] = 100.0

                    consecutive_errors = 0

                except Exception as e:

                    record[
                        "ART_selection_status"
                    ] = "Processing_error"

                    record["error"] = (
                        f"{type(e).__name__}: {e}"
                    )

                    consecutive_errors += 1

                    tqdm.write(
                        f"Error {log_id}: "
                        f"{record['error']}"
                    )

                ################################
                # 13. Record completed procedure
                ################################

                records[log_id] = record

                session_processed += 1

                progress.set_postfix({

                    "completed":
                        f"{len(records)}/{total_procedures}",

                    "selected":
                        record["ART_selected_channel"]
                        or "None",

                    "coverage":
                        f"{record['ART_observed_coverage_pct']:.2f}%",

                    "status":
                        record["ART_selection_status"]
                })

                if log_id in priority_ids:

                    tqdm.write(
                        f"{log_id} | "
                        f"INVP1="
                        f"{record['INVP1_coverage_pct']:.3f}% | "
                        f"GE_ART="
                        f"{record['GE_ART_coverage_pct']:.3f}% | "
                        f"Selected="
                        f"{record['ART_selected_channel']}"
                    )

                ################################
                # 14. Periodic checkpoints
                ################################

                if (
                    session_processed
                    % checkpoint_every == 0
                    or log_id in priority_ids
                ):

                    save_checkpoint()

                ################################
                # Stop if systematic errors occur
                ################################

                if consecutive_errors >= 10:

                    tqdm.write(
                        "\nStopped after 10 consecutive "
                        "processing errors. "
                        "Checkpoint preserved."
                    )

                    break

    except KeyboardInterrupt:

        print(
            "\nScreening interrupted. "
            "Saving completed results."
        )

    finally:

        save_checkpoint()

        progress.close()

    ################################
    # 15. Final summary
    ################################

    df_results = pd.DataFrame(
        list(records.values())
    )

    if df_results.empty:

        print("No completed results.")
        return df_results

    print("\nART channel selection summary")
    print("=============================")

    print(
        f"Total candidate LOG_IDs: "
        f"{total_procedures:,}"
    )

    print(
        f"Processed LOG_IDs: "
        f"{len(df_results):,}"
    )

    print(
        f"Remaining LOG_IDs: "
        f"{total_procedures - len(df_results):,}"
    )

    print("\nChannel availability:")

    for channel in ["INVP1", "GE_ART"]:

        available_count = (
            df_results[f"{channel}_available"]
            .eq(True)
            .sum()
        )

        passed_count = (
            df_results[f"{channel}_SQA_pass"]
            .eq(True)
            .sum()
        )

        print(
            f"{channel}: "
            f"{available_count:,} available | "
            f"{passed_count:,} passed SQA"
        )

    print("\nSelection status:")

    print(
        df_results["ART_selection_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nSelected channel:")

    print(
        df_results["ART_selected_channel"]
        .fillna("None")
        .value_counts()
        .to_string()
    )

    ################################
    # 16. Compare processing strategies
    ################################

    n_invp1 = (
        df_results["INVP1_SQA_pass"]
        .eq(True)
        .sum()
    )

    n_ge_art = (
        df_results["GE_ART_SQA_pass"]
        .eq(True)
        .sum()
    )

    n_selected = (
        df_results["ART_selected_channel"]
        .notna()
        .sum()
    )

    n = len(df_results)

    df_comparison = pd.DataFrame([

        {
            "Strategy": "INVP1 only",
            "Usable_LOG_IDs": n_invp1,
            "Usable_pct": 100 * n_invp1 / n
        },

        {
            "Strategy": "GE_ART only",
            "Usable_LOG_IDs": n_ge_art,
            "Usable_pct": 100 * n_ge_art / n
        },

        {
            "Strategy": "Channel selection",
            "Usable_LOG_IDs": n_selected,
            "Usable_pct": 100 * n_selected / n
        }
    ])

    print("\nART availability comparison:")

    print(
        df_comparison.round(3)
        .to_string(index=False)
    )

    print(
        "\nObserved MAP coverage "
        "of selected channels:"
    )

    print(
        df_results.loc[
            df_results["ART_selected_channel"]
            .notna(),
            "ART_observed_coverage_pct"
        ].describe().round(3)
    )

    print(f"\nExported to: {output_path}")

    return df_results


def load_art_segments_v4(df_files):

    target_channels = {"INVP1", "GE_ART"}

    segments = []
    errors = []

    df_files = (
        df_files
        .drop_duplicates("filepath")
        .sort_values("waveform_start")
    )

    for row in df_files.itertuples(index=False):

        try:

            decoded = decode_waveform_file(row.filepath)

        except Exception as e:

            # Skip only the unsuccessful archive.
            # Continue processing the same LOG_ID.

            errors.append({
                "filename": row.filename,
                "error": f"{type(e).__name__}: {e}"
            })

            continue

        for seg in decoded:

            if seg["channel"] not in target_channels:
                continue

            segments.append({
                **seg,
                "filename": row.filename
            })

    if not segments:

        return pd.DataFrame(
            columns=[
                "channel",
                "timestamp",
                "filename",
                "raw_values",
                "sample_rate_hz"
            ]
        ), errors

    df = pd.DataFrame(segments)

    df["timestamp_original"] = df["timestamp"].copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp_original"],
        format="ISO8601",
        utc=True,
        errors="coerce"
    )

    # Reject only fragments with invalid timestamps.
    invalid = df["timestamp"].isna()

    for filename, count in (
        df.loc[invalid, "filename"]
        .value_counts()
        .items()
    ):

        errors.append({
            "filename": filename,
            "error": f"Invalid fragment timestamps: {count}"
        })

    df = df.loc[~invalid].reset_index(drop=True)

    return df, errors



def correct_invp1_fragment_timestamps(df_segments):
    """Correct locally compensated INVP1 timestamp discrepancies."""

    df = df_segments.copy().reset_index(drop=True)
    df["timestamp_before_v5"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    shifts = np.zeros(len(df), dtype=np.int8)

    ONE_SEC_NS = 1_000_000_000
    EXPECTED_FS = 100
    EXPECTED_POINTS = 100
    INVALID_VALUES = [-32767, -32768]

    stats = {
        "candidate_corrections": 0,
        "corrected_fragments": 0,
        "ambiguous_timing": 0,
        "ineligible_payload": 0,
        "duplicate_payload": 0,
        "seam_failure": 0
    }

    # Preserve decoder-returned order within each archive
    invp1 = df.loc[df["channel"] == "INVP1"]

    for filename, group in invp1.groupby("filename", sort=False):

        indices = group.index.to_numpy()
        timestamps = group["timestamp_before_v5"].astype("int64").to_numpy()
        raw_values = group["raw_values"].tolist()
        rates = group["sample_rate_hz"].to_numpy(dtype=float)
        gains = group["gain_corrected"].to_numpy(dtype=float)
        offsets = group["offset"].to_numpy(dtype=float)

        if len(group) < 3:
            continue

        # Detect duplicate timestamp followed by compensating gap
        gaps = np.diff(timestamps)
        candidates = np.flatnonzero(
            (gaps[:-1] == 0) & (gaps[1:] == 2 * ONE_SEC_NS)
        ) + 1

        for i in candidates:

            stats["candidate_corrections"] += 1

            # Avoid ambiguous correction direction
            if i >= 2:
                previous_gap = timestamps[i - 1] - timestamps[i - 2]
                if previous_gap == 2 * ONE_SEC_NS and shifts[indices[i - 2]] == 0:
                    stats["ambiguous_timing"] += 1
                    continue

            # Restrict correction to integer-second timestamps
            if timestamps[i] % ONE_SEC_NS != 0:
                stats["ineligible_payload"] += 1
                continue

            # Restrict correction to native one-second INVP1 fragments
            local = slice(i - 1, i + 2)
            arrays = [np.asarray(raw, dtype=float) for raw in raw_values[local]]

            if (
                not np.all(rates[local] == EXPECTED_FS)
                or not all(len(raw) == EXPECTED_POINTS for raw in arrays)
                or not np.isfinite(gains[local]).all()
                or not np.isfinite(offsets[local]).all()
                or not np.all(gains[local] > 0)
                or not all(
                    np.isfinite(raw).all()
                    and not np.isin(raw, INVALID_VALUES).any()
                    and np.ptp(raw) > 0
                    for raw in arrays
                )
            ):
                stats["ineligible_payload"] += 1
                continue

            # Do not reposition identical waveform payloads
            if np.array_equal(arrays[0], arrays[1]) or np.array_equal(arrays[1], arrays[2]):
                stats["duplicate_payload"] += 1
                continue

            # Apply existing calibration for seam assessment only
            signals = [
                raw * gain + offset
                for raw, gain, offset in zip(arrays, gains[local], offsets[local])
            ]
            left, middle, right = signals

            # Compare fragment boundaries with native sample variation
            native_changes = np.concatenate([
                np.abs(np.diff(signal)) for signal in signals
            ])
            seam_limit = max(2.0, 3.0 * np.percentile(native_changes, 95))
            left_seam = abs(left[-1] - middle[0])
            right_seam = abs(middle[-1] - right[0])

            if max(left_seam, right_seam) > seam_limit:
                stats["seam_failure"] += 1
                continue

            # Move only the duplicated fragment forward by one second
            shifts[indices[i]] = 1
            stats["corrected_fragments"] += 1

    # Preserve original timestamps and waveform payloads
    df["timestamp_shift_sec"] = shifts
    df["timestamp_corrected"] = shifts != 0
    df["timestamp"] = df["timestamp_before_v5"] + pd.to_timedelta(shifts, unit="s")

    return df, stats



def correct_invp1_fragment_timestamps_v6(df_segments):
    """Extend V5 with backward correction of balanced timestamp discrepancies."""

    df, stats = correct_invp1_fragment_timestamps(df_segments)
    shifts = df["timestamp_shift_sec"].to_numpy(copy=True)

    ONE_SEC_NS = 1_000_000_000
    EXPECTED_FS = 100
    EXPECTED_POINTS = 100
    INVALID_VALUES = [-32767, -32768]

    stats["V5_corrected_fragments"] = stats["corrected_fragments"]
    stats["backward_candidates"] = 0
    stats["backward_corrected"] = 0
    stats["backward_ineligible"] = 0
    stats["backward_seam_failure"] = 0
    stats["unbalanced_timing_runs"] = 0
    stats["conflicting_corrections"] = 0

    invp1 = df.loc[df["channel"] == "INVP1"]

    for filename, group in invp1.groupby("filename", sort=False):

        indices = group.index.to_numpy()
        timestamps = group["timestamp_before_v5"].astype("int64").to_numpy()
        raw_values = group["raw_values"].tolist()
        rates = group["sample_rate_hz"].to_numpy(dtype=float)
        gains = group["gain_corrected"].to_numpy(dtype=float)
        offsets = group["offset"].to_numpy(dtype=float)

        gaps = np.diff(timestamps)

        # Identify consecutive duplicate and two-second timestamp intervals
        anomalies = np.flatnonzero(
            (gaps == 0) | (gaps == 2 * ONE_SEC_NS)
        )

        if len(anomalies) == 0:
            continue

        runs = np.split(anomalies, np.flatnonzero(np.diff(anomalies) != 1) + 1)

        for run in runs:

            start = run[0]
            end = run[-1] + 1

            # Compare original timestamps with a native one-second sequence
            actual = timestamps[start:end + 1] - timestamps[start]
            expected = np.arange(end - start + 1) * ONE_SEC_NS
            adjustment = (expected - actual) / ONE_SEC_NS

            # Require both ends of the local sequence to remain unchanged
            if adjustment[-1] != 0 or np.max(np.abs(adjustment)) > 1:
                stats["unbalanced_timing_runs"] += 1
                continue

            # Require native one-second fragments throughout the run
            if not np.all(rates[start:end + 1] == EXPECTED_FS):
                continue

            if not all(len(raw) == EXPECTED_POINTS for raw in raw_values[start:end + 1]):
                continue

            # Do not overwrite conflicting V5 corrections
            existing = shifts[indices[start:end + 1]]

            if np.any((existing != 0) & (existing != adjustment)):
                stats["conflicting_corrections"] += 1
                continue

            # Assess fragments requiring backward correction
            candidates = np.flatnonzero(adjustment == -1) + start

            for i in candidates:

                stats["backward_candidates"] += 1

                if i == 0 or i == len(group) - 1:
                    stats["backward_ineligible"] += 1
                    continue

                local = slice(i - 1, i + 2)
                arrays = [np.asarray(raw, dtype=float) for raw in raw_values[local]]

                if (
                    not np.all(rates[local] == EXPECTED_FS)
                    or not all(len(raw) == EXPECTED_POINTS for raw in arrays)
                    or not np.isfinite(gains[local]).all()
                    or not np.isfinite(offsets[local]).all()
                    or not np.all(gains[local] > 0)
                    or not all(
                        np.isfinite(raw).all()
                        and not np.isin(raw, INVALID_VALUES).any()
                        and np.ptp(raw) > 0
                        for raw in arrays
                    )
                    or np.array_equal(arrays[0], arrays[1])
                    or np.array_equal(arrays[1], arrays[2])
                ):
                    stats["backward_ineligible"] += 1
                    continue

                # Apply existing calibration for seam assessment only
                signals = [
                    raw * gain + offset
                    for raw, gain, offset in zip(arrays, gains[local], offsets[local])
                ]
                left, middle, right = signals

                native_changes = np.concatenate([
                    np.abs(np.diff(signal)) for signal in signals
                ])

                seam_limit = max(2.0, 3.0 * np.percentile(native_changes, 95))
                left_seam = abs(left[-1] - middle[0])
                right_seam = abs(middle[-1] - right[0])

                if max(left_seam, right_seam) > seam_limit:
                    stats["backward_seam_failure"] += 1
                    continue

                # Move fragment backward by one second
                shifts[indices[i]] = -1
                stats["backward_corrected"] += 1

    # Preserve original waveform samples and timestamp provenance
    df["timestamp_shift_sec"] = shifts
    df["timestamp_corrected"] = shifts != 0
    df["timestamp"] = df["timestamp_before_v5"] + pd.to_timedelta(shifts, unit="s")

    stats["V6_corrected_fragments"] = int(np.count_nonzero(shifts))

    return df, stats






################################
# Main
################################
if __name__ == "__main__":
    correct_invp1_fragment_timestamps_v6()