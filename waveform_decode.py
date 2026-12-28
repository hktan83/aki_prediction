import xml.etree.ElementTree as ET
import base64
import gzip
import numpy as np

import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tqdm import tqdm
from config import *
from types import SimpleNamespace
from scipy.signal import find_peaks

from FilterWaveforms import (
    process_abp,
    process_ecg,
    process_ppg
)


#--------------------------------------------------------
# Timestamp standardisation
#--------------------------------------------------------

def standardise_mover_timestamp(values, source="UTC"):

    """
    Standardise MOVER timestamps to timezone-naive
    Pacific local datetime64[ns].

    Parameters
    ----------
    values:
        Series containing original timestamps.

    source:
        UTC     : Original XML or filename timestamps.
        Pacific : Existing MOVER local timestamps.
    """

    if source == "UTC":
        timestamps = pd.to_datetime(
            values,
            format="ISO8601",
            utc=True,
            errors="raise"
        )

        timestamps = (
            timestamps
            .dt.tz_convert(TIMEZONE_M)
            .dt.tz_localize(None)
        )

    elif source == "Pacific":
        timestamps = pd.to_datetime(values, errors="raise")

        if timestamps.dt.tz is not None:

            timestamps = (
                timestamps
                .dt.tz_convert(TIMEZONE_M)
                .dt.tz_localize(None)
            )

    else:

        raise ValueError(
            f"Unsupported timestamp source: {source}"
        )

    return timestamps.astype(DATETIME_DTYPE)


def parse_mover_filename_timestamp(filenames):

    """
    Extract original UTC timestamps from MOVER
    waveform archive filenames.
    """

    timestamp_strings = filenames.str.extract(
        r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{3}Z)"
    )[0]

    timestamps = pd.to_datetime(
        timestamp_strings,
        format="%Y-%m-%d-%H-%M-%S-%fZ",
        utc=True,
        errors="raise"
    )

    if timestamps.isna().any():

        raise ValueError(
            "Missing waveform filename timestamps"
        )

    return timestamps


#--------------------------------------------------------
# Surgical timestamp validation
#--------------------------------------------------------
def standardise_surgical_timestamps(surgery_start, surgery_end):

    boundaries = standardise_mover_timestamp(
        pd.Series([
            surgery_start,
            surgery_end
        ]),
        source="Pacific"
    )

    in_or, out_or = boundaries

    if pd.isna(in_or) or pd.isna(out_or):
        raise ValueError("Missing_surgical_timestamp")

    ################################
    # Detect ambiguous timestamps
    ################################

    daylight = boundaries.dt.tz_localize(
        TIMEZONE_M,
        ambiguous=True,
        nonexistent="NaT"
    )

    standard = boundaries.dt.tz_localize(
        TIMEZONE_M,
        ambiguous=False,
        nonexistent="NaT"
    )

    if daylight.isna().any():
        raise ValueError("Nonexistent_surgical_timestamp")

    if (daylight != standard).any():
        raise ValueError("Ambiguous_surgical_timestamp")

    ################################
    # Preserve UTC for chronological
    # integrity and elapsed duration
    ################################

    in_or_utc, out_or_utc = (
        daylight.dt.tz_convert("UTC")
    )

    duration_sec = (
        out_or_utc - in_or_utc
    ).total_seconds()

    if duration_sec <= 0:
        raise ValueError("Invalid_surgical_duration")

    local_duration_sec = (
        out_or - in_or
    ).total_seconds()

    return {
        "IN_OR_DTTM": in_or,
        "OUT_OR_DTTM": out_or,
        "IN_OR_UTC": in_or_utc,
        "OUT_OR_UTC": out_or_utc,
        "surgery_sec": duration_sec,
        "surgery_minutes": duration_sec / 60,
        "crosses_DST": not np.isclose(
            local_duration_sec,
            duration_sec,
            rtol=0,
            atol=1e-6
        )
    }



#--------------------------------------------------------
def set_bit(v, index, x):
    """
        Set the index:th bit of v to 1 if x is truthy,
        else to 0, and return the new value.
    """
    mask = 1 << index   # Compute mask, an integer with just bit 'index' set.
    v &= ~mask          # Clear the bit indicated by the mask (if x is False)
    if x:
        v |= mask         # If x was True, set the bit indicated by the mask.
    return v            # Return the result, we're done.

#--------------------------------------------------------

def extract_waveforms(df_waveform_aligned, batch_size=10_000):

    target_channels = {
        "GE_ART",
        "INVP1",
        "GE_ECG",
        "ECG1",
        "PLETH"
    }

    schema = pa.schema([
        ("PAT_ID", pa.string()),
        ("filename", pa.string()),
        ("segment_index", pa.int32()),
        ("channel", pa.string()),
        ("timestamp", pa.string()),
        ("timezone_offset", pa.string()),
        ("sample_rate_hz", pa.float64()),
        ("expected_points", pa.int32()),
        ("decoded_points", pa.int32()),
        ("gain_original", pa.float64()),
        ("gain_corrected", pa.float64()),
        ("offset", pa.float64()),
        ("raw_values", pa.list_(pa.int16()))
    ])

    df_files = (
        df_waveform_aligned[
            ["PAT_ID", "filename", "filepath"]
        ]
        .drop_duplicates("filename")
    )

    records = []
    errors = []

    total_segments = 0
    total_samples = 0
    empty_files = 0

    temp_path = PARQUET_M_WAVEFORM_RAW + ".tmp"

    with pq.ParquetWriter(
        temp_path,
        schema,
        compression="zstd"
    ) as writer:

        for row in tqdm(
            df_files.itertuples(index=False),
            total=len(df_files),
            desc="Extracting raw MOVER waveforms",
            unit="file"
        ):

            try:

                segments = decode_waveform_file(row.filepath)

            except Exception as e:

                errors.append({
                    "filename": row.filename,
                    "filepath": row.filepath,
                    "error": str(e)
                })

                continue

            selected_segments = 0

            for i, segment in enumerate(segments):

                if segment["channel"] not in target_channels:
                    continue

                records.append({
                    "PAT_ID": row.PAT_ID,
                    "filename": row.filename,
                    "segment_index": i,
                    **segment
                })

                selected_segments += 1
                total_segments += 1
                total_samples += segment["decoded_points"]

                if len(records) >= batch_size:

                    table = pa.Table.from_pylist(
                        records,
                        schema=schema
                    )

                    writer.write_table(table)
                    records.clear()

            if selected_segments == 0:
                empty_files += 1

        # Write remaining records
        if records:

            table = pa.Table.from_pylist(
                records,
                schema=schema
            )

            writer.write_table(table)

    os.replace(
        temp_path,
        PARQUET_M_WAVEFORM_RAW
    )

    pd.DataFrame(
        errors,
        columns=["filename", "filepath", "error"]
    ).to_csv(
        CSV_M_WAVEFORM_ERRORS,
        index=False
    )

    print("\nRaw waveform extraction completed.")

    print(f"Files processed: {len(df_files):,}")
    print(f"Decoded segments: {total_segments:,}")
    print(f"Decoded samples: {total_samples:,}")
    print(f"Files without target channels: {empty_files:,}")
    print(f"Failed files: {len(errors):,}")

    print(
        f"Parquet size: "
        f"{os.path.getsize(PARQUET_M_WAVEFORM_RAW) / 1024**3:.2f} GB"
    )


def decode_waveform_file(xml_filename):

    waveform_segments = []

    # Support compressed and uncompressed XML
    if str(xml_filename).endswith(".gz"):
        with gzip.open(xml_filename, "rb") as file:
            root = ET.parse(file).getroot()
    else:
        root = ET.parse(xml_filename).getroot()

    # Preserve recording timestamps
    for cpc in root.findall(".//cpc"):

        timestamp = cpc.get("datetime")
        timezone_offset = cpc.get("tzoffset")

        for mg in cpc.findall(".//mg"):

            channel = mg.get("name")

            metadata = {
                m.get("name"): (m.text or "").strip()
                for m in mg.findall("m")
            }

            wave_b64 = metadata.get("Wave")

            if not wave_b64:
                continue

            # Decode signed 16-bit little-endian samples
            wave_bytes = base64.b64decode(wave_b64)

            raw_values = np.frombuffer(
                wave_bytes,
                dtype="<i2"
            ).copy()

            gain_original = float(
                metadata["Gain"]
            ) if metadata.get("Gain") else np.nan

            offset = float(
                metadata["Offset"]
            ) if metadata.get("Offset") else np.nan

            # Preserve existing MOVER gain corrections
            gain_corrected = {
                "GE_ART": 0.25,
                "INVP1": 0.01
            }.get(channel, gain_original)

            hz = float(metadata.get("Hz") or 0)
            points = int(metadata.get("Points") or 0)

            waveform_segments.append({
                "channel": channel,
                "timestamp": timestamp,
                "timezone_offset": timezone_offset,
                "sample_rate_hz": hz,
                "expected_points": points,
                "decoded_points": len(raw_values),
                "gain_original": gain_original,
                "gain_corrected": gain_corrected,
                "offset": offset,
                "raw_values": raw_values
            })

    ################################
    # Timestamp standardisation
    ################################

    if waveform_segments:

        original_timestamps = pd.Series(
            [
                segment["timestamp"]
                for segment in waveform_segments
            ]
        )

        timestamps_utc = pd.to_datetime(
            original_timestamps,
            format="ISO8601",
            utc=True,
            errors="raise"
        )

        if timestamps_utc.isna().any():

            raise ValueError(
                "Invalid_XML_timestamp"
            )

        timestamps_local = (
            standardise_mover_timestamp(
                timestamps_utc,
                source="UTC"
            )
        )

        for segment, local, utc in zip(
            waveform_segments,
            timestamps_local,
            timestamps_utc
        ):

            segment["timestamp_original"] = (
                segment["timestamp"]
            )

            segment["timestamp_local"] = local

            segment["timestamp_utc"] = utc

    return waveform_segments



def process_waveform_file(xml_filename):
    # 1. Parse the XML file
    tree = ET.parse(xml_filename)
    root = tree.getroot()

    patient_data = {} # Empty dictionary to hold all the data

    # 2. Find all <mg> (Measurement Group) tags anywhere in the file
    # This automatically bypasses the <cpcArchive>/<cpc>/<device>/<measurements> hierarchy
    for mg in root.findall('.//mg'):
        mg_name = mg.get('name')
        print(f"\n--- Processing Measurement Group: {mg_name} ---")
        
        # Initialize variables for this specific measurement group
        wave_b64 = ''
        offset = 0
        gain = 1.0
        hz = 0
        points = 0
        
        # 3. Loop through all <m> tags inside this <mg> tag
        for m in mg.findall('m'):
            m_name = m.get('name')
            
            # Safely get the text (some tags might be empty)
            text_val = m.text.strip() if m.text else ''
            
            if m_name == 'Offset':
                offset = int(text_val)
                
            elif m_name == 'Gain':
                # Apply the specific dataset gain overrides
                if mg_name == 'GE_ART':
                    gain = 0.25
                elif mg_name == 'INVP1':
                    gain = 0.01
                else:
                    gain = float(text_val)
                    
            elif m_name == 'Wave': # Fixed the indentation here from the original script
                wave_b64 = text_val
                
            elif m_name == 'Hz':
                hz = int(text_val)
                
            elif m_name == 'Points':
                points = int(text_val)

        # 4. If we found wave data, decode it
        if wave_b64:
            # Convert the base64 string into a bytes array
            wave_bytes = base64.b64decode(wave_b64)
            binwave = []
            
            # Convert the bytes array into Int values (2 bytes per integer)
            for i in range(0, len(wave_bytes) - 1, 2):
                # Reconstruct the 16-bit integer (little-endian)
                t = wave_bytes[i] + (wave_bytes[i+1] * 256)
                
                # Two's complement conversion (handles negative numbers)
                t = set_bit(t, 15, 0) + (-32768) * (t >> 15)
                
                # Adjust by gain & offset, then add to final array
                final_value = (t * gain) + offset
                binwave.append(final_value)

            print(f"Sample Rate: {hz} Hz")
            print(f"Data Points Expected: {points} | Decoded: {len(binwave)}")
            print(f"First 10 values: {binwave[:10]}")
            
            patient_data[mg_name] = {
                'sample_rate_hz': hz,
                'waveform_points': binwave
            }
        else:
            print("No waveform data found in this group.")

    return patient_data


def reconstruct_waveforms(df_segments):

    reconstructed = {}

    for channel, group in df_segments.groupby("channel"):

        blocks = []
        values = []

        previous_end = None
        previous_fs = None
        block_start = None

        for row in group.itertuples(index=False):

            fs = row.sample_rate_hz

            if fs <= 0 or pd.isna(row.timestamp):
                continue

            timestamp = row.timestamp

            raw = np.asarray(row.raw_values, dtype=np.float64)

            # Reject invalid digital ABP samples
            # Removes the observed invalid digital value before calibration while 
            # preserving the original sample positions and recording duration.
            if channel in ["INVP1", "GE_ART"]:

                raw[np.isin(raw, [-32768, -32767])] = np.nan

            calibrated = (
                raw * row.gain_corrected
                + row.offset
            )

            duration = len(calibrated) / fs

            if previous_end is not None:

                gap = (
                    timestamp - previous_end
                ).total_seconds()

                # Preserve recording gaps and overlaps
                if abs(gap) > 1 / fs or fs != previous_fs:

                    blocks.append({
                        "timestamp": block_start,
                        "sample_rate_hz": previous_fs,
                        "values": np.concatenate(values)
                    })

                    values = []
                    block_start = None

            if block_start is None:
                block_start = timestamp

            values.append(calibrated)

            previous_end = timestamp + pd.Timedelta(
                seconds=duration
            )

            previous_fs = fs

        if values:

            blocks.append({
                "timestamp": block_start,
                "sample_rate_hz": previous_fs,
                "values": np.concatenate(values)
            })

        reconstructed[channel] = blocks

    return reconstructed


def filter_waveforms(reconstructed, surgery_start, surgery_end):

    filtered = {}

    surgical_timestamps = (
        standardise_surgical_timestamps(
            surgery_start,
            surgery_end
        )
    )

    surgery_start = (
        surgical_timestamps["IN_OR_UTC"]
    )

    surgery_end = (
        surgical_timestamps["OUT_OR_UTC"]
    )

    processors = {
        "GE_ART": process_abp,
        "INVP1": process_abp,
        "GE_ECG": process_ecg,
        "ECG1": process_ecg,
        "PLETH": process_ppg
    }

    for channel, blocks in reconstructed.items():

        if channel not in processors:
            continue

        filtered[channel] = []

        for block in tqdm(
            blocks,
            desc=f"Filtering {channel}",
            unit="block",
            disable=True
        ):

            fs = block["sample_rate_hz"]
            values = block["values"]
            timestamp = block["timestamp"]

            # Restrict samples to the surgical interval
            start_idx = max(
                0,
                int(np.ceil(
                    (surgery_start - timestamp)
                    .total_seconds() * fs
                ))
            )

            end_idx = min(
                len(values),
                int(np.ceil(
                    (surgery_end - timestamp)
                    .total_seconds() * fs
                ))
            )

            if end_idx <= start_idx:
                continue

            values = values[start_idx:end_idx]

            # Provisional ECG1 conversion from uV to mV
            if channel == "ECG1":
                values = values / 1000.0

            timestamp = timestamp + pd.Timedelta(
                seconds=start_idx / fs
            )

            # Require a complete SQA window
            min_sec = 5 if channel == "PLETH" else 10

            if len(values) < min_sec * fs:
                continue

            # Adapt calibrated MOVER data to the interface
            # expected by Sebastiano's filtering functions
            wave_seq = SimpleNamespace(
                ch=channel,
                timestamp=timestamp,
                samplePeriod=1000.0 / fs,
                values=values,
                values_filtered=None,
                real_values=lambda: values.copy()
            )

            wave_seq = processors[channel](
                wave_seq,
                verbose=False
            )

            if wave_seq.values_filtered is None:
                continue

            filtered[channel].append({
                "timestamp": timestamp,
                "sample_rate_hz": fs,
                "values_raw": values,
                "values_filtered": wave_seq.values_filtered
            })

    return filtered




def compute_waveform_features(filtered, surgery_minutes):

    features = {}

    ################################
    ## Initialise 27 waveform features
    ################################

    abp_features = [
        "MAP_min", "MAP_p5", "MAP_CV"
    ]

    for thr in [65, 55]:

        abp_features.extend([
            f"AUT_{thr}",
            f"TWA_{thr}",
            f"hypo_dur_{thr}",
            f"hypo_fraction_{thr}",
            f"num_hypo_events_{thr}",
            f"len_hypo_event_avg_{thr}"
        ])

    ecg_features = [
        "tachy_dur", "brady_dur",
        "TWA_tachy", "TWA_brady",
        "SDNN", "RMSSD", "pNN50",
        "ectopic_density"
    ]

    ppg_features = [
        "PI_mean", "PI_min", "PI_CV", "PWAV"
    ]

    features = dict.fromkeys(
        abp_features + ecg_features + ppg_features,
        np.nan
    )

    ################################
    ## ABP feature extraction
    ################################

    blocks = (
        filtered.get("INVP1", [])
        + filtered.get("GE_ART", [])
    )

    map_blocks = []
    previous_end = None

    for block in sorted(
        blocks, key=lambda x: x["timestamp"]
    ):

        fs = block["sample_rate_hz"]
        values = block["values_filtered"]
        timestamp = block["timestamp"]

        # Avoid counting overlapping samples twice
        if previous_end is not None:

            overlap = (
                previous_end - timestamp
            ).total_seconds()

            if overlap > 0:
                values = values[int(np.ceil(overlap * fs)):]

                timestamp += pd.Timedelta(
                    seconds=np.ceil(overlap * fs) / fs
                )

        if len(values) == 0:
            continue

        previous_end = timestamp + pd.Timedelta(
            seconds=len(values) / fs
        )

        # MAP: two-second moving average
        window = int(2 * fs)

        map_sig = (
            pd.Series(values)
            .rolling(window=window, min_periods=window)
            .mean()
            .to_numpy(copy=True)
        )
        # Final physiological MAP safeguard
        map_sig[
            ~np.isfinite(map_sig)
            | (map_sig < 20)
            | (map_sig > 200)
        ] = np.nan
        map_blocks.append((map_sig, fs))

    if map_blocks:

        all_map = np.concatenate([
            sig[np.isfinite(sig)]
            for sig, fs in map_blocks
        ])

        if len(all_map) > 0:

            features["MAP_min"] = np.min(all_map)
            features["MAP_p5"] = np.percentile(all_map, 5)

            features["MAP_CV"] = (
                np.std(all_map) / np.mean(all_map)
                if np.mean(all_map) != 0 else np.nan
            )

            for thr in [65, 55]:

                aut = 0.0
                hypo_duration = 0.0
                event_durations = []

                for sig, fs in map_blocks:

                    mask = np.isfinite(sig) & (sig < thr)

                    aut += (
                        np.sum(thr - sig[mask])
                        / (fs * 60)
                    )

                    hypo_duration += (
                        np.sum(mask) / (fs * 60)
                    )

                    # Identify contiguous hypotension events
                    edges = np.diff(
                        np.r_[False, mask, False].astype(int)
                    )

                    starts = np.where(edges == 1)[0]
                    ends = np.where(edges == -1)[0]

                    durations = (
                        (ends - starts) / (fs * 60)
                    )

                    event_durations.extend(
                        durations[durations >= 1]
                    )

                features[f"AUT_{thr}"] = aut

                features[f"TWA_{thr}"] = (
                    aut / surgery_minutes
                )

                features[f"hypo_dur_{thr}"] = hypo_duration

                features[f"hypo_fraction_{thr}"] = (
                    hypo_duration / surgery_minutes * 100
                )

                features[f"num_hypo_events_{thr}"] = (
                    len(event_durations)
                )

                features[f"len_hypo_event_avg_{thr}"] = (
                    np.mean(event_durations)
                    if event_durations else 0.0
                )

    ################################
    ## ECG feature extraction
    ################################
    rr_blocks = []
    previous_end = None

    for block in sorted(
        filtered.get("ECG1", [])
        + filtered.get("GE_ECG", []),
        key=lambda x: x["timestamp"]
    ):

        fs = block["sample_rate_hz"]
        values = block["values_filtered"]
        timestamp = block["timestamp"]

        # Prevent overlapping blocks being counted twice
        if previous_end is not None:

            overlap = (previous_end - timestamp).total_seconds()

            if overlap > 0:

                skip = int(np.ceil(overlap * fs))
                values = values[skip:]

                timestamp += pd.Timedelta(seconds=skip / fs)

        if len(values) == 0:
            continue

        previous_end = timestamp + pd.Timedelta(seconds=len(values) / fs)

        # Identify continuous valid ECG regions
        valid = np.isfinite(values)
        edges = np.diff(np.r_[False, valid, False].astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]

        for start, end in zip(starts, ends):

            signal = values[start:end]

            if len(signal) < 3 * fs:
                continue

            peaks, _ = find_peaks(
                signal,
                distance=int(0.3 * fs),
                prominence=0.3
            )

            if len(peaks) < 2:
                continue

            rr = np.diff(peaks) / fs
            rr_blocks.append(rr)

    if rr_blocks:

        rr = np.concatenate(rr_blocks)
        hr = 60.0 / rr

        # Tachycardia and bradycardia
        tachy_dur = np.sum(rr[hr > 100]) / 60
        brady_dur = np.sum(rr[hr < 50]) / 60
        features["tachy_dur"] = tachy_dur
        features["brady_dur"] = brady_dur
        features["TWA_tachy"] = (tachy_dur / surgery_minutes)
        features["TWA_brady"] = (brady_dur / surgery_minutes)

        # Heart rate variability
        rr_ms = rr * 1000

        features["SDNN"] = np.std(rr_ms)

        # Never calculate successive RR differences across gaps
        diff_rr = np.concatenate([
            np.diff(block * 1000)
            for block in rr_blocks
        ])

        if len(diff_rr) > 0:

            features["RMSSD"] = np.sqrt(np.mean(diff_rr ** 2))
            features["pNN50"] = (np.mean(np.abs(diff_rr) > 50) * 100)

        # Estimated premature beat density
        premature_beats = np.sum(rr < 0.8 * np.median(rr))
        total_beats = sum(len(block) + 1 for block in rr_blocks)
        features["ectopic_density"] = (premature_beats / total_beats * 1000)


    ################################
    ## PPG amplitude variability
    ################################

    amplitudes = []

    for block in filtered.get("PLETH", []):

        fs = block["sample_rate_hz"]
        raw = block["values_raw"].copy()
        clean = block["values_filtered"]

        # Retain original amplitude in SQA-approved regions
        raw[~np.isfinite(clean)] = np.nan

        window = int(2 * fs)

        series = pd.Series(raw)

        ac = (
            series.rolling(window, min_periods=window).max()
            - series.rolling(window, min_periods=window).min()
        ).to_numpy()

        amplitudes.extend(ac[np.isfinite(ac)])

    if amplitudes:

        amplitudes = np.asarray(amplitudes)

        if np.mean(amplitudes) > 0:

            features["PWAV"] = (
                np.std(amplitudes) / np.mean(amplitudes)
            )

    return features


def process_waveform_procedure(df_procedure):

    log_id = df_procedure["LOG_ID"].iloc[0]

    df_procedure = (
        df_procedure
        .drop_duplicates("filename")
        .sort_values("waveform_start")
    )

    surgical_timestamps = (
        standardise_surgical_timestamps(
            df_procedure["IN_OR_DTTM"].iloc[0],
            df_procedure["OUT_OR_DTTM"].iloc[0]
        )
    )

    surgery_start = surgical_timestamps["IN_OR_DTTM"]

    surgery_end = surgical_timestamps["OUT_OR_DTTM"]

    surgery_minutes = surgical_timestamps["surgery_minutes"]

    ################################
    ## Decode waveform files
    ################################

    waveform_segments = []

    for row in df_procedure.itertuples(index=False):

        segments = decode_waveform_file(row.filepath)

        for segment in segments:

            if segment["channel"] not in {
                "GE_ART", "INVP1",
                "GE_ECG", "ECG1",
                "PLETH"
            }:
                continue

            waveform_segments.append(segment)

    df_segments = pd.DataFrame(waveform_segments)

    ################################
    ## Reconstruction and filtering
    ################################

    if df_segments.empty:

        filtered = {}

    else:

        df_segments["timestamp"] = pd.to_datetime(
            df_segments["timestamp"],
            utc=True,
            errors="coerce"
        )

        reconstructed = reconstruct_waveforms(
            df_segments
        )

        filtered = filter_waveforms(
            reconstructed,
            surgery_start,
            surgery_end
        )

    ################################
    ## Compute waveform features
    ################################

    features = compute_waveform_features(
        filtered,
        surgery_minutes
    )

    ################################
    ## Record waveform coverage
    ################################

    coverage = {}

    for signal, channels in {
        "ABP": ["GE_ART", "INVP1"],
        "ECG": ["GE_ECG", "ECG1"],
        "PPG": ["PLETH"]
    }.items():

        intervals = []

        for channel in channels:

            for block in filtered.get(channel, []):

                fs = block["sample_rate_hz"]
                valid = np.isfinite(block["values_filtered"])

                edges = np.diff(np.r_[False, valid, False].astype(int))

                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]

                for start, end in zip(starts, ends):

                    intervals.append((
                        block["timestamp"]
                        + pd.Timedelta(seconds=start / fs),

                        block["timestamp"]
                        + pd.Timedelta(seconds=end / fs)
                    ))

        # Merge overlapping valid recording intervals
        merged = []

        for start, end in sorted(intervals):

            if merged and start <= merged[-1][1]:

                merged[-1][1] = max(merged[-1][1], end)

            else:
                merged.append([start, end])

        valid_minutes = sum(
            (end - start).total_seconds() / 60
            for start, end in merged
        )

        coverage[f"{signal}_valid_mins"] = valid_minutes
        coverage[f"{signal}_coverage_pct"] = (100 * valid_minutes / surgery_minutes)

    return {
        "LOG_ID": log_id,
        "waveform_files": len(df_procedure),
        "surgery_minutes": surgery_minutes,
        **features,
        **coverage
    }


def extract_waveform_features(
    df_waveform_aligned,
    checkpoint_every=100
):

    results = []
    errors = []

    # Resume from existing checkpoint
    if os.path.exists(PARQUET_M_WAVE_FEATURES):

        df_existing = pd.read_parquet(PARQUET_M_WAVE_FEATURES)
        results = df_existing.to_dict("records")
        completed = set(df_existing["LOG_ID"])

    else:

        completed = set()

    if os.path.exists(CSV_M_WAVE_FEATURE_ERRORS):

        errors = pd.read_csv(
            CSV_M_WAVE_FEATURE_ERRORS,
            dtype={"LOG_ID": str}
        ).to_dict("records")

    grouped = df_waveform_aligned.groupby("LOG_ID", sort=False)

    pending = [
        log_id for log_id in grouped.groups
        if log_id not in completed
    ]

    print(f"\nTotal procedures: {grouped.ngroups:,}")
    print(f"Previously completed: {len(completed):,}")
    print(f"Remaining procedures: {len(pending):,}")

    def save_checkpoint():

        df = pd.DataFrame(results)

        if not df.empty:

            temp_path = PARQUET_M_WAVE_FEATURES + ".tmp"
            df.to_parquet(temp_path, index=False)
            os.replace(temp_path, PARQUET_M_WAVE_FEATURES)

        pd.DataFrame(
            errors,
            columns=["LOG_ID", "error"]
        ).to_csv(
            CSV_M_WAVE_FEATURE_ERRORS,
            index=False
        )

    for i, log_id in enumerate(
        tqdm(
            pending,
            total=len(pending),
            desc="Extracting MOVER waveform features",
            unit="procedure",
            dynamic_ncols=True,
            initial=0
        ),
        start=1
    ):

        try:

            df_procedure = grouped.get_group(log_id)
            result = process_waveform_procedure(df_procedure)
            results.append(result)

        except Exception as e:

            errors.append({
                "LOG_ID": log_id,
                "error": str(e)
            })

        if i % checkpoint_every == 0:

            save_checkpoint()

    save_checkpoint()

    df_features = pd.DataFrame(results)

    if not df_features.empty:
        df_features.to_csv(CSV_MOVER_WAVE_FEATURES, index=False)

    print("\nWaveform feature extraction completed.")
    print(f"Successful procedures: {len(df_features):,}")
    print(f"Failed attempts: {len(errors):,}")

    return df_features



def plot_abp_diagnostics(df_waveform_aligned, log_id):

    import matplotlib.pyplot as plt

    output_dir = os.path.join(
        CACHE_PATH, "waveform_diagnostics", log_id
    )
    os.makedirs(output_dir, exist_ok=True)

    df_proc = (
        df_waveform_aligned[
            df_waveform_aligned["LOG_ID"] == log_id
        ]
        .drop_duplicates("filename")
        .sort_values("waveform_start")
    )

    if df_proc.empty:
        print(f"No waveform files for {log_id}")
        return

    surgery_start = df_proc["IN_OR_DTTM"].iloc[0]
    surgery_end = df_proc["OUT_OR_DTTM"].iloc[0]

    # Decode original MOVER ABP recordings
    segments = []

    for row in tqdm(
        df_proc.itertuples(index=False),
        total=len(df_proc),
        desc=f"Decoding ABP: {log_id}"
    ):
        for seg in decode_waveform_file(row.filepath):

            if seg["channel"] in ["INVP1", "GE_ART"]:
                segments.append(seg)

    df_segments = pd.DataFrame(segments)

    if df_segments.empty:
        print("No ABP channel found.")
        return

    df_segments["timestamp"] = pd.to_datetime(
        df_segments["timestamp"],
        utc=True,
        errors="coerce"
    )

    reconstructed = reconstruct_waveforms(df_segments)

    filtered = filter_waveforms(
        reconstructed,
        surgery_start,
        surgery_end
    )

    blocks = [
        (channel, block)
        for channel, channel_blocks in filtered.items()
        for block in channel_blocks
    ]

    if not blocks:
        print("No ABP blocks reached the filtering stage.")
        return

    def save_plot(fig, name):

        fig.tight_layout()

        path = os.path.join(
            output_dir,
            f"{log_id}_{name}.png"
        )

        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Exported: {path}")

    def get_map(block):

        fs = block["sample_rate_hz"]
        clean = block["values_filtered"]

        window = int(2 * fs)

        map_sig = (
            pd.Series(clean)
            .rolling(window, min_periods=window)
            .mean()
            .to_numpy(copy=True)
        )

        map_sig[
            ~np.isfinite(map_sig)
            | (map_sig < 20)
            | (map_sig > 200)
        ] = np.nan

        return map_sig

    def title(channel, block):

        return (
            f"MOVER | LOG_ID: {log_id}\n"
            f"{channel} | {block['sample_rate_hz']} Hz | "
            f"{block['timestamp']}"
        )

    ################################
    # 01. ABP waveform and MAP
    ################################

    channel, block = max(
        blocks,
        key=lambda x: np.isfinite(
            x[1]["values_filtered"]
        ).sum()
    )

    fs = block["sample_rate_hz"]
    raw = block["values_raw"]
    clean = block["values_filtered"]
    map_sig = get_map(block)

    valid_idx = np.flatnonzero(np.isfinite(map_sig))

    if len(valid_idx):

        start = max(0, valid_idx[0] - int(2 * fs))
        end = min(len(raw), start + int(20 * fs))

        t = np.arange(start, end) / fs

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(
            t, raw[start:end],
            color="grey", alpha=0.6,
            label="Original calibrated ABP"
        )

        ax.plot(
            t, clean[start:end],
            color="steelblue",
            label="Filtered ABP"
        )

        ax.plot(
            t, map_sig[start:end],
            color="darkorange", linewidth=2,
            label="MAP (2-second moving average)"
        )

        ax.set_title(title(channel, block))
        ax.set_xlabel("Time from block start (seconds)")
        ax.set_ylabel("Pressure (mmHg)")
        ax.legend()
        ax.grid(alpha=0.2)

        save_plot(fig, "01_ABP_MAP")

    ################################
    # 02–03. Hypotension assessment
    ################################

    for thr, name in [
        (65, "02_Hypotension_65"),
        (55, "03_Hypotension_55")
    ]:

        # Select block with the greatest observed
        # hypotension burden below this threshold
        best = None
        best_aut = 0

        for ch, b in blocks:

            m = get_map(b)
            rate = b["sample_rate_hz"]

            below = np.isfinite(m) & (m < thr)

            aut = np.sum(thr - m[below]) / (rate * 60)

            if aut > best_aut:
                best_aut = aut
                best = (ch, b, m)

        if best is None:
            print(f"No observed MAP below {thr} mmHg")
            continue

        ch, b, m = best
        rate = b["sample_rate_hz"]

        t = np.arange(len(m)) / rate / 60

        below = np.isfinite(m) & (m < thr)

        duration = below.sum() / rate / 60

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(t, m, color="steelblue", label="MAP")

        ax.axhline(
            thr, color="firebrick",
            linestyle="--",
            label=f"Threshold: {thr} mmHg"
        )

        ax.fill_between(
            t, m, thr,
            where=below,
            color="salmon",
            alpha=0.5,
            label="Hypotension burden"
        )

        ax.set_title(
            title(ch, b)
            + f"\nObserved duration: {duration:.2f} min"
            + f" | AUT: {best_aut:.2f} mmHg·min"
        )

        ax.set_xlabel("Time from block start (minutes)")
        ax.set_ylabel("MAP (mmHg)")
        ax.legend()
        ax.grid(alpha=0.2)

        save_plot(fig, name)

    ################################
    # 04. Waveform rejection
    ################################

    candidates = [
        (ch, b) for ch, b in blocks
        if np.any(~np.isfinite(b["values_filtered"]))
    ]

    if candidates:

        ch, b = max(
            candidates,
            key=lambda x: np.sum(
                ~np.isfinite(x[1]["values_filtered"])
            )
        )

        rate = b["sample_rate_hz"]
        raw = b["values_raw"]
        clean = b["values_filtered"]

        rejected = (
            np.isfinite(raw) & ~np.isfinite(clean)
        )
        invalid = ~np.isfinite(raw)

        excluded = rejected | invalid

        idx = np.flatnonzero(excluded)[0]

        start = max(0, idx - int(10 * rate))
        end = min(len(raw), start + int(30 * rate))

        t = np.arange(start, end) / rate

        fig, axes = plt.subplots(
            2, 1, figsize=(13, 7),
            sharex=True, sharey=True
        )

        axes[0].plot(
            t, raw[start:end],
            color="steelblue"
        )
        axes[0].set_title("Before channel filtering and SQA")

        axes[1].plot(
            t, clean[start:end],
            color="seagreen"
        )
        axes[1].set_title("After channel filtering and SQA")

        for ax in axes:

            ax.fill_between(
                t, 0, 1,
                where=rejected[start:end],
                transform=ax.get_xaxis_transform(),
                color="red", alpha=0.18,
                label="Excluded during processing"
            )

            ax.fill_between(
                t, 0, 1,
                where=invalid[start:end],
                transform=ax.get_xaxis_transform(),
                color="grey", alpha=0.25,
                label="Previously masked samples"
            )

            ax.set_ylabel("ABP (mmHg)")
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right")

        axes[1].set_xlabel(
            "Time from block start (seconds)"
        )

        fig.suptitle(title(ch, b))

        save_plot(fig, "04_SQA_Rejection")

    print(f"\nDiagnostic plots saved to:\n{output_dir}")



def plot_raw_waveform_samples(
    df_waveform_aligned,
    log_id,
    n_files=3,
    duration_sec=30
):

    import matplotlib.pyplot as plt

    output_dir = os.path.join(
        CACHE_PATH,
        "waveform_diagnostics",
        "raw",
        log_id
    )

    os.makedirs(output_dir, exist_ok=True)

    df_proc = (
        df_waveform_aligned[
            df_waveform_aligned["LOG_ID"] == log_id
        ]
        .drop_duplicates("filename")
        .sort_values("waveform_start")
    )

    if df_proc.empty:
        print(f"No waveform files for {log_id}")
        return

    # Select recordings distributed throughout the procedure
    indices = np.linspace(
        0,
        len(df_proc) - 1,
        min(n_files, len(df_proc)),
        dtype=int
    )

    selected = df_proc.iloc[indices]

    channels = {
        "GE_ART": "ABP",
        "INVP1": "ABP",
        "GE_ECG": "ECG",
        "ECG1": "ECG",
        "PLETH": "PPG"
    }

    for file_idx, row in enumerate(
        selected.itertuples(index=False), start=1
    ):

        segments = decode_waveform_file(row.filepath)

        for channel, signal in channels.items():

            channel_segments = [
                seg for seg in segments
                if seg["channel"] == channel
            ]

            if not channel_segments:
                continue

            # Select a fragment from the middle of the file
            midpoint = len(channel_segments) // 2

            first = channel_segments[midpoint]

            fs = first["sample_rate_hz"]

            if fs <= 0:
                continue

            timestamp = pd.to_datetime(
                first["timestamp"], utc=True
            )

            end_time = timestamp + pd.Timedelta(
                seconds=duration_sec
            )

            fig, axes = plt.subplots(
                2, 1,
                figsize=(15, 7),
                sharex=True
            )

            for seg in channel_segments[midpoint:]:

                ts = pd.to_datetime(
                    seg["timestamp"], utc=True
                )

                if pd.isna(ts) or ts >= end_time:
                    continue

                rate = seg["sample_rate_hz"]

                if rate <= 0:
                    continue

                raw = np.asarray(
                    seg["raw_values"],
                    dtype=np.float64
                )

                calibrated = (
                    raw * seg["gain_corrected"]
                    + seg["offset"]
                )

                elapsed = (
                    ts - timestamp
                ).total_seconds()

                t = elapsed + np.arange(len(raw)) / rate

                mask = (t >= 0) & (t < duration_sec)

                # Plot fragments separately to preserve gaps
                axes[0].plot(
                    t[mask], raw[mask],
                    color="grey",
                    linewidth=0.8
                )

                axes[1].plot(
                    t[mask], calibrated[mask],
                    color="steelblue",
                    linewidth=0.8
                )

            axes[0].set_title("Original digital samples")
            axes[0].set_ylabel("Digital value")

            axes[1].set_title(
                "Calibrated waveform before filtering and SQA"
            )

            axes[1].set_ylabel(
                "Pressure (mmHg)"
                if signal == "ABP"
                else "Calibrated amplitude"
            )

            axes[1].set_xlabel("Time (seconds)")

            for ax in axes:
                ax.grid(alpha=0.2)
                ax.set_xlim(0, duration_sec)

            fig.suptitle(
                f"MOVER | LOG_ID: {log_id}\n"
                f"{signal} | {channel} | {fs} Hz\n"
                f"{timestamp}"
            )

            fig.tight_layout()

            path = os.path.join(
                output_dir,
                f"{log_id}_{channel}_sample_{file_idx:02d}.png"
            )

            fig.savefig(
                path,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

            print(f"Exported: {path}")

# Validated MOVER ART production reconstruction (V6)

# Fault-tolerant ART loading; preserve decoder order within an archive.
def load_art_segments_v4(df_files):
    target_channels = {'INVP1', 'GE_ART'}
    segments = []
    errors = []
    df_files = df_files.drop_duplicates('filepath').sort_values('waveform_start')
    for row in df_files.itertuples(index=False):
        try:
            decoded = decode_waveform_file(row.filepath)
        except Exception as e:
            errors.append({'filename': row.filename, 'error': f'{type(e).__name__}: {e}'})
            continue
        for seg in decoded:
            if seg['channel'] not in target_channels:
                continue
            segments.append({**seg, 'filename': row.filename})
    if not segments:
        return (pd.DataFrame(columns=['channel', 'timestamp', 'filename', 'raw_values', 'sample_rate_hz']), errors)
    df = pd.DataFrame(segments)
    df['timestamp_original'] = df['timestamp'].copy()
    df['timestamp'] = pd.to_datetime(df['timestamp_original'], format='ISO8601', utc=True, errors='coerce')
    invalid = df['timestamp'].isna()
    for filename, count in df.loc[invalid, 'filename'].value_counts().items():
        errors.append({'filename': filename, 'error': f'Invalid fragment timestamps: {count}'})
    df = df.loc[~invalid].reset_index(drop=True)
    return (df, errors)

# Validated V5 forward repair; provenance retained.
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

# Validated V6 backward repair; balanced runs only.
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

# Strict sample-grid reconstruction; prefer earlier finite samples in overlaps.
def reconstruct_invp1_timestamp_blocks(df, channel='INVP1'):
    blocks = []
    selected = df.loc[df['channel'].eq(channel)]
    for (filename, fs), group in selected.groupby(['filename', 'sample_rate_hz'], sort=False):
        fs = float(fs)
        if not np.isfinite(fs) or fs <= 0:
            continue
        block_start = None
        parts = []
        size = 0

        def flush():
            if not parts:
                return
            signal = np.full(size, np.nan)
            for index, values in parts:
                target = signal[index:index + len(values)]
                use = ~np.isfinite(target) & np.isfinite(values)
                target[use] = values[use]
            blocks.append({'channel': channel, 'timestamp': block_start, 'filename': filename, 'fs': fs, 'signal': signal, 'duration_sec': len(signal) / fs})
        group = group.sort_values('timestamp', kind='stable')
        for row in group.itertuples(index=False):
            if pd.isna(row.timestamp):
                continue
            raw = np.asarray(row.raw_values, dtype=float).copy()
            if not len(raw):
                continue
            raw[np.isin(raw, [-32767, -32768])] = np.nan
            values = raw * row.gain_corrected + row.offset
            if block_start is None:
                block_start = row.timestamp
            index = int(np.rint((row.timestamp - block_start).total_seconds() * fs))
            if index > size:
                flush()
                block_start = row.timestamp
                parts = []
                size = 0
                index = 0
            parts.append((index, values))
            size = max(size, index + len(values))
        flush()
    blocks.sort(key=lambda block: block['timestamp'])
    return blocks

# Clip native samples to the actual UTC surgical interval.
def restrict_waveform_to_surgery(blocks, in_or, out_or):
    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)
    if in_or.tzinfo is None:
        in_or = in_or.tz_localize('America/Los_Angeles')
    if out_or.tzinfo is None:
        out_or = out_or.tz_localize('America/Los_Angeles')
    in_or = in_or.tz_convert('UTC')
    out_or = out_or.tz_convert('UTC')
    if out_or <= in_or:
        raise ValueError('Invalid surgical timestamps')
    surgical_duration_min = (out_or - in_or).total_seconds() / 60
    restricted = []
    for block in blocks:
        fs = block['fs']
        signal = block['signal']
        block_start = pd.Timestamp(block['timestamp'])
        start = max(0, int(np.ceil((in_or - block_start).total_seconds() * fs)))
        end = min(len(signal), int(np.ceil((out_or - block_start).total_seconds() * fs)))
        if start >= end:
            continue
        clipped = signal[start:end].copy()
        restricted.append({**block, 'timestamp': block_start + pd.to_timedelta(start / fs, unit='s'), 'signal': clipped, 'duration_sec': len(clipped) / fs})
    return (restricted, surgical_duration_min)


# ECG V6: native fragments, channel-specific quality and RR detection.
def load_ecg_segments(df_files):
    """Decode each archive once, retaining native ECG samples and UTC timestamps."""
    segments, errors = [], []
    files = df_files.drop_duplicates("filepath").sort_values("waveform_start")
    for row in files.itertuples(index=False):
        try:
            decoded = decode_waveform_file(row.filepath)
            segments.extend(
                {**seg, "filename": str(row.filepath), "timestamp": seg["timestamp_utc"]}
                for seg in decoded if seg["channel"] in ("ECG1", "GE_ECG")
            )
        except Exception as exc:
            errors.append({"filename": str(row.filepath), "error": f"{type(exc).__name__}: {exc}"})
    if not segments:
        return pd.DataFrame(columns=["channel", "timestamp", "filename", "raw_values", "sample_rate_hz"]), errors
    df = pd.DataFrame(segments)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df, errors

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

def reconstruct_ecg_blocks(df, fs, in_or, out_or):
    """Keep only uninterrupted, non-overlapping SQA-passing fragments."""
    ONE_SEC_NS = 1_000_000_000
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