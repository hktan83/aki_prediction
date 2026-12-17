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


# Original file contents:
'''
#--------------------------------------------------------
import base64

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
# Pull the XML 'm' values in - this comes from the measurement portion
wave = ''
offset = 0
gain = 0
hz = 0
points = 0
binwave = []

for m in mg:
      if (m.attrib["name"] == 'Offset'):
            offset = int(m.text)
      elif (m.attrib["name"] == 'Gain'):
            # GAIN is not correct in the XML for pressures
            if (mg.get('name') == 'GE_ART'):
                  gain = 0.25
            elif (mg.get('name') == 'INVP1'):
                  gain = 0.01
            else:
                  gain = float(m.text)
            elif (m.attrib["name"] == 'Wave'):
                  wave = m.text
            elif (m.attrib["name"] == 'Hz'):
                  hz = int(m.text)
            elif (m.attrib["name"] == 'Points'):
                  points = int(m.text)

# Convert the base64 char string from the XML into
# SmallInt (0-255) array
wave = base64.b64decode(wave)

# Convert the SmallInt array into Int values
# pairs of the wave array --> single int value
for i in range (0,len(wave)-1,2):
      t = (wave[i]) + wave[i+1]*256
      # This is dense: left side CLEARS the 15th bit. Right side
      #    substracts -32768 from the number if that bit was '1'
      #    before it was cleared
      # (t >> 15) grabs the last bit (shifts), leaving 1 or 0
      t = set_bit(t,15,0) + (-32768)*(t >> 15)

      # Adjust by gain & offset then add to bin array
      t = t*gain + offset
      binwave.append(t)
'''