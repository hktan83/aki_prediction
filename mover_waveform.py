"""Production MOVER waveform feature extraction.

ART uses the validated V6 INVP1 timestamp correction and existing channel-specific
SQA. No interpolation or imputation. Research/validation modules are not imported.
INVP1 jSQI reference: Sun, Reisner & Mark, Computers in Cardiology 2006;33:13-16.
Validated against mover_waveform_validation.py (V6) on a stratified 100-case sample.
"""
import argparse
import os
from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, lfilter, resample_poly
from tqdm import tqdm

from config import CACHE_PATH, PARQUET_M_WAVEFORM_ALIGNED_TS
from waveform_decode import (
    standardise_surgical_timestamps, load_art_segments_v4,
    correct_invp1_fragment_timestamps_v6, reconstruct_invp1_timestamp_blocks,
    restrict_waveform_to_surgery
)

ART_SQA_VERSION = "ART_v6"
ART_OUTPUT_DIR = Path(CACHE_PATH) / "ART_final_v6"
ART_CHANNELS = ("INVP1", "GE_ART")
ART_FEATURES = (
    "MAP_min", "MAP_p5", "MAP_CV",
    "AUT_65", "TWA_65", "hypo_dur_65", "hypo_fraction_65",
    "num_hypo_events_65", "len_hypo_event_avg_65",
    "AUT_55", "TWA_55", "hypo_dur_55", "hypo_fraction_55",
    "num_hypo_events_55", "len_hypo_event_avg_55"
)
ART_EVENT_FEATURES = (
    "num_hypo_events_65", "len_hypo_event_avg_65",
    "num_hypo_events_55", "len_hypo_event_avg_55"
)


# Original validated pulse onset detector, operating at 125 Hz.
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
        raise ValueError('wabp requires a finite signal')
    offset = 1600
    scale = 20
    Araw = abp * scale - offset
    b = [1, 0, 0, 0, 0, -2, 0, 0, 0, 0, 1]
    a = [1, -2, 1]
    A = lfilter(b, a, Araw) / 24 + 30
    A = (A[3:] + offset) / scale
    dypos = np.diff(A)
    dypos[dypos < 0] = 0
    ssf = np.r_[0, 0, np.convolve(np.ones(16), dypos)]
    avg0 = np.mean(ssf[:1000])
    threshold0 = 3 * avg0
    lockout = 0
    timer = 0
    onsets = []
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
                candidates = np.flatnonzero(dssf < onset_threshold)
                if len(candidates):
                    beat_time = tt[candidates[-1]] - 2
                    onsets.append(beat_time)
                threshold0 += 0.1 * (max_ssf - threshold0)
                avg0 = threshold0 / 3
                lockout = 32
        if timer > 312:
            threshold0 -= 1
            avg0 = threshold0 / 3
    onsets = np.asarray(onsets, dtype=int)
    return onsets[(onsets >= 0) & (onsets < len(abp))]

# Calculate native beat features from finite runs.
def extract_abp_beat_features(signal, fs):
    signal = np.asarray(signal, dtype=float)
    valid = np.isfinite(signal)
    padded = np.r_[False, valid, False]
    transitions = np.diff(padded.astype(int))
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]
    ratio = (Fraction(125) / Fraction(str(fs))).limit_denominator(10000)
    records = []
    for run_id, (start, end) in enumerate(zip(starts, ends)):
        if end - start < int(np.ceil(8 * fs)):
            continue
        native = signal[start:end]
        if fs == 125:
            abp = native.copy()
        else:
            abp = resample_poly(native, ratio.numerator, ratio.denominator, padtype='line')
        onsets = np.unique(wabp_125hz(abp))
        if len(onsets) < 2:
            continue
        dyneg = np.diff(abp)
        dyneg[dyneg > 0] = 0
        for beat_id in range(len(onsets) - 1):
            a = int(onsets[beat_id])
            b = int(onsets[beat_id + 1])
            if b <= a or b >= len(abp):
                continue
            max_domain = np.arange(a, min(a + 40, len(abp)))
            min_domain = np.maximum(a - np.arange(40), 0)
            sys_idx = max_domain[np.argmax(abp[max_domain])]
            dia_idx = min_domain[np.argmin(abp[min_domain])]
            sbp = abp[sys_idx]
            dbp = abp[dia_idx]
            pp = sbp - dbp
            beat = abp[a:b + 1]
            map_value = np.mean(beat)
            period_samples = b - a
            period_sec = period_samples / 125
            hr = 60 / period_sec
            negative_diffs = dyneg[a:b + 1]
            negative_diffs = negative_diffs[negative_diffs < 0]
            mean_dyneg = np.mean(negative_diffs) if len(negative_diffs) else 0.0
            native_start = start + int(np.rint(a * fs / 125))
            native_end = min(end, start + int(np.rint(b * fs / 125)))
            if native_end <= native_start:
                continue
            records.append({
                'run_id': run_id,
                'beat_id': beat_id,
                'run_onset_count': len(onsets),
                'onset_125': a,
                'next_onset_125': b,
                'native_start': native_start,
                'native_end': native_end,
                'onset_time_sec': native_start / fs,
                'SBP': sbp,
                'DBP': dbp,
                'PP': pp,
                'MAP': map_value,
                'BeatPeriod_samples_125': period_samples,
                'BeatPeriod_sec': period_sec,
                'HR': hr,
                'Onset_pressure': abp[a],
                'Next_onset_pressure': abp[b],
                'Delta_onset_pressure': abs(abp[b] - abp[a]),
                'mean_dyneg': mean_dyneg,
                'mean_negative_slope': mean_dyneg * 125
            })
    return pd.DataFrame(records)

# Nine jSQI criteria, isolated-good rejection and minimum onset count; no diagnostic CSV writes.
def assess_abp_jsqi(df_beats):
    results = []
    criteria = ['Q1_Pressure', 'Q2_MAP', 'Q3_HR', 'Q4_PP', 'Q5_Delta_SBP', 'Q6_Delta_DBP', 'Q7_Delta_period', 'Q8_Delta_onset_pressure', 'Q9_Noise']
    for (block_id, run_id), group in df_beats.groupby(['block_id', 'run_id'], sort=False):
        g = group.sort_values('beat_id').reset_index(drop=True).copy()
        g['Q1_Pressure'] = (g['DBP'] < 20) | (g['SBP'] > 300)
        g['Q2_MAP'] = (g['MAP'] < 30) | (g['MAP'] > 200)
        g['Q3_HR'] = (g['HR'] < 20) | (g['HR'] > 200)
        g['Q4_PP'] = g['PP'] < 20
        g['Q5_Delta_SBP'] = g['SBP'].diff().abs() > 20
        g['Q6_Delta_DBP'] = g['DBP'].diff(-1).abs() > 20
        g['Q7_Delta_period'] = g['BeatPeriod_samples_125'].diff().abs() > 62.5
        g['Q8_Delta_onset_pressure'] = g['Delta_onset_pressure'] > 20
        g['Q9_Noise'] = g['mean_dyneg'] < -3
        g['Combined_bad'] = g[criteria].any(axis=1)
        bad = g['Combined_bad'].to_numpy()
        isolated_good = np.zeros(len(g), dtype=bool)
        if len(g) >= 3:
            isolated_good[1:-1] = bad[:-2] & ~bad[1:-1] & bad[2:]
        g['Isolated_good_beat'] = isolated_good
        g['Insufficient_onsets'] = g['run_onset_count'] < 30
        g['Final_bad'] = g['Combined_bad'] | g['Isolated_good_beat'] | g['Insufficient_onsets']
        results.append(g)
    if not results:
        return pd.DataFrame()
    df_quality = pd.concat(results, ignore_index=True)
    return df_quality

# Postprocess accepted samples without filling missing intervals.
def postprocess_abp_blocks(blocks):
    results = []
    for block in blocks:
        signal = block['filtered']
        fs = block['fs']
        valid = np.isfinite(signal)
        transitions = np.diff(np.r_[False, valid, False].astype(int))
        starts = np.where(transitions == 1)[0]
        ends = np.where(transitions == -1)[0]
        filtered = np.full(len(signal), np.nan)
        sos = butter(4, 30 / (fs / 2), btype='low', output='sos')
        for start, end in zip(starts, ends):
            if end - start < int(3 * fs):
                continue
            filtered[start:end] = sosfiltfilt(sos, signal[start:end])
        results.append({**block, 'filtered': filtered})
    return results

# Existing rolling MAP and 90% one-second-bin coverage criterion.
def consolidate_abp_map_timeseries(blocks, min_coverage=0.9, allowed_channels=('INVP1',)):
    records = []
    for block_id, block in enumerate(blocks):
        channel = block['channel']
        if channel not in allowed_channels:
            continue
        fs = float(block['fs'])
        signal = np.asarray(block['filtered'], dtype=float)
        start = pd.to_datetime(block['timestamp'], utc=True)
        if len(signal) == 0:
            continue
        window = int(2 * fs)
        map_signal = pd.Series(signal).rolling(window=window, min_periods=window).mean().to_numpy(copy=True)
        map_signal[(map_signal < 20) | (map_signal > 200)] = np.nan
        timestamps = start + pd.to_timedelta(np.arange(len(signal)) / fs, unit='s')
        df_block = pd.DataFrame({'timestamp': timestamps.floor('s'), 'MAP': map_signal})
        df_second = df_block.groupby('timestamp').agg(MAP=('MAP', 'mean'), valid_samples=('MAP', 'count')).reset_index()
        df_second['coverage'] = (df_second['valid_samples'] / fs).clip(upper=1.0)
        df_second.loc[df_second['coverage'] < min_coverage, 'MAP'] = np.nan
        df_second['channel'] = channel
        df_second['block_id'] = block_id
        records.append(df_second)
    if not records:
        return pd.DataFrame(columns=['timestamp', 'MAP', 'n_blocks', 'n_channels', 'MAP_spread'])
    df_all = pd.concat(records, ignore_index=True)
    time_index = pd.date_range(start=df_all['timestamp'].min(), end=df_all['timestamp'].max(), freq='1s')
    df_valid = df_all.dropna(subset=['MAP'])
    df_channel = df_valid.groupby(['timestamp', 'channel']).agg(MAP=('MAP', 'mean'), n_blocks=('block_id', 'nunique')).reset_index()
    df_map = df_channel.groupby('timestamp').agg(MAP=('MAP', 'mean'), n_blocks=('n_blocks', 'sum'), n_channels=('channel', 'nunique'))
    spread = df_valid.groupby('timestamp')['MAP'].max() - df_valid.groupby('timestamp')['MAP'].min()
    df_map['MAP_spread'] = spread
    df_map = df_map.reindex(time_index)
    df_map.index.name = 'timestamp'
    for col in ['n_blocks', 'n_channels']:
        df_map[col] = df_map[col].fillna(0).astype(int)
    df_map = df_map.reset_index()
    return df_map

# Convert observed MAP seconds to intervals.
def convert_invp1_map_to_intervals(df_map):
    df = df_map.copy()
    if 'timestamp' not in df.columns:
        df = df.reset_index()
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='raise')
    df = df.sort_values('timestamp').reset_index(drop=True)
    if df['timestamp'].duplicated().any():
        raise ValueError('Duplicated INVP1 MAP timestamps')
    valid = np.isfinite(df['MAP']) & df['MAP'].between(20, 200)
    df = df.loc[valid].copy()
    intervals = pd.DataFrame({
        'start_timestamp': df['timestamp'],
        'end_timestamp': df['timestamp'] + pd.Timedelta(seconds=1),
        'MAP_start': df['MAP'],
        'MAP_end': df['MAP'],
        'source': 'observed',
        'channel': 'INVP1'
    })
    return intervals.reset_index(drop=True)

# Strict INVP1 reconstruction and quality filtering; input timestamps already corrected.
def screen_invp1_coverage(df_segments, in_or, out_or, return_intervals=False):
    blocks = reconstruct_invp1_timestamp_blocks(df_segments, 'INVP1')
    if not blocks:
        return pd.DataFrame() if return_intervals else 0.0
    blocks, surgery_min = restrict_waveform_to_surgery(blocks, in_or, out_or)
    if not blocks:
        return pd.DataFrame() if return_intervals else 0.0
    finite_samples = sum((np.isfinite(block['signal']).sum() for block in blocks))
    if finite_samples == 0:
        return pd.DataFrame() if return_intervals else 0.0
    beat_tables = []
    for block_id, block in enumerate(blocks):
        beats = extract_abp_beat_features(block['signal'], block['fs'])
        if not beats.empty:
            beats.insert(0, 'block_id', block_id)
            beat_tables.append(beats)
    if not beat_tables:
        return pd.DataFrame() if return_intervals else 0.0
    df_beats = pd.concat(beat_tables, ignore_index=True)
    df_quality = assess_abp_jsqi(df_beats)
    if df_quality.empty:
        return pd.DataFrame() if return_intervals else 0.0
    quality_blocks = []
    for block_id, block in enumerate(blocks):
        raw = block['signal']
        accepted = np.zeros(len(raw), dtype=bool)
        local = df_quality.loc[(df_quality['block_id'] == block_id) & ~df_quality['Final_bad']]
        for beat in local.itertuples(index=False):
            a = int(beat.native_start)
            b = int(beat.native_end)
            accepted[a:b] = True
        accepted &= np.isfinite(raw)
        cleaned = np.full(len(raw), np.nan)
        cleaned[accepted] = raw[accepted]
        quality_blocks.append({**block, 'filtered': cleaned})
    processed = postprocess_abp_blocks(quality_blocks)
    if not processed:
        return pd.DataFrame() if return_intervals else 0.0
    df_map = consolidate_abp_map_timeseries(processed, min_coverage=0.9, allowed_channels=('INVP1',))
    if df_map.empty:
        return pd.DataFrame() if return_intervals else 0.0
    intervals = convert_invp1_map_to_intervals(df_map)
    if intervals.empty:
        return pd.DataFrame() if return_intervals else 0.0
    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)
    if in_or.tzinfo is None:
        in_or = in_or.tz_localize('America/Los_Angeles')
    if out_or.tzinfo is None:
        out_or = out_or.tz_localize('America/Los_Angeles')
    in_or = in_or.tz_convert('UTC')
    out_or = out_or.tz_convert('UTC')
    starts = (intervals['start_timestamp'] - in_or).dt.total_seconds().to_numpy()
    ends = (intervals['end_timestamp'] - in_or).dt.total_seconds().to_numpy()
    surgery_sec = (out_or - in_or).total_seconds()
    starts = np.maximum(starts, 0)
    ends = np.minimum(ends, surgery_sec)
    observed_sec = np.maximum(ends - starts, 0).sum()
    if observed_sec > surgery_sec + 1e-06:
        raise ValueError('INVP1 coverage exceeds surgical duration')
    if return_intervals:
        intervals = intervals.copy()
        intervals['start_sec'] = starts
        intervals['end_sec'] = ends
        intervals['duration_sec'] = intervals['end_sec'] - intervals['start_sec']
        intervals = intervals.loc[intervals['duration_sec'] > 0].reset_index(drop=True)
        return intervals
    return float(observed_sec)

# Validated GE_ART fragment and partial-cycle SQA.
def assess_ge_art_fragment(raw, fs, gain, offset, use_autocorrelation=False):
    from scipy.signal import find_peaks
    raw = np.asarray(raw, dtype=float)
    result = {'status': 'Rejected', 'MAP': np.nan, 'MAP_method': None, 'complete_cycles': 0, 'accepted_cycles': 0, 'accepted_intervals': [], 'rejection_reason': None}
    for q in range(1, 10):
        result[f'Q{q}'] = None
    if len(raw) < 10 or not np.isfinite(fs) or fs <= 0:
        result['rejection_reason'] = 'Invalid_fragment'
        return result
    if np.isin(raw, [-32767, -32768]).any():
        result['rejection_reason'] = 'Digital_sentinel'
        return result
    if np.isin(raw, [-2048, 2047]).any():
        result['rejection_reason'] = 'Suspected_saturation'
        return result
    pressure = raw * gain + offset
    if not np.isfinite(pressure).all():
        result['rejection_reason'] = 'Nonfinite_pressure'
        return result
    if np.mean(np.abs(pressure) < 5) >= 0.95:
        result['rejection_reason'] = 'Near_zero'
        return result
    if np.std(raw[:-1]) == 0 or np.std(raw[1:]) == 0:
        result['rejection_reason'] = 'Flatline'
        return result
    if use_autocorrelation:
        lag1 = np.corrcoef(raw[:-1], raw[1:])[0, 1]
        if not np.isfinite(lag1) or lag1 < 0.8:
            result['rejection_reason'] = 'Low_autocorrelation'
            return result
    fragment_map = np.mean(pressure)
    pulse_range = np.percentile(pressure, 95) - np.percentile(pressure, 5)
    if not (30 <= fragment_map <= 200 and 10 <= pulse_range <= 200 and (pressure.min() >= 0) and (pressure.max() <= 300)):
        result['rejection_reason'] = 'Pressure_plausibility'
        return result
    min_distance = max(1, int(np.ceil(0.3 * fs)))
    troughs, _ = find_peaks(-pressure, distance=min_distance, prominence=10)
    systolic_peaks, _ = find_peaks(pressure, distance=min_distance, prominence=10)
    beats = []
    for a, b in zip(troughs[:-1], troughs[1:]):
        period = (b - a) / fs
        peaks_inside = systolic_peaks[(systolic_peaks > a) & (systolic_peaks < b)]
        if len(peaks_inside) != 1:
            continue
        cycle = pressure[a:b + 1]
        if len(cycle) < 3:
            continue
        sbp = np.max(cycle)
        dbp = np.min(cycle)
        pp = sbp - dbp
        cycle_map = np.mean(pressure[a:b])
        hr = 60 / period
        dy = np.diff(cycle)
        negative_dy = dy[dy < 0]
        mean_dyneg = np.mean(negative_dy) * fs / 125 if len(negative_dy) > 0 else 0.0
        beats.append({
            'start': a,
            'end': b,
            'SBP': sbp,
            'DBP': dbp,
            'MAP': cycle_map,
            'PP': pp,
            'HR': hr,
            'period': period,
            'Q1': bool(dbp < 20 or sbp > 300),
            'Q2': bool(cycle_map < 30 or cycle_map > 200),
            'Q3': bool(hr < 20 or hr > 200),
            'Q4': bool(pp < 20),
            'Q5': None,
            'Q6': None,
            'Q7': None,
            'Q8': bool(abs(pressure[b] - pressure[a]) > 20),
            'Q9': bool(mean_dyneg < -3)
        })
    result['complete_cycles'] = len(beats)
    if beats:
        for previous, current in zip(beats[:-1], beats[1:]):
            if previous['end'] != current['start']:
                continue
            current['Q5'] = bool(abs(current['SBP'] - previous['SBP']) > 20)
            previous['Q6'] = bool(abs(current['DBP'] - previous['DBP']) > 20)
            current['Q7'] = bool(abs(current['period'] - previous['period']) > 0.5)
        criteria = [f'Q{q}' for q in range(1, 10)]
        accepted_beats = []
        for beat in beats:
            failed = any((beat[q] is True for q in criteria))
            if not failed:
                accepted_beats.append(beat)
        result['accepted_cycles'] = len(accepted_beats)
        for q in criteria:
            evaluated = [beat[q] for beat in beats if beat[q] is not None]
            result[q] = any(evaluated) if evaluated else None
        if not accepted_beats:
            result['rejection_reason'] = 'Beat_quality_failure'
            return result
        result['accepted_intervals'] = [{'start_sec': beat['start'] / fs, 'end_sec': beat['end'] / fs, 'MAP': float(beat['MAP'])} for beat in accepted_beats]
        result['MAP'] = float(np.average([beat['MAP'] for beat in accepted_beats], weights=[beat['period'] for beat in accepted_beats]))
        result['MAP_method'] = 'Cardiac_cycle_mean'
        if len(accepted_beats) == len(beats):
            result['status'] = 'Accepted_complete'
        else:
            result['status'] = 'Accepted_partial'
        return result
    dy = np.diff(pressure)
    negative_dy = dy[dy < 0]
    mean_dyneg = np.mean(negative_dy) * fs / 125 if len(negative_dy) > 0 else 0.0
    result['Q1'] = bool(pressure.min() < 20 or pressure.max() > 300)
    result['Q2'] = bool(fragment_map < 30 or fragment_map > 200)
    result['Q9'] = bool(mean_dyneg < -3)
    if any((result[q] is True for q in ['Q1', 'Q2', 'Q9'])):
        result['rejection_reason'] = 'Fragment_quality_failure'
        return result
    result['status'] = 'Accepted_incomplete'
    result['MAP'] = fragment_map
    result['MAP_method'] = 'Fragment_mean'
    return result

# Validated GE_ART intervals. Production calls with max_gap_sec=0.0.
def extract_ge_art_map_intervals(df, in_or, out_or, max_gap_sec=0.0, use_autocorrelation=False):
    if max_gap_sec != 0:
        raise ValueError("Production GE_ART does not permit interpolation")
    in_or = pd.Timestamp(in_or)
    out_or = pd.Timestamp(out_or)
    if in_or.tzinfo is None:
        in_or = in_or.tz_localize('America/Los_Angeles')
    if out_or.tzinfo is None:
        out_or = out_or.tz_localize('America/Los_Angeles')
    in_or = in_or.tz_convert('UTC')
    out_or = out_or.tz_convert('UTC')
    surgery_sec = (out_or - in_or).total_seconds()
    if surgery_sec <= 0:
        raise ValueError('Invalid surgical duration')
    df_art = df.loc[df['channel'] == 'GE_ART'].sort_values('timestamp', kind='stable').reset_index(drop=True)
    observed = []
    interpolated = []
    previous = None
    last_end = 0.0
    for row in df_art.itertuples(index=False):
        fs = float(row.sample_rate_hz)
        if not np.isfinite(fs) or fs <= 0:
            previous = None
            continue
        raw = np.asarray(row.raw_values, dtype=float)
        start = (row.timestamp - in_or).total_seconds()
        end = start + len(raw) / fs
        if start < 0 or end > surgery_sec:
            continue
        if end <= start:
            continue
        quality = assess_ge_art_fragment(raw=raw, fs=fs, gain=row.gain_corrected, offset=row.offset, use_autocorrelation=use_autocorrelation)
        if quality['status'] == 'Rejected':
            previous = None
            continue
        if quality['status'] == 'Accepted_partial':
            previous = None
            for interval in quality['accepted_intervals']:
                cycle_start = start + interval['start_sec']
                cycle_end = start + interval['end_sec']
                map_value = float(interval['MAP'])
                if not np.isfinite(map_value):
                    continue
                cycle_start = max(cycle_start, last_end, 0.0)
                cycle_end = min(cycle_end, surgery_sec)
                if cycle_end <= cycle_start:
                    continue
                current = {
                    'start_sec': cycle_start,
                    'end_sec': cycle_end,
                    'MAP_start': map_value,
                    'MAP_end': map_value,
                    'source': 'observed',
                    'SQA_status': 'Accepted_partial',
                    'MAP_method': 'Cardiac_cycle_mean'
                }
                observed.append(current)
                last_end = cycle_end
            previous = None
            continue
        map_value = float(quality['MAP'])
        if not np.isfinite(map_value):
            previous = None
            continue
        start = max(start, last_end)
        if end <= start:
            continue
        current = {
            'start_sec': start,
            'end_sec': end,
            'MAP_start': map_value,
            'MAP_end': map_value,
            'source': 'observed',
            'SQA_status': quality['status'],
            'MAP_method': quality['MAP_method']
        }
        if previous is not None:
            gap = start - previous['end_sec']
            if 0 < gap <= max_gap_sec:
                interpolated.append({
                    'start_sec': previous['end_sec'],
                    'end_sec': start,
                    'MAP_start': previous['MAP_end'],
                    'MAP_end': map_value,
                    'source': 'interpolated',
                    'SQA_status': 'Not_applicable',
                    'MAP_method': 'Linear_interpolation'
                })
        observed.append(current)
        previous = current
        last_end = end
    columns = ['start_sec', 'end_sec', 'MAP_start', 'MAP_end', 'source', 'SQA_status', 'MAP_method']
    df_observed = pd.DataFrame(observed, columns=columns)
    df_interpolated = pd.DataFrame(interpolated, columns=columns)
    df_combined = pd.concat([df_observed, df_interpolated], ignore_index=True).sort_values('start_sec').reset_index(drop=True)
    for table in [df_observed, df_combined]:
        table['duration_sec'] = table['end_sec'] - table['start_sec']
    if not df_combined.empty:
        starts = df_combined['start_sec'].to_numpy()
        ends = df_combined['end_sec'].to_numpy()
        if np.any(ends <= starts):
            raise ValueError('Invalid MAP interval duration')
        if np.any(starts[1:] < ends[:-1] - 1e-06):
            raise ValueError('Overlapping MAP intervals')
        if df_combined['duration_sec'].sum() > surgery_sec + 1e-06:
            raise ValueError('MAP coverage exceeds surgical duration')
    return (df_observed, df_combined, surgery_sec)

# Fifteen duration-weighted pressure and hypotension predictors.
def extract_ge_art_interval_features(df_map, surgery_sec, min_event_sec=60.0):
    features = {'MAP_min': np.nan, 'MAP_p5': np.nan, 'MAP_CV': np.nan}
    for threshold in [65, 55]:
        for name in ['AUT', 'TWA', 'hypo_dur', 'hypo_fraction', 'num_hypo_events', 'len_hypo_event_avg']:
            features[f'{name}_{threshold}'] = np.nan
    if df_map.empty:
        return features
    df_map = df_map.sort_values('start_sec').reset_index(drop=True)
    a = df_map['MAP_start'].to_numpy()
    b = df_map['MAP_end'].to_numpy()
    w = df_map['duration_sec'].to_numpy()
    features['MAP_min'] = min(a.min(), b.min())
    mean_map = np.sum(w * (a + b) / 2) / np.sum(w)
    mean_squared = np.sum(w * (a * a + a * b + b * b) / 3) / np.sum(w)
    variance = max(0, mean_squared - mean_map ** 2)
    features['MAP_CV'] = np.sqrt(variance) / mean_map
    lower = np.minimum(a, b)
    upper = np.maximum(a, b)
    constant = lower == upper
    changing = ~constant

    def weighted_cdf(value):
        fractions = np.zeros(len(a))
        fractions[constant] = (lower[constant] <= value).astype(float)
        fractions[changing] = np.clip((value - lower[changing]) / (upper[changing] - lower[changing]), 0, 1)
        return np.sum(w * fractions) / np.sum(w)
    lo = lower.min()
    hi = upper.max()
    for _ in range(50):
        mid = (lo + hi) / 2
        if weighted_cdf(mid) >= 0.05:
            hi = mid
        else:
            lo = mid
    features['MAP_p5'] = hi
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
            if d0 <= 0 and d1 <= 0:
                if event_start is not None:
                    events.append(event_end - event_start)
                    event_start = None
                    event_end = None
                continue
            elif d0 > 0 and d1 > 0:
                h_start = start
                h_end = end
                area = duration * (d0 + d1) / 2
            elif d0 > 0:
                fraction = d0 / (d0 - d1)
                h_start = start
                h_end = start + duration * fraction
                area = (h_end - h_start) * d0 / 2
            else:
                fraction = d1 / (d1 - d0)
                h_end = end
                h_start = end - duration * fraction
                area = (h_end - h_start) * d1 / 2
            hypo_sec += h_end - h_start
            aut += area
            if event_start is None:
                event_start = h_start
                event_end = h_end
            elif abs(h_start - event_end) <= 1e-06:
                event_end = h_end
            else:
                events.append(event_end - event_start)
                event_start = h_start
                event_end = h_end
        if event_start is not None:
            events.append(event_end - event_start)
        events = [event / 60 for event in events if event >= min_event_sec]
        features[f'AUT_{threshold}'] = aut / 60
        features[f'TWA_{threshold}'] = aut / surgery_sec
        features[f'hypo_dur_{threshold}'] = hypo_sec / 60
        features[f'hypo_fraction_{threshold}'] = 100 * hypo_sec / surgery_sec
        features[f'num_hypo_events_{threshold}'] = len(events)
        features[f'len_hypo_event_avg_{threshold}'] = np.mean(events) if events else 0.0
    return features


def validate_map_intervals(intervals, surgery_sec):
    """Validate observed, nonoverlapping MAP intervals within surgery."""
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
    if np.any(starts[1:] < np.maximum.accumulate(ends)[:-1] - 1e-6):
        raise ValueError("Overlapping MAP intervals")
    observed_sec = float(durations.sum())
    if observed_sec > surgery_sec + 1e-6:
        raise ValueError("Invalid observed MAP duration")
    return observed_sec


def _atomic_csv(df, path):
    path = Path(path)
    temporary_path = path.with_suffix(".tmp.csv")
    df.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def process_art_procedure(files, log_id):
    """Process both ART channels independently; keep a row even on failure."""
    record = {
        "LOG_ID": log_id, "SQA_version": ART_SQA_VERSION,
        "ART_selected_channel": None, "ART_selection_status": "Not_assessed",
        "surgery_minutes": np.nan,
        "ART_observed_sec": np.nan, "ART_observed_coverage_pct": np.nan,
        "ART_observed_missing_pct": np.nan, "ART_archive_error_count": 0,
        "INVP1_forward_corrected_fragments": np.nan,
        "INVP1_backward_corrected_fragments": np.nan,
        "INVP1_timestamp_corrected_fragments": np.nan,
        "ART_feature_error": None, "error": None,
        **{feature: np.nan for feature in ART_FEATURES}
    }
    for channel in ART_CHANNELS:
        record.update({
            f"{channel}_available": None, f"{channel}_observed_sec": np.nan,
            f"{channel}_coverage_pct": np.nan, f"{channel}_error": None
        })
    processing_errors = []
    try:
        # Validate surgical boundaries and patient identifier
        in_values = files["IN_OR_DTTM"].dropna().unique()
        out_values = files["OUT_OR_DTTM"].dropna().unique()
        if len(in_values) != 1 or len(out_values) != 1:
            raise ValueError("Inconsistent surgical timestamps")
        if "MRN" in files.columns and files["MRN"].nunique() != 1:
            raise ValueError("Inconsistent patient identifier")
        boundaries = standardise_surgical_timestamps(in_values[0], out_values[0])
        in_or, out_or = boundaries["IN_OR_UTC"], boundaries["OUT_OR_UTC"]
        surgery_sec = boundaries["surgery_sec"]
        record["surgery_minutes"] = surgery_sec / 60

        # Fault-tolerant decoding: skip corrupt archives, not procedures
        segments, archive_errors = load_art_segments_v4(files)
        record["ART_archive_error_count"] = len(archive_errors)
        processing_errors.extend(f"{e['filename']}: {e['error']}" for e in archive_errors)
        available = set(segments["channel"])
        channel_intervals = {}

        for channel in ART_CHANNELS:
            record[f"{channel}_available"] = True if channel in available else (None if archive_errors else False)
            if channel not in available:
                if not archive_errors:
                    record[f"{channel}_observed_sec"] = 0.0
                    record[f"{channel}_coverage_pct"] = 0.0
                continue
            try:
                if channel == "INVP1":
                    original = segments.loc[segments["channel"] == "INVP1"]
                    corrected, stats = correct_invp1_fragment_timestamps_v6(original)
                    record["INVP1_forward_corrected_fragments"] = stats["V5_corrected_fragments"]
                    record["INVP1_backward_corrected_fragments"] = stats["backward_corrected"]
                    record["INVP1_timestamp_corrected_fragments"] = stats["V6_corrected_fragments"]
                    intervals = screen_invp1_coverage(corrected, in_or, out_or, return_intervals=True)
                else:
                    # No interpolation across GE_ART fragment gaps
                    intervals, _, _ = extract_ge_art_map_intervals(
                        segments, in_or, out_or, max_gap_sec=0.0, use_autocorrelation=False
                    )
                intervals = intervals.sort_values("start_sec").reset_index(drop=True) if not intervals.empty else intervals
                observed_sec = validate_map_intervals(intervals, surgery_sec)
                record[f"{channel}_observed_sec"] = observed_sec
                record[f"{channel}_coverage_pct"] = 100 * observed_sec / surgery_sec
                if observed_sec > 0:
                    channel_intervals[channel] = intervals
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                record[f"{channel}_error"] = message
                processing_errors.append(f"{channel}: {message}")

        # Select the channel with the greatest observed MAP duration.
        # Preserve the existing GE_ART tie-break rule; never merge channels.
        if channel_intervals:
            selected = max(channel_intervals, key=lambda c: (record[f"{c}_observed_sec"], c == "GE_ART"))
            record["ART_selected_channel"] = selected
            record["ART_selection_status"] = "Both_pass" if len(channel_intervals) == 2 else f"{selected}_only_pass"
            selected_sec = record[f"{selected}_observed_sec"]
            record["ART_observed_sec"] = selected_sec
            record["ART_observed_coverage_pct"] = 100 * selected_sec / surgery_sec
            record["ART_observed_missing_pct"] = 100 - record["ART_observed_coverage_pct"]
            try:
                features = extract_ge_art_interval_features(channel_intervals[selected], surgery_sec, min_event_sec=60.0)
                for name in ART_FEATURES:
                    value = features.get(name, np.nan)
                    record[name] = float(value) if pd.notna(value) and np.isfinite(value) else np.nan
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                record["ART_feature_error"] = message
                processing_errors.append(f"Feature extraction: {message}")
        elif processing_errors:
            record["ART_selection_status"] = "Processing_error"
        else:
            record["ART_selection_status"] = "Neither_pass" if available else "No_ART_channel"
            record["ART_observed_sec"] = 0.0
            record["ART_observed_coverage_pct"] = 0.0
            record["ART_observed_missing_pct"] = 100.0
    except Exception as exc:
        processing_errors.append(f"{type(exc).__name__}: {exc}")
        if record["ART_selected_channel"] is None:
            record["ART_selection_status"] = "Processing_error"
    record["error"] = " | ".join(processing_errors) if processing_errors else None
    return record


def finalise_art_features(input_path=None, output_path=None):
    """Apply the validated GE_ART event policy without removing LOG_IDs."""
    input_path = Path(input_path) if input_path is not None else ART_OUTPUT_DIR / "ART_features.csv"
    output_path = Path(output_path) if output_path is not None else ART_OUTPUT_DIR / "ART_features_final.csv"
    df_art = pd.read_csv(input_path, dtype={"LOG_ID": str})
    if df_art["LOG_ID"].duplicated().any():
        raise ValueError("Duplicated LOG_IDs")
    if not df_art["SQA_version"].eq(ART_SQA_VERSION).all():
        raise ValueError("ART feature version mismatch")
    ge_art_mask = df_art["ART_selected_channel"].eq("GE_ART")
    invp1_mask = df_art["ART_selected_channel"].eq("INVP1")
    df_art.loc[ge_art_mask, list(ART_EVENT_FEATURES)] = np.nan
    df_art[list(ART_FEATURES)] = df_art[list(ART_FEATURES)].replace([np.inf, -np.inf], np.nan)
    df_art["ART_available_features"] = df_art[list(ART_FEATURES)].notna().sum(axis=1)
    df_art["ART_event_features_status"] = "No_valid_MAP"
    df_art.loc[ge_art_mask, "ART_event_features_status"] = "Excluded_GE_ART_recording_gaps"
    df_art.loc[invp1_mask, "ART_event_features_status"] = "Retained_INVP1_V6"
    _atomic_csv(df_art, output_path)
    print("\nFinal ART feature availability:")
    print(df_art[list(ART_FEATURES)].notna().sum())
    print("\nAvailable predictors per LOG_ID:")
    print(df_art["ART_available_features"].value_counts().sort_index())
    print("\nFeature availability by channel:")
    print(pd.crosstab(df_art["ART_selected_channel"].fillna("None"), df_art["ART_available_features"]))
    print(f"\nExported: {output_path}")
    return df_art


def compile_art_features(checkpoint_every=10, test_limit=None, test_cohort=None):
    """Extract ART predictors with atomic, versioned checkpoints."""
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if test_limit is not None and test_limit < 1:
        raise ValueError("test_limit must be positive")
    ART_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    testing = test_limit is not None or test_cohort is not None
    output_path = ART_OUTPUT_DIR / ("ART_features_test.csv" if testing else "ART_features.csv")
    final_path = ART_OUTPUT_DIR / ("ART_features_test_final.csv" if testing else "ART_features_final.csv")

    # Production inventory; an explicit test cohort needs only a LOG_ID column.
    df = pd.read_parquet(PARQUET_M_WAVEFORM_ALIGNED_TS)
    df = df.loc[df["LOG_ID"].notna()].copy()
    df["LOG_ID"] = df["LOG_ID"].astype(str)
    grouped = df.groupby("LOG_ID", sort=False)
    all_ids = sorted(grouped.groups)
    if test_cohort is not None:
        requested = pd.read_csv(test_cohort, dtype={"LOG_ID": str})["LOG_ID"]
        if requested.isna().any() or requested.duplicated().any():
            raise ValueError("Invalid LOG_IDs in test cohort")
        all_ids = requested.tolist()
        if not set(all_ids).issubset(grouped.groups):
            raise ValueError("Test cohort contains LOG_IDs absent from inventory")
    if test_limit is not None:
        all_ids = all_ids[:test_limit]
    if not all_ids:
        raise ValueError("Empty ART extraction cohort")

    # Resume only a matching-version checkpoint from the same cohort.
    records = {}
    if output_path.exists():
        previous = pd.read_csv(output_path, dtype={"LOG_ID": str})
        if previous["LOG_ID"].duplicated().any():
            raise ValueError("Duplicate checkpoint LOG_IDs")
        if not set(previous["LOG_ID"]).issubset(all_ids):
            raise ValueError("Checkpoint cohort mismatch")
        if not previous["SQA_version"].eq(ART_SQA_VERSION).all():
            raise ValueError("Checkpoint SQA version mismatch")
        records = {row["LOG_ID"]: row for row in previous.to_dict("records")}
    pending = [log_id for log_id in all_ids if log_id not in records]
    print(f"\nART feature extraction: {ART_SQA_VERSION}")
    print(f"Total LOG_IDs: {len(all_ids):,}")
    print(f"Previously completed: {len(records):,}")
    print(f"Pending: {len(pending):,}")
    print(f"Output: {output_path}")

    def save_checkpoint():
        if records:
            checkpoint = pd.DataFrame(list(records.values())).sort_values("LOG_ID").reset_index(drop=True)
            _atomic_csv(checkpoint, output_path)

    progress = tqdm(pending, desc="ART V6 feature extraction", unit="procedure", dynamic_ncols=True)
    consecutive_errors = 0
    try:
        for number, log_id in enumerate(progress, start=1):
            record = process_art_procedure(grouped.get_group(log_id), log_id)
            records[log_id] = record
            failed = record["ART_selection_status"] == "Processing_error"
            consecutive_errors = consecutive_errors + 1 if failed else 0
            if failed:
                tqdm.write(f"Error {log_id}: {record['error']}")
            progress.set_postfix({
                "completed": f"{len(records)}/{len(all_ids)}",
                "selected": record["ART_selected_channel"] or "None",
                "coverage": f"{record['ART_observed_coverage_pct']:.2f}%",
                "status": record["ART_selection_status"]
            })
            if number % checkpoint_every == 0:
                save_checkpoint()
            if consecutive_errors >= 10:
                tqdm.write("Stopped after 10 consecutive processing errors.")
                break
    finally:
        save_checkpoint()

    result = pd.DataFrame(list(records.values())).sort_values("LOG_ID").reset_index(drop=True)
    print("\nART selection status:")
    print(result["ART_selection_status"].value_counts(dropna=False))
    print("\nSelected ART channels:")
    print(result["ART_selected_channel"].value_counts(dropna=False))
    issues = result.loc[result["error"].notna() & result["error"].astype(str).str.strip().ne("")]
    print("\nProcedures with processing limitations:")
    print(issues[["LOG_ID", "ART_selection_status", "ART_selected_channel", "error"]].to_string(index=False))
    print(f"\nCompleted: {len(result):,}/{len(all_ids):,}")
    print(f"Output: {output_path}")
    if len(records) == len(all_ids):
        finalise_art_features(output_path, final_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Production MOVER ART V6 extraction")
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--test-cohort", type=Path, default=None, help="CSV containing explicit LOG_IDs for testing")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()
    compile_art_features(
        checkpoint_every=args.checkpoint_every, test_limit=args.test_limit, test_cohort=args.test_cohort
    )
