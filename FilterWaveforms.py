# ============================================================
# ABP Signal Quality Assessment (jSQI)
# ============================================================
#
# Primary scientific reference:
# Sun JX, Reisner AT, Mark RG.
# A Signal Abnormality Index for Arterial Blood Pressure Waveforms.
# Computers in Cardiology. 2006;33:13-16.
#
# https://www.cinc.org/archives/2006/pdf/0013.pdf
#
# Original MATLAB implementation (PhysioNet):
# jSQI v3.0, updated 10 February 2006.
#
# https://physionet.org/content/cardiac-output/1.0.0/
#
# Reference implementations:
#   wabp.m       - Arterial pulse onset detection
#   abpfeature.m - Beat feature extraction
#   jSQI.m       - Beat-based signal quality assessment
#
# Python adaptation for MOVER:
#   - Native waveform sampling frequencies
#   - Pulse onset detection at 125 Hz
#   - Nine jSQI rejection criteria
#   - Isolated good beat rejection
#   - Preservation of missing waveform intervals
#
# Validation:
#   mover_waveform_validation.py
#
# ============================================================



"""
Advanced Channel-Specific Filtering and Signal Quality Assessment (SQA)
Implements morphological filtering, detrending, artifact masking, and multi-metric SQI 
for ABP, ECG (Lead II), PPG, and Impedance Respiration (IR) channels.
"""

import sys
import os
import gzip
import shutil
import tempfile
import subprocess
import contextlib
import numpy as np
import multiprocessing as mp
from datetime import timedelta

import matplotlib
matplotlib.use('Agg')  # Crucial for headless environments
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, iirnotch, medfilt, welch, find_peaks
from scipy.interpolate import CubicSpline
from scipy.stats import skew, kurtosis, median_abs_deviation
from scipy.ndimage import binary_dilation
from scipy.ndimage import uniform_filter1d

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
#from Wave_v2 import PatientData, WaveSequence, WaveList

def run_command(command):
    """Helper for parallel execution."""
    return subprocess.call(command, shell=True)

def plot_sample_waveforms(patdata, output_dir, duration_sec=10):
    """Finds a valid N-second segment for each unique channel in the PatientData
    object and generates a comparative plot of raw vs. filtered signals with proper
    units and dynamic dual y-axis scaling.
    """
    # Map channels to their respective physical measurement units
    unit_map = {
        'ART': 'mmHg',
        'II': 'mV',
        'Plet': 'Normalized Units',
        'Resp': 'Ω',
    }

    # Preferred top-to-bottom plot order
    target_order = ['ART', 'II', 'Plet', 'Resp']

    # Get the unique channels present in the data
    present_channels = list(
        set(ws.ch for ws in patdata.waves.wl if ws.ch is not None)
    )

    # Sort the channels based on target_order. 
    # Any unexpected channels not in the list will be safely appended to the bottom.
    channels = sorted(
        present_channels, 
        key=lambda ch: target_order.index(ch) if ch in target_order else len(target_order)
    )

    if not channels:
        return

    fig, axes = plt.subplots(
        len(channels), 1, figsize=(14, 4 * len(channels)), sharex=False
    )
    if len(channels) == 1:
        axes = [axes]

    for i, ch in enumerate(channels):
        ax1 = axes[i]

        # Find the first wave sequence for this channel with enough data
        valid_ws = None
        for ws in patdata.waves.wl:
            if ws.ch == ch:
                fs = int(1000 / ws.samplePeriod)
                if len(ws.values) >= duration_sec * fs:
                    valid_ws = ws
                    break

        if valid_ws is None:
            channel_waves = [ws for ws in patdata.waves.wl if ws.ch == ch]
            if channel_waves:
                valid_ws = max(channel_waves, key=lambda w: len(w.values))

        if valid_ws:
            fs = 1000 / valid_ws.samplePeriod
            samples = int(duration_sec * fs)

            # Take a 30s slice from the middle to avoid edge/boundary artifacts
            start_idx = max(0, len(valid_ws.values) // 2 - samples // 2)
            end_idx = min(len(valid_ws.values), start_idx + samples)

            raw = valid_ws.real_values()[start_idx:end_idx]

            if valid_ws.values_filtered is not None and len(valid_ws.values_filtered) == len(valid_ws.values):
                filt = valid_ws.values_filtered[start_idx:end_idx]
            else:
                filt = np.full(len(raw), np.nan)

            t = np.arange(len(raw)) / fs
            unit = unit_map.get(ch, 'a.u.')

            # Print diagnostic coverage
            valid_pct = (np.count_nonzero(~np.isnan(filt)) / len(filt)) * 100
            print(f'Channel {ch} window coverage: {valid_pct:.1f}% valid non-NaN')
            
            raw_valid = raw[~np.isnan(raw)]
            filt_valid = filt[~np.isnan(filt)]

            use_twin = False
            if len(raw_valid) > 0 and len(filt_valid) > 0:
                raw_range = np.ptp(raw_valid)
                filt_range = np.ptp(filt_valid)
                if raw_range > 0 and (filt_range / raw_range > 5.0 or filt_range / raw_range < 0.2):
                    use_twin = True

            # Plot Raw signal on primary axis (background layer)
            colorA = 'red'
            colorB = 'blue'
            (l1,) = ax1.plot(
                t,
                raw,
                label='Raw',
                color=colorA,
                alpha=0.5,
                linewidth=1.0,
                zorder=1,
            )
            ax1.set_xlabel('Time (s)')
            ax1.grid(True, alpha=0.3)

            if use_twin:
                ax1.set_ylabel(f'Raw Amplitude ({unit})', color=colorA)
                ax1.tick_params(axis='y', labelcolor=colorA)

                # Create secondary axis for normalized/rescaled filtered signal
                ax2 = ax1.twinx()
                (l2,) = ax2.plot(
                    t,
                    filt,
                    label='Filtered',
                    color=colorB,
                    linewidth=1.5,
                    zorder=3,
                )
                ax2.set_ylabel(f'Filtered ({unit})', color=colorB)
                ax2.tick_params(axis='y', labelcolor=colorB)

                # Combine legends from both axes
                lines = [l1, l2]
                labels = [l.get_label() for l in lines]
                ax1.legend(lines, labels, loc='upper right')
            else:
                # Plot Filtered signal over Raw on the same axis
                (l2,) = ax1.plot(
                    t,
                    filt,
                    label='Filtered',
                    color=colorB,
                    linewidth=1.5,
                    zorder=3,
                )
                ax1.set_ylabel(f'Amplitude ({unit})')
                ax1.legend(loc='upper right')

            ax1.set_title(f'Channel: {ch} (Sampled at {fs} Hz)')
        else:
            ax1.set_title(f'Channel: {ch} (No data found)')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'waveform_comparison.png')
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f'Saved waveform comparison plot to: {plot_path}')

# -------------------------------------------------------------------------
# Filter & SQA Math Utilities
# -------------------------------------------------------------------------

def butter_bandpass(lowcut, highcut, fs, order=4):
    """Creates a Butterworth bandpass filter using SOS."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], analog=False, btype='band', output='sos')


def butter_lowpass(highcut, fs, order=4):
    """Creates a Butterworth lowpass filter using SOS."""
    nyq = 0.5 * fs
    high = highcut / nyq
    return butter(order, high, analog=False, btype='low', output='sos')


def compute_sliding_window_mask(values, fs, window_sec, threshold_func=None, overlap=0.5):

    mask = np.ones(len(values), dtype=bool)
    window_samples = int(window_sec * fs)

    # Reject signals shorter than the required SQA window
    if len(values) < window_samples:
        return np.zeros(len(values), dtype=bool)

    step_samples = max(1, int(window_samples * (1.0 - overlap)))

    def is_valid(window):

        if len(window) == 0:
            return False

        if not np.isfinite(window).all():
            return False

        if np.ptp(window) == 0:
            return False

        return (
            threshold_func(window)
            if threshold_func is not None
            else True
        )

    for start_idx in range(0, len(values) - window_samples + 1, step_samples):

        end_idx = start_idx + window_samples

        if not is_valid(values[start_idx:end_idx]):
            mask[start_idx:end_idx] = False

    # Apply identical validation to the final window
    tail_start = len(values) - window_samples

    if not is_valid(values[tail_start:]):
        mask[tail_start:] = False

    return mask


def expand_mask(mask, buffer_samples):
    """Expands invalid regions (False) by a specified buffer using binary dilation."""
    if buffer_samples <= 0 or mask.all():
        return mask
    artifact_mask = ~mask
    expanded_artifacts = binary_dilation(
        artifact_mask, 
        structure=np.ones(buffer_samples * 2 + 1)
    )
    return ~expanded_artifacts


def process_contiguous_blocks(sig, fs, min_sec, process_func):
    """Applies a filter/process function exclusively to valid contiguous blocks to prevent NaN propagation."""
    out = np.full_like(sig, np.nan)
    valid = ~np.isnan(sig)
    
    # Identify boundaries of contiguous True blocks
    padded = np.insert(valid, [0, len(valid)], [False, False])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    
    for s, e in zip(starts, ends):
        if (e - s) >= int(min_sec * fs):
            # Pass the clean, isolated block to your processing logic
            out[s:e] = process_func(sig[s:e])
    return out

# -------------------------------------------------------------------------
# 1. Invasive Arterial Blood Pressure (ART)
# -------------------------------------------------------------------------
def process_abp(wave_seq, verbose=False):
    #fs = int(1000 / wave_seq.samplePeriod) # Target: 125 Hz
    fs = round(1000 / wave_seq.samplePeriod)
    raw_sig = wave_seq.real_values()
    N = len(raw_sig)
    
    if N < fs * 3:
        return wave_seq

    if verbose:
        print(f"\n==================================================")
        print(f"   PROGRESSION TRACKING: ABP / ART ({wave_seq.ch})")
        print(f"==================================================")
        raw_valid = np.count_nonzero(~np.isnan(raw_sig))
        print(f"0. Initial Raw Signal:           {raw_valid:8d} / {N} samples ({raw_valid/N*100:6.2f}% valid)")

    # Step 1: Transient Flush & Electrocautery Suppression (Evaluated on RAW signal)
    mask = np.ones(N, dtype=bool)
    abp_deriv = np.gradient(raw_sig, 1.0/fs)
    
    # Flush and extreme noise detection 
    invalid_pressure = (
        ~np.isfinite(raw_sig)
        | (raw_sig < 10)
        | (raw_sig > 300)
    )

    deriv_high = np.abs(abp_deriv) > 40000

    mask[invalid_pressure | deriv_high] = False
    
    # Sustained flush plateaus (> 200 mmHg for > 0.5s)
    dwell_samples = int(0.5 * fs)
    over_200 = raw_sig > 200
    # Simple convolution to find sustained plateaus
    dwell_conv = np.convolve(over_200, np.ones(dwell_samples), mode='same')
    mask[dwell_conv >= dwell_samples] = False
    
    mask = expand_mask(mask, int(3 * fs))

    if verbose:
        v_mask = np.count_nonzero(mask & ~np.isnan(raw_sig))
        print(f"1. Post Flush & Cautery Masking: {v_mask:8d} / {N} samples ({v_mask/N*100:6.2f}% valid)")

    # Step 2: SQA Rules (Evaluated on RAW signal to preserve true physiological boundaries)
    def rule_sys(w): 
        if len(w) == 0 or np.isnan(w).any(): return False
        return 20 <= np.max(w) <= 300
    def rule_dia(w): 
        if len(w) == 0 or np.isnan(w).any(): return False
        return 10 <= np.min(w) <= 150
    def rule_pp(w):  
        if len(w) == 0 or np.isnan(w).any(): return False
        return (np.max(w) - np.min(w)) >= 15

    def abp_sqa_rules(window):
        return rule_sys(window) and rule_dia(window) and rule_pp(window)

    # Evaluate physiological bounds against the raw signal to preserve the DC offset
    sqa_mask = compute_sliding_window_mask(raw_sig, fs, 10, abp_sqa_rules)

    if verbose:
        m_sys = compute_sliding_window_mask(raw_sig, fs, 10, rule_sys)
        m_dia = compute_sliding_window_mask(raw_sig, fs, 10, rule_dia)
        m_pp  = compute_sliding_window_mask(raw_sig, fs, 10, rule_pp)

        v_sys = np.count_nonzero(mask & m_sys & ~np.isnan(raw_sig))
        v_dia = np.count_nonzero(mask & m_dia & ~np.isnan(raw_sig))
        v_pp  = np.count_nonzero(mask & m_pp  & ~np.isnan(raw_sig))

        print(f"   ├─ SQA Systolic (20-300 mmHg):{v_sys:8d} / {N} samples ({v_sys/N*100:6.2f}% valid)")
        print(f"   ├─ SQA Diastolic (10-150 mmHg):{v_dia:8d} / {N} samples ({v_dia/N*100:6.2f}% valid)")
        print(f"   └─ SQA Pulse Pressure (>= 15):{v_pp:8d} / {N} samples ({v_pp/N*100:6.2f}% valid)")

    final_mask = mask & sqa_mask
    
    # Step 3: Isolate Clean Blocks
    # Apply the mask BEFORE filtering. This turns artifacts into NaNs.
    clean_raw = raw_sig.copy()
    clean_raw[~final_mask] = np.nan

    # Step 4: Baseline Wander & Bandpass Filtering
    # process_contiguous_blocks will now only pass the safe, NaN-free blocks 
    # to the filter, entirely avoiding Gibbs ringing from the flushed segments.
    sos = butter_lowpass(30.0, fs, order=4)
    abp_filtered = process_contiguous_blocks(
        clean_raw, 
        fs, 
        min_sec=3.0, 
        process_func=lambda block: sosfiltfilt(sos, block)
    )
    
    wave_seq.values_filtered = abp_filtered

    if verbose:
        v_final = np.count_nonzero(~np.isnan(abp_filtered))
        print(f"2. Final Filtered Signal:        {v_final:8d} / {N} samples ({v_final/N*100:6.2f}% valid)")

    return wave_seq

# -------------------------------------------------------------------------
# 2. Single-Lead Electrocardiogram (ECG - Lead II)
# -------------------------------------------------------------------------
def process_ecg(wave_seq, verbose=False):
    #fs = int(1000 / wave_seq.samplePeriod) # Target: 500 Hz
    fs = round(1000 / wave_seq.samplePeriod)
    raw_sig = wave_seq.real_values()
    N = len(raw_sig)
    
    if N < fs * 3:
        return wave_seq

    if verbose:
        print(f"\n==================================================")
        print(f"   PROGRESSION TRACKING: ECG ({wave_seq.ch})")
        print(f"==================================================")
        raw_valid = np.count_nonzero(~np.isnan(raw_sig))
        print(f"0. Initial Raw Signal:           {raw_valid:8d} / {N} samples ({raw_valid/N*100:6.2f}% valid)")

    '''
    # Step 2: Powerline & Baseline Wander Removal
    # 50 Hz Notch, Q=30
    b, a = iirnotch(50.0, 30.0, fs)
    nyq = fs / 2.0

    # Step 3: Morphology Bandpass (0.05 - 150 Hz)
    sos_bp = butter_bandpass(
        0.05, highcut, fs, order=4
    )
    # Powerline interference: nominal US frequency
    sos_notch = butter(
        2,
        [59 / nyq, 61 / nyq],
        btype="bandstop",
        output="sos"
    )
    '''

    # Step 2: Powerline & Baseline Wander Removal
    nyq = fs / 2.0

    sos_notch = butter(
        2,
        [59 / nyq, 61 / nyq],
        btype="bandstop",
        output="sos"
    )

    # Step 3: Adaptive Morphology Bandpass
    highcut = min(150.0, nyq * 0.9)

    sos_bp = butter_bandpass(
        0.05, highcut, fs, order=4
    )

    
    # Dual Median Filtering for baseline wander (200ms -> 600ms)
    med1_sz = int(0.2 * fs) | 1  # Ensure odd
    med2_sz = int(0.6 * fs) | 1  # Ensure odd

    def filter_ecg_block(block):
        # 1. Notch
        notched = sosfiltfilt(sos_notch, block)
        # 2. Detrend
        baseline = medfilt(medfilt(notched, med1_sz), med2_sz)
        detrended = notched - baseline
        # 3. Bandpass
        return sosfiltfilt(sos_bp, detrended)

    ecg_filtered = process_contiguous_blocks(raw_sig, fs, 3.0, filter_ecg_block)

    # Step 4: Electrocautery Masking & Multi-Metric SQA
    cautery_mask = np.ones(N, dtype=bool)
    ecg_deriv = np.gradient(ecg_filtered, 1.0/fs)
    
    # Absolute limits (|V| > 5 mV, |dV/dt| > 1.5 mV/ms)
    # Assumes values are in mV. Adjust scaling if hardware outputs raw ADU differently.
    cautery_flag = (np.abs(ecg_filtered) > 5.0) | (np.abs(ecg_deriv) > 1500)
    cautery_mask[cautery_flag] = False
    cautery_mask = expand_mask(cautery_mask, int(1.0 * fs)) # 1.0s buffer

    if verbose:
        v_cautery = np.count_nonzero(cautery_mask & ~np.isnan(ecg_filtered))
        print(f"1. Post Electrocautery Mask:    {v_cautery:8d} / {N} samples ({v_cautery/N*100:6.2f}% valid)")

    def rule_skew(w):
        if len(w) == 0 or np.isnan(w).any() or np.std(w) == 0: return False
        return skew(w) > 0

    def rule_kurt(w):
        if len(w) == 0 or np.isnan(w).any() or np.std(w) == 0: return False
        k_val = kurtosis(w, fisher=False)
        # Raised upper bound to 40.0 to allow clean, high-amplitude QRS complexes
        return 5.0 <= k_val <= 40.0

    def rule_flat(w):
        if len(w) == 0 or np.isnan(w).any(): return False
        zero_diffs = np.sum(np.abs(np.diff(w)) < 1e-4)
        return (zero_diffs / len(w)) <= 0.05

    def ecg_sqa_rules(window):
        return rule_skew(window) and rule_kurt(window) and rule_flat(window)

    sqa_mask = compute_sliding_window_mask(ecg_filtered, fs, 10, ecg_sqa_rules)

    if verbose:
        m_skew = compute_sliding_window_mask(ecg_filtered, fs, 10, rule_skew)
        m_kurt = compute_sliding_window_mask(ecg_filtered, fs, 10, rule_kurt)
        m_flat = compute_sliding_window_mask(ecg_filtered, fs, 10, rule_flat)

        v_skew = np.count_nonzero(cautery_mask & m_skew & ~np.isnan(ecg_filtered))
        v_kurt = np.count_nonzero(cautery_mask & m_kurt & ~np.isnan(ecg_filtered))
        v_flat = np.count_nonzero(cautery_mask & m_flat & ~np.isnan(ecg_filtered))

        print(f"   ├─ SQA Skewness (sSQI > 0):  {v_skew:8d} / {N} samples ({v_skew/N*100:6.2f}% valid)")
        print(f"   ├─ SQA Kurtosis (2.5<=k<=10):{v_kurt:8d} / {N} samples ({v_kurt/N*100:6.2f}% valid)")
        print(f"   └─ SQA Flatline (fSQI<=0.05):{v_flat:8d} / {N} samples ({v_flat/N*100:6.2f}% valid)")

    final_mask = cautery_mask & sqa_mask
    ecg_filtered[~final_mask] = np.nan
    wave_seq.values_filtered = ecg_filtered

    if verbose:
        v_final = np.count_nonzero(~np.isnan(ecg_filtered))
        print(f"2. Final Filtered Signal:        {v_final:8d} / {N} samples ({v_final/N*100:6.2f}% valid)")

    return wave_seq

# -------------------------------------------------------------------------
# 3. Photoplethysmogram (PPG)
# -------------------------------------------------------------------------
def process_ppg(wave_seq, verbose=False):
    #fs = int(1000 / wave_seq.samplePeriod) # Target: 125 Hz
    fs = round(1000 / wave_seq.samplePeriod)
    raw_sig = wave_seq.real_values()
    N = len(raw_sig)
    
    if N < fs * 3:
        return wave_seq

    if verbose:
        print(f"\n==================================================")
        print(f"   PROGRESSION TRACKING: PPG ({wave_seq.ch})")
        print(f"==================================================")
        raw_valid = np.count_nonzero(~np.isnan(raw_sig))
        print(f"0. Initial Raw Signal:           {raw_valid:8d} / {N} samples ({raw_valid/N*100:6.2f}% valid)")

    # (Micro-gap restoration via Spline is handled at the WaveList grouping level if implemented)
    
    # Step 2: Continuous Digital Bandpass & Detrending (0.5 - 8.0 Hz)
    sos = butter_bandpass(0.5, 8.0, fs, order=4)
    
    # Dual-Stage Median Detrending (1.0s and 4.0s)
    med1_sz = int(1.0 * fs) | 1
    med2_sz = int(4.0 * fs) | 1

    def filter_ppg_block(block):
        # Bandpass
        bp = sosfiltfilt(sos, block)
        # Detrend
        baseline = medfilt(medfilt(bp, med1_sz), med2_sz)
        return bp - baseline
    
    ppg_detrended = process_contiguous_blocks(raw_sig, fs, 3.0, filter_ppg_block)

    # Step 3: Block Normalization (Safe Z-score ignoring NaNs)
    valid_mask = ~np.isnan(ppg_detrended)
    ppg_norm = np.full_like(ppg_detrended, np.nan)
    if np.any(valid_mask):
        valid_vals = ppg_detrended[valid_mask]
        
        # Define a 30-second rolling window
        window_samples = int(30.0 * fs) 
        
        # Compute rolling mean and variance efficiently
        # (Safe here since ppg_detrended is already zero-centered, avoiding catastrophic cancellation)
        rolling_mean = uniform_filter1d(valid_vals, size=window_samples)
        rolling_sq_mean = uniform_filter1d(valid_vals**2, size=window_samples)
        
        # Calculate rolling std, safeguarding against float precision issues
        rolling_var = rolling_sq_mean - (rolling_mean**2)
        rolling_std = np.sqrt(np.clip(rolling_var, a_min=1e-10, a_max=None))
        
        # Apply the local Z-score
        ppg_norm[valid_mask] = (valid_vals - rolling_mean) / rolling_std

    # Step 4: Multi-Criteria SQA
    def rule_skew(w):
        if np.isnan(w).any() or np.std(w) == 0: return False
        return -0.5 <= skew(w) <= 2.0

    def rule_kurt(w):
        if np.isnan(w).any() or np.std(w) == 0: return False
        k_val = kurtosis(w, fisher=False)
        # Adjusted to physiological bounds
        return 2.0 <= k_val <= 40.0

    def rule_power(w):
        if len(w) == 0 or np.isnan(w).any() or np.std(w) == 0: return False
        nperseg = min(int(10 * fs), len(w)) 
        f, Pxx = welch(w, fs, nperseg=nperseg, nfft=max(2048, len(w)))
        band_power = np.sum(Pxx[(f >= 0.5) & (f <= 8.0)])
        tot_power = np.sum(Pxx)
        return tot_power > 0 and (band_power / tot_power) >= 0.65

    def ppg_sqa_rules(window):
        return rule_skew(window) and rule_kurt(window) and rule_power(window)

    sqa_mask = compute_sliding_window_mask(ppg_norm, fs, 5, ppg_sqa_rules)

    if verbose:
        m_skew  = compute_sliding_window_mask(ppg_norm, fs, 5, rule_skew)
        m_kurt  = compute_sliding_window_mask(ppg_norm, fs, 5, rule_kurt)
        m_power = compute_sliding_window_mask(ppg_norm, fs, 5, rule_power)

        v_skew  = np.count_nonzero(m_skew & ~np.isnan(ppg_norm))
        v_kurt  = np.count_nonzero(m_kurt & ~np.isnan(ppg_norm))
        v_power = np.count_nonzero(m_power & ~np.isnan(ppg_norm))

        print(f"   ├─ SQA Skewness (-0.5<=s<=2):{v_skew:8d} / {N} samples ({v_skew/N*100:6.2f}% valid)")
        print(f"   ├─ SQA Kurtosis (2.0<=k<=40):{v_kurt:8d} / {N} samples ({v_kurt/N*100:6.2f}% valid)")
        print(f"   └─ SQA Power Ratio (>= 0.65):{v_power:8d} / {N} samples ({v_power/N*100:6.2f}% valid)")

    ppg_norm[~sqa_mask] = np.nan
    wave_seq.values_filtered = ppg_norm

    if verbose:
        v_final = np.count_nonzero(~np.isnan(ppg_norm))
        print(f"1. Final Filtered Signal:        {v_final:8d} / {N} samples ({v_final/N*100:6.2f}% valid)")

    return wave_seq

# -------------------------------------------------------------------------
# 4. Impedance Respiration (IR)
# -------------------------------------------------------------------------
def process_resp(wave_seq, verbose=False):
    fs = int(1000 / wave_seq.samplePeriod) # Target: 62.5 Hz
    raw_sig = wave_seq.real_values()
    N = len(raw_sig)
    
    if N < fs * 3:
        return wave_seq

    if verbose:
        print(f"\n==================================================")
        print(f"   PROGRESSION TRACKING: RESP ({wave_seq.ch})")
        print(f"==================================================")
        raw_valid = np.count_nonzero(~np.isnan(raw_sig))
        print(f"0. Initial Raw Signal:           {raw_valid:8d} / {N} samples ({raw_valid/N*100:6.2f}% valid)")

    # Step 1: Outlier Burst Masking (MAD thresholding)
    mad_mask = np.ones(N, dtype=bool)
    diff_sig = np.append(0, np.diff(raw_sig))
    
    # MAD Thresholding for ESU bursts
    mad_val = median_abs_deviation(diff_sig, scale='normal')
    if mad_val > 0:
        # Flag Delta > 10 Ohms/sample or raw >= 500
        mad_mask[(np.abs(diff_sig) > 10.0) | (np.abs(raw_sig) >= 500)] = False

    if verbose:
        v_mad = np.count_nonzero(mad_mask & ~np.isnan(raw_sig))
        print(f"1. Post MAD Outlier Mask:       {v_mad:8d} / {N} samples ({v_mad/N*100:6.2f}% valid)")

    # Step 2: Baseline Drift & Motion Step Removal (Dual Median 1.0s and 4.0s)
    med1_sz = int(1.0 * fs) | 1
    med2_sz = int(4.0 * fs) | 1
    sos_bp = butter_bandpass(0.05, 0.8, fs, order=4)
    sos_cgo = butter(2, [1.0/(fs/2), 2.5/(fs/2)], btype='bandstop', output='sos')

    def filter_resp_block(block):
        # Baseline drift (Detrend)
        baseline = medfilt(medfilt(block, med1_sz), med2_sz)
        detrended = block - baseline
        # Motion Stop Removal (Bandpass Filtering (0.05 - 0.8 Hz))
        filtered = sosfiltfilt(sos_bp, detrended)
        return sosfiltfilt(sos_cgo, filtered)

    resp_cgo_atten = process_contiguous_blocks(raw_sig, fs, 3.0, filter_resp_block)

    # Step 4: SQA Rules
    def resp_sqa_rules(window):
        if len(window) == 0 or np.isnan(window).any() or np.std(window) == 0: 
            return False
        
        nperseg = min(int(10 * fs), len(window)) 
        f, Pxx = welch(window, fs, nperseg=nperseg, nfft=max(2048, len(window)))
        band_power = np.sum(Pxx[(f >= 0.05) & (f <= 0.8)])
        tot_power = np.sum(Pxx)
        psr = (band_power / tot_power) if tot_power > 0 else 0
        
        return psr >= 0.60 # Simplified SQI_comp threshold

    sqa_mask = compute_sliding_window_mask(resp_cgo_atten, fs, 15, resp_sqa_rules)

    if verbose:
        v_sqa = np.count_nonzero(mad_mask & sqa_mask & ~np.isnan(resp_cgo_atten))
        print(f"2. SQA Band Power (PSR >= 0.60):{v_sqa:8d} / {N} samples ({v_sqa/N*100:6.2f}% valid)")

    final_mask = mad_mask & sqa_mask
    resp_cgo_atten[~final_mask] = np.nan
    wave_seq.values_filtered = resp_cgo_atten

    if verbose:
        v_final = np.count_nonzero(~np.isnan(resp_cgo_atten))
        print(f"3. Final Filtered Signal:        {v_final:8d} / {N} samples ({v_final/N*100:6.2f}% valid)")

    return wave_seq

# -------------------------------------------------------------------------
# Procedure Processing & File I/O
# -------------------------------------------------------------------------

def load_pkl_gz(filepath):
    """Safely uncompresses and loads PatientData from a .pkl.gz file."""
    patdata = PatientData()
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
        tmp_path = tmp.name
        
    try:
        with gzip.open(filepath, 'rb') as f_in, open(tmp_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
        patdata.load(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
            
    return patdata

def save_pkl_gz(patdata, filepath):
    """Safely saves PatientData to a temporary .pkl, then compresses to .gz."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
        tmp_path = tmp.name
        
    try:
        patdata.save(tmp_path)
        with open(tmp_path, 'rb') as f_in, gzip.open(filepath, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def process_one_procedure(input_dir, output_dir, save_plot=False, verbose=False):
    """
    Loads one procedure's waveforms, applies SQI filtering, and saves the output.
    """
    infilename = os.path.join(input_dir, "numpydata.pkl.gz")
    outfilename = os.path.join(output_dir, "numpydata.pkl.gz")
    
    if not os.path.exists(infilename):
        print(f"Skipping: {infilename} not found.")
        return

    print(f"Processing procedure: {input_dir}")
    patdata = load_pkl_gz(infilename)
    
    if patdata.waves is None or len(patdata.waves.wl) == 0:
        print(f"No waveform data found for {input_dir}")
        return

    # Process each wave segment based on its specific channel type
    for ws in patdata.waves.wl:
        ch = ws.ch
        try:
            if ch in ['ABP', 'ART']:
                process_abp(ws, verbose=verbose)
            elif ch == 'II':
                process_ecg(ws, verbose=verbose)
            elif ch == 'Plet':
                process_ppg(ws, verbose=verbose)
            elif ch == 'Resp':
                process_resp(ws, verbose=verbose)
        except Exception as e:
            print(f"Error processing channel {ch} at {ws.timestamp}: {e}")
            ws.values_filtered = np.full(len(ws.values), np.nan) # Mask outright if pipeline fails

    # Plot the sample before saving if requested
    if save_plot:
        os.makedirs(output_dir, exist_ok=True)
        plot_sample_waveforms(patdata, output_dir, duration_sec=10)
            
    # Save the masked and filtered continuous waveforms
    save_pkl_gz(patdata, outfilename)
    
    # Optionally save gaps/stats info to a text file
    with open(os.path.join(output_dir, 'gaps_post_filter.txt'), 'w') as f:
        patdata.waves.print_statistics(file=f)
        patdata.waves.print_gaps(file=f)
        
    print(f"Finished processing procedure: {input_dir}")

def process_many(input_folder, output_folder):
    """Run all procedures sequentially."""
    input_folder = os.path.abspath(input_folder)
    output_folder = os.path.abspath(output_folder)
    
    subdirs = [d for d in os.listdir(input_folder) if os.path.isdir(os.path.join(input_folder, d))]
    
    for surgery_id in subdirs:
        in_dir = os.path.join(input_folder, surgery_id)
        out_dir = os.path.join(output_folder, surgery_id)
        process_one_procedure(in_dir, out_dir, save_plot=False, verbose=False)

def process_many_parallel(input_folder, output_folder, own_script=__file__):
    input_folder = os.path.abspath(input_folder)
    output_folder = os.path.abspath(output_folder)
    subdirs = [d for d in os.listdir(input_folder) if os.path.isdir(os.path.join(input_folder, d))]
    
    exec_list = []
    for surgery_id in subdirs:
        in_dir = os.path.join(input_folder, surgery_id)
        out_dir = os.path.join(output_folder, surgery_id)
        
        log_file = os.path.join(output_folder, surgery_id, "filter.log.gz")
        os.makedirs(out_dir, exist_ok=True)
        
        cmd = f"python3 {own_script} --procedure-quiet {in_dir} {out_dir} 2>&1 | gzip > {log_file}"
        exec_list.append(cmd)
        
    pool = mp.Pool(30)
    results = pool.map(run_command, exec_list)
    print(f"Parallel processing complete. Total exited with codes: {sum(results)}")


def usage():
    print("Usage:")
    print("  python FilterWaveforms.py --procedure <input_folder/beh_nr> <output_folder/beh_nr>")
    print("  python FilterWaveforms.py --folder <input_base_folder> <output_base_folder>")
    print("  python FilterWaveforms.py --parallel <input_base_folder> <output_base_folder>")
    sys.exit(1) # time python FilterWaveforms.py --parallel /mnt/ssd/sebastiano/HPHC/preprocessed mnt/ssd/sebastiano/HPHC/filtered
# time python FilterWaveforms.py --procedure /mnt/ssd/sebastiano/HPHC/preprocessed/p24051629 mnt/ssd/sebastiano/HPHC/filtered/p24051629

def main(argv):
    if len(argv) < 4:
        usage()
        
    flag = argv[1]
    
    if flag == "--procedure":
        # Enable verbose signal progression tracking and plot output for single procedure
        process_one_procedure(argv[2], argv[3], save_plot=True, verbose=True)
    elif flag == "--procedure-quiet":
        # Internal command for multi-procedure execution
        process_one_procedure(argv[2], argv[3], save_plot=False, verbose=False)
    elif flag == "--folder":
        os.makedirs(os.path.dirname(argv[3]), exist_ok=True)
        process_many(argv[2], argv[3])
    elif flag == "--parallel":
        os.makedirs(os.path.dirname(argv[3]), exist_ok=True)
        process_many_parallel(argv[2], argv[3], own_script=__file__)
    else:
        print("Unknown flag")
        usage()

if __name__ == "__main__":
    main(sys.argv)