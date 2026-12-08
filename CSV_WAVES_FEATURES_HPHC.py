"""
CSV_WAVES_FEATURES_HPHC.py

Analyzes preprocessed and cleaned waveform data (ART, ECG II, PPG, Respiration) 
and numerical time-series to extract advanced hemodynamic, autonomic, and respiratory features. 
Utilizes lightweight SciPy signal processing for HRV and ectopic beat density.
Outputs a comprehensive CSV feature matrix for machine learning/statistical modeling.
"""

import sys, os
import argparse
import pprint

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import tempfile
import gzip
import shutil
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import label
import warnings
import multiprocessing as mp

# Suppress runtime warnings for expected empty slices or all-NaN arrays
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Assuming PatientData and WaveList are available in your environment path
#from Wave_v2 import PatientData
#from Preprocess_Karolinska import load_csv_karolinska, get_patient_df


class MultiChannelFeatureExtractor:
    """Class to store and organize the extracted multi-channel patient features."""
    def __init__(self):
        self.feature_list = []

    def add_patient_features(self, feat_dict: dict):
        self.feature_list.append(feat_dict)
        
    def export_to_csv(self, filename: str):
        df = pd.DataFrame(self.feature_list)
        df.to_csv(filename, index=False)
        print(f"Exported feature matrix to {filename} ({len(df)} records).")

def unwrap_process_patient(args):
    """Helper function to unpack arguments for multiprocessing."""
    return process_patient(*args)


# =============================================================================
# FEATURE EXTRACTION FUNCTIONS
# =============================================================================

def clean_numerics_df(num_df):
    """
    Replaces non-physiological extremes and line-flush artifacts 
    with NaN prior to resampling or feature aggregation.
    """
    df = num_df.copy()
    
    # Define physiological plausible bounds
    bounds = {
        'SpO2': (50, 100),
        'HF': (25, 220),
        'Puls (ART)': (25, 220),
        'ARTm': (20, 200),
        'ARTs': (30, 250),
        'ARTd': (15, 150),
        'NBPm': (20, 200),
        'NBPs': (30, 250),
        'NBPd': (15, 150),
        'etCO2': (5, 80),
        'RF': (3, 60),
        'PPV': (0, 50),
        'Temp': (30, 43),
        'Tblås': (30, 43)
    }
    
    # 1. Apply Hard Bounds (Set out-of-range values to NaN)
    for col, (low, high) in bounds.items():
        if col in df.columns:
            s = pd.to_numeric(df[col], errors='coerce')
            df[col] = s.mask((s < low) | (s > high))

    # 2. Flush Artifact Masking for Arterial Blood Pressure
    # Line flushes cause sudden spikes in MAP where difference from rolling median is extreme
    if 'ARTm' in df.columns:
        art = df['ARTm']
        rolling_med = art.rolling(window=5, center=True, min_periods=1).median()
        # If a single point deviates by > 35 mmHg from the local median, mask it
        flush_mask = (art - rolling_med).abs() > 35
        df.loc[flush_mask, 'ARTm'] = np.nan

    return df

def extract_numerics_features(num_df, total_surgery_minutes):
    """
    Aggregates irregular numerical time-series into static descriptive features.
    Includes resampling to a 1-minute grid to handle inconsistent sampling frequencies
    and extracts high-yield clinical features (PPV, ectopic burden, NBP/ART discrepancy).
    """
    res = {}
    if num_df is None or num_df.empty:
        return res

    print(f"DEBUG: Numerics columns found: {list(num_df.columns)}")

    num_df = clean_numerics_df(num_df)
    print(f"DEBUG: Numerics columns after cleaning: {list(num_df.columns)}")
    
    # PRE-PROCESSING: Time Alignment
    # Convert Date and Time to a datetime index and resample to 1-minute intervals.
    # This standardizes the inconsistent sampling so each row represents exactly 1 minute.
    if 'Date' in num_df.columns and 'Time' in num_df.columns:
        try:
            datetime_str = num_df['Date'].astype(str) + ' ' + num_df['Time'].astype(str)
            num_df['datetime'] = pd.to_datetime(datetime_str, errors='coerce')
            num_df = num_df.dropna(subset=['datetime']).set_index('datetime')
            
            # Resample to 1-minute intervals using the mean for continuous values
            num_df_1min = num_df.resample('1min').mean()
        except Exception:
            num_df_1min = num_df # Fallback if parsing fails
    else:
        num_df_1min = num_df
        
    # SPO2 FEATURES (Hypoxemia)
    if 'SpO2' in num_df_1min.columns:
        spo2_clean = pd.to_numeric(num_df_1min['SpO2'], errors='coerce').dropna()
        if not spo2_clean.empty:
            res['SpO2_min'] = round(spo2_clean.min(), 1)
            res['SpO2_mean'] = round(spo2_clean.mean(), 1)
            
            # Since data is 1-minute resampled, the length of the filtered array equals minutes
            spo2_under_90 = spo2_clean[spo2_clean < 90]
            res['SpO2_under_90_dur'] = len(spo2_under_90)
            
            # AUT = sum of (90 - SpO2) for all minutes spent under 90%
            res['AUT_SpO2_90'] = round((90 - spo2_under_90).sum(), 3)

    # HEMODYNAMIC & FLUID RESPONSIVENESS (PPV)
    if 'PPV' in num_df_1min.columns:
        ppv_clean = pd.to_numeric(num_df_1min['PPV'], errors='coerce').dropna()
        if not ppv_clean.empty:
            res['PPV_mean'] = round(ppv_clean.mean(), 2)
            # Duration (in minutes) where PPV > 13% (indicates fluid responsiveness/hypovolemia)
            res['PPV_over_13_dur'] = len(ppv_clean[ppv_clean > 13])

    # CARDIAC STRESS / ECTOPIC BURDEN
    # Note: We use the raw num_df for count summations to avoid averaging out events
    if 'Antal VES' in num_df.columns:  
        ves_clean = pd.to_numeric(num_df['Antal VES'], errors='coerce').dropna()
        if not ves_clean.empty:
            # Assuming absolute cumulative or episodic counts; normalizing by surgery length
            res['VES_total_burden'] = round(ves_clean.sum() / total_surgery_minutes, 3) if total_surgery_minutes > 0 else np.nan

    if 'Procent oregelbunden hjärtrytm' in num_df_1min.columns:
        irreg_clean = pd.to_numeric(num_df_1min['Procent oregelbunden hjärtrytm'], errors='coerce').dropna()
        if not irreg_clean.empty:
            res['Irreg_rhythm_fraction'] = round(irreg_clean.mean(), 2)

    # BLOOD PRESSURE DISCREPANCY (Vasoconstriction indicator)
    if 'NBPm' in num_df_1min.columns and 'ARTm' in num_df_1min.columns:
        # Forward fill NBPm for up to 5 minutes to bridge the gap between cuff inflations
        nbp_m = pd.to_numeric(num_df_1min['NBPm'], errors='coerce').ffill(limit=5) # '.ffill(limit=5)'
        art_m = pd.to_numeric(num_df_1min['ARTm'], errors='coerce')
        
        # Calculate mean absolute difference where both exist
        valid_idx = nbp_m.notna() & art_m.notna()
        if valid_idx.any():
            diff = (nbp_m[valid_idx] - art_m[valid_idx]).abs()
            res['NBP_ART_discrepancy_mean'] = round(diff.mean(), 2)

    # RESPIRATORY RATE
    if 'RF' in num_df_1min.columns:
        rf_clean = pd.to_numeric(num_df_1min['RF'], errors='coerce').dropna()
        if not rf_clean.empty:
            res['RF_mean'] = round(rf_clean.mean(), 2)
            # Tachypnea (>20) and Bradypnea (<8) duration in minutes
            res['tachypnea_dur_num'] = len(rf_clean[rf_clean > 20])
            res['bradypnea_dur_num'] = len(rf_clean[rf_clean < 8])

    # NEUROMUSCULAR BLOCKADE (Depth of anesthesia)
    if 'TOFrat' in num_df_1min.columns:
        tof_clean = pd.to_numeric(num_df_1min['TOFrat'], errors='coerce').dropna()
        if not tof_clean.empty:
            res['TOF_ratio_mean'] = round(tof_clean.mean(), 2)

    # STANDARD AGGREGATIONS: NBPm, HF, Temp, and etCO2
    target_cols = ['NBPm', 'HF'] 
    for col in target_cols:
        if col in num_df_1min.columns:
            col_clean = pd.to_numeric(num_df_1min[col], errors='coerce').dropna()
            if not col_clean.empty:
                res[f'{col}_mean'] = round(col_clean.mean(), 2)
                res[f'{col}_min'] = round(col_clean.min(), 2)
                res[f'{col}_max'] = round(col_clean.max(), 2)
                mean_val = col_clean.mean()
                res[f'{col}_CV'] = round(col_clean.std() / mean_val, 4) if mean_val != 0 else np.nan

    return res

def extract_art_features(art_sig, fs, total_surgery_minutes):
    """Extracts Hemodynamic instability and IOH metrics from ART waveform."""
    if len(art_sig) < int(2.0 * fs):
        return {}
    
    # Estimate MAP using a 2-second moving average if a native MAP channel isn't supplied
    window = int(2.0 * fs)
    map_sig = pd.Series(art_sig).rolling(window=window, min_periods=1).mean().values
    
    res = {}
    for thr in [65, 55]:
        diff = thr - map_sig
        hypo_mask = (diff > 0) & ~np.isnan(diff)
        
        # AUT and TWA
        aut = np.sum(diff[hypo_mask]) / (fs * 60.0)
        res[f'AUT_{thr}'] = round(aut, 3)
        res[f'TWA_{thr}'] = round(aut / total_surgery_minutes, 3) if total_surgery_minutes > 0 else 0
        
        # Duration & Fraction
        hypo_dur = np.sum(hypo_mask) / (fs * 60.0)
        res[f'hypo_dur_{thr}'] = round(hypo_dur, 3)
        res[f'hypo_fraction_{thr}'] = round((hypo_dur / total_surgery_minutes) * 100.0, 3) if total_surgery_minutes > 0 else 0
        
        # Contiguous Events (>= 1 minute)
        labeled_array, num_features = label(hypo_mask)
        event_durations = [np.sum(labeled_array == i) / (fs * 60.0) for i in range(1, num_features + 1)]
        valid_events = [d for d in event_durations if d >= 1.0]
        
        res[f'num_hypo_events_{thr}'] = len(valid_events)
        res[f'len_hypo_event_avg_{thr}'] = round(np.mean(valid_events), 3) if valid_events else 0.0

    res['MAP_min'] = round(np.nanmin(map_sig), 2) if not np.isnan(map_sig).all() else np.nan
    res['MAP_p5'] = round(np.nanpercentile(map_sig, 5), 2) if not np.isnan(map_sig).all() else np.nan
    
    mean_map = np.nanmean(map_sig)
    res['MAP_CV'] = round(np.nanstd(map_sig) / mean_map, 4) if mean_map and mean_map != 0 else np.nan
    
    return res


def extract_ecg_features(ecg_sig, fs, total_surgery_minutes):
    """
    Extracts Arrhythmia, extreme HR, HRV (Time-Domain), and ectopic beat density 
    from ECG Lead II using lightweight SciPy signal processing.
    """
    res = {}
    
    # Find R-peaks (distance adjusted for biological HR max limits)
    peaks, _ = find_peaks(ecg_sig, distance=int(0.3 * fs), prominence=0.3)
    if len(peaks) < 2:
        return res
    
    rr_intervals = np.diff(peaks) / fs  # in seconds
    hr = 60.0 / rr_intervals
    
    # 1. Heart Rate & Tachy/Brady Durations
    tachy_mask = hr > 100
    brady_mask = hr < 50
    
    tachy_dur = np.sum(rr_intervals[tachy_mask]) / 60.0
    brady_dur = np.sum(rr_intervals[brady_mask]) / 60.0
    
    res['tachy_dur'] = round(tachy_dur, 3)
    res['brady_dur'] = round(brady_dur, 3)
    res['TWA_tachy'] = round(tachy_dur / total_surgery_minutes, 3) if total_surgery_minutes > 0 else 0
    res['TWA_brady'] = round(brady_dur / total_surgery_minutes, 3) if total_surgery_minutes > 0 else 0
    
    # 2. Time-Domain HRV Metrics (SDNN, RMSSD, pNN50)
    rr_ms = rr_intervals * 1000
    diff_rr = np.diff(rr_ms)
    
    res['SDNN'] = round(np.nanstd(rr_ms), 3)
    res['RMSSD'] = round(np.sqrt(np.nanmean(diff_rr**2)), 3) if len(diff_rr) > 0 else np.nan
    res['pNN50'] = round((np.sum(np.abs(diff_rr) > 50) / len(diff_rr)) * 100.0, 3) if len(diff_rr) > 0 else 0.0
    
    # 3. Ectopic Beat Density Estimation (Premature beats relative to local median)
    median_rr = np.median(rr_intervals)
    premature_beats = np.sum(rr_intervals < 0.8 * median_rr)
    total_beats = len(peaks)
    res['ectopic_density'] = round((premature_beats / total_beats) * 1000.0, 3)  # Per 1,000 beats
    
    return res


def extract_ppg_features(ppg_sig, fs):
    """Extracts Vasomotor dynamics from PPG signals."""
    if len(ppg_sig) < int(2.0 * fs):
        return {}

    # Extract AC (amplitude envelope) and DC (rolling mean) for Perfusion Index
    window = int(2.0 * fs)
    dc_sig = pd.Series(ppg_sig).rolling(window=window, min_periods=1).mean().values
    ac_sig = pd.Series(ppg_sig).rolling(window=window, min_periods=1).max().values - \
             pd.Series(ppg_sig).rolling(window=window, min_periods=1).min().values
    
    with np.errstate(divide='ignore', invalid='ignore'):
        pi_sig = (ac_sig / dc_sig) * 100.0
    
    pi_sig = pi_sig[np.isfinite(pi_sig)]
    ac_sig_clean = ac_sig[np.isfinite(ac_sig)]
    
    res = {}
    if len(pi_sig) > 0:
        res['PI_mean'] = round(np.mean(pi_sig), 3)
        res['PI_min'] = round(np.min(pi_sig), 3)
        res['PI_CV'] = round(np.std(pi_sig) / np.mean(pi_sig), 4) if np.mean(pi_sig) != 0 else np.nan
    
    if len(ac_sig_clean) > 0:
        res['PWAV'] = round(np.std(ac_sig_clean) / np.mean(ac_sig_clean), 4) if np.mean(ac_sig_clean) != 0 else np.nan

    # SpO2 logic moved entirely to extract_numerics_features
    return res


def extract_resp_features(resp_sig, fs):
    """Extracts Breathing complexity and instability from Impedance Respiration."""
    # Prominence lowered to 0.05 and distance reduced to capture subtle/fast impedance changes
    peaks, _ = find_peaks(resp_sig, distance=int(1.0 * fs), prominence=0.05)
    if len(peaks) < 2:
        return {}
        
    ibi_sec = np.diff(peaks) / fs
    rr = 60.0 / ibi_sec # Breaths per minute
    
    tachypnea_mask = rr > 20
    bradypnea_mask = rr < 8
    
    tachypnea_dur = np.sum(ibi_sec[tachypnea_mask]) / 60.0
    bradypnea_dur = np.sum(ibi_sec[bradypnea_mask]) / 60.0
    
    # Apnea: Search for Inter-Breath Intervals strictly > 10 seconds
    apnea_events = np.sum(ibi_sec > 10.0)
    
    res = {
        'tachypnea_dur': round(tachypnea_dur, 3),
        'bradypnea_dur': round(bradypnea_dur, 3),
        'apnea_count': apnea_events,
    }
    
    mean_ibi = np.mean(ibi_sec)
    res['RR_CV'] = round(np.std(ibi_sec) / mean_ibi, 4) if mean_ibi != 0 else np.nan
    
    return res


# =============================================================================
# FILE I/O & PIPELINE INTEGRATION
# =============================================================================

def load_pkl_gz(filepath):
    """Safely uncompresses and loads PatientData."""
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


def process_patient(pat_id, input_folder, K_df, numerics_base_dir):
    """Loads a patient file, numerical arrays, routes to extractors, and merges results."""
    pat_dir = os.path.join(input_folder, pat_id)
    filename_pkl = os.path.join(pat_dir, "numpydata.pkl")
    filename_gz = os.path.join(pat_dir, "numpydata.pkl.gz")
    
    # 1. Load Waveform Data
    if os.path.exists(filename_gz):
        pat = load_pkl_gz(filename_gz)
    elif os.path.exists(filename_pkl):
        pat = PatientData()
        pat.load(filename_pkl)
    else:
        print(f"Skipping {pat_id}: No waveform file found.")
        return

    pat_s_exist = get_patient_df(K_df, pat_id)
    pat_exist = pat_s_exist['beh_nr']
    
    if not pat_exist:
        return
        
    print(f"Extracting multi-channel features for {pat_id}")
    pat.waves.slice(pat_s_exist['timestamp_kir_start'], pat_s_exist['timestamp_kir_stop'])
    
    # Calculate global clean duration in minutes
    clean_dur_sec = int(pat.waves.size() * pat.waves.samplePeriod / 1000)
    total_surgery_minutes = clean_dur_sec / 60.0

    # 2. Identify and Load Numerics Data
    # Filter clinical dataframe for all rows matching this patient
    patient_rows = K_df[K_df['beh_nr'] == pat_id]
    
    num_dfs = []
    for _, row in patient_rows.iterrows():
        study_id = row.get('StudyId')
        art_trace_id = row.get('artTraceId')
        
        # Ensure both IDs exist before trying to build a path
        if pd.notna(study_id) and pd.notna(art_trace_id):
            # Construct the absolute path based on your directory structure
            num_path = os.path.join(numerics_base_dir, str(study_id), f"{art_trace_id}.numerics.csv.gz")
            
            if os.path.exists(num_path):
                try:
                    compression = 'gzip' if num_path.endswith('.gz') else 'infer'
                    df_frag = pd.read_csv(num_path, compression=compression, low_memory=False, sep=';')
                    num_dfs.append(df_frag)
                    print(f"DEBUG: Loaded numerics fragment for {pat_id}: {num_path}")
                except Exception as e:
                    print(f"Failed to load numerics fragment {num_path} for {pat_id}: {e}")
            else:
                print(f"DEBUG: Numerics file not found at expected path: {num_path}")

    # Concatenate all fragments together if any were found
    num_df = None
    if num_dfs:
        num_df = pd.concat(num_dfs, ignore_index=True)
        # Drop any potential overlapping duplicates from fragmentation
        num_df = num_df.drop_duplicates()

    # 3. Aggregate Waveform Channels
    signals = {'ART': [], 'II': [], 'Plet': [], 'Resp': []}
    fs_rates = {'ART': 125, 'II': 500, 'Plet': 125, 'Resp': 62} 
    
    for ws in pat.waves.wl:
        # Prioritize the filtered waveforms from FilterWaveforms.py, fallback to raw
        sig = ws.values_filtered if ws.values_filtered is not None else ws.real_values()
        
        ch = ws.ch
        if ch == 'ART': ch = 'ART'
        elif ch == 'Plet': ch = 'Plet'
        elif ch == 'II': ch = 'II'
        elif ch == 'Resp': ch = 'Resp'
        
        if ch in signals:
            signals[ch].extend(sig)
            fs_rates[ch] = int(1000 / ws.samplePeriod)

    # Initialize row with clinical data
    pat_features = {
        "beh_nr": pat_exist,
        "clean_dur_mins": round(total_surgery_minutes, 2)
    }

    # Process ART
    if len(signals['ART']) > 0:
        pat_features.update(extract_art_features(np.array(signals['ART']), fs_rates['ART'], total_surgery_minutes))
    
    # Process ECG
    if len(signals['II']) > 0:
        pat_features.update(extract_ecg_features(np.array(signals['II']), fs_rates['II'], total_surgery_minutes))
        
    # Process PPG
    if len(signals['Plet']) > 0:
        pat_features.update(extract_ppg_features(np.array(signals['Plet']), fs_rates['Plet']))
        
    # Process Respiration
    if len(signals['Resp']) > 0:
        pat_features.update(extract_resp_features(np.array(signals['Resp']), fs_rates['Resp']))
        
    # 5. Extract Numerics Features and Merge
    if num_df is not None:
        pat_features.update(extract_numerics_features(num_df, total_surgery_minutes))
        
    return pat_features


def main():
    parser = argparse.ArgumentParser(description="Extract features from waveform data.")
    
    # Add optional flag for a single procedure
    parser.add_argument('--procedure', type=str, help="Specific procedure/patient ID to process.")
    
    # Define standard required positional arguments
    parser.add_argument('data_folder', type=str, help="Folder containing patient data")
    parser.add_argument('clinical_info', type=str, help="CSV file containing clinical info")
    
    # Make output_csv optional since it isn't required when running a single procedure
    parser.add_argument('output_csv', type=str, nargs='?', help="Output CSV file (required if --procedure is not used)")

    args = parser.parse_args()

    input_folder = args.data_folder
    clinical_csv = args.clinical_info

    csv_dir = os.path.dirname(clinical_csv)
    numerics_base_dir = csv_dir.replace('_meta', '')

    K_df = load_csv_karolinska(clinical_csv)

    if args.procedure:
        # Single Procedure Mode
        pat_id = args.procedure
        print(f"Running single procedure extraction for: {pat_id}")
        
        pat_features = process_patient(pat_id, input_folder, K_df, numerics_base_dir)
        
        if pat_features:
            print("\n--- Extracted Features ---")
            pprint.pprint(pat_features)
        else:
            print(f"No features extracted for procedure {pat_id}. Check if data exists and is valid.")
    else:
        # Batch Mode
        if not args.output_csv:
            parser.error("The following argument is required: output_csv (unless --procedure is specified)")
            
        output_csv = args.output_csv
        extractor = MultiChannelFeatureExtractor()

        # 1. Build a list of arguments for each patient
        tasks = []
        for pat_id in os.listdir(input_folder):
            if os.path.isdir(os.path.join(input_folder, pat_id)):
                tasks.append((pat_id, input_folder, K_df, numerics_base_dir))

        # 2. Run the tasks in parallel
        print(f"Starting parallel extraction on {len(tasks)} patients...")
        with mp.Pool(30) as pool:
            results = pool.map(unwrap_process_patient, tasks)

        # 3. Add all non-empty results to the extractor sequentially
        for pat_features in results:
            if pat_features:  
                extractor.add_patient_features(pat_features)

        # 4. Export the single combined CSV
        extractor.export_to_csv(output_csv)


if __name__ == "__main__":
    main()