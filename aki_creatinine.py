"""MOVER serum-creatinine-only AKI/AKD classification.

One distinct LOG_ID represents one surgical admission. Both modes retain
original cohort, baseline, eligibility and staging rules. Only the absolute
SCr assessment timestamps differ; the rolling reference is unchanged.
"""

from collections import deque
from pathlib import Path
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import yaml
from config import (
    YAML_FEATURES,
    PARQUET_M_COHORT_POSTOP_ROLLING_48H,
    PARQUET_M_COHORT_IN_OP_FIXED_48H,
    PARQUET_HPHC_COHORT_POSTOP_ROLLING_48H,
    PARQUET_HPHC_COHORT_IN_OP_FIXED_48H,
)


OUTCOME_COLUMNS = [
    'po_aki_ratio', 'po_aki_ratio_time', 'po_aki_delta', 'po_aki_delta_time',
    'po_aki', 'po_aki_time', 'spo_aki', 'spo_aki_time', 'po_akd',
    'po_akd_time', 'denovo_akd', 'denovo_akd_time', 'kdigo_stage1',
    'kdigo_stage1_time', 'kdigo_stage2', 'kdigo_stage2_time',
    'kdigo_stage3', 'kdigo_stage3_time', 'max_kdigo_stage',
    'po_aki_eligible', 'po_akd_eligible', 'baseline_creatinine',
    'baseline_time', 'baseline_source', 'n_postop_7d', 'n_postop_8_30d',
]
TIME_COLUMNS = [c for c in OUTCOME_COLUMNS if c.endswith('_time')]
FLAG_COLUMNS = [
    'po_aki_ratio', 'po_aki_delta', 'po_aki', 'spo_aki', 'po_akd',
    'denovo_akd', 'kdigo_stage1', 'kdigo_stage2', 'kdigo_stage3',
]


def _parse_datetime(values):
    # MOVER CSV uses MM/DD/YY H:MM; already converted datetimes are accepted.
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    return pd.to_datetime(values, format='mixed', errors='coerce')


def _first_time(frame, mask):
    valid = frame.loc[mask, 'collection_datetime']
    return valid.min() if len(valid) else pd.NaT


def _prepare_creatinine_labs(df_labs):
    """Validate and clean MOVER serum creatinine without altering source labs.

    Accept original CSV headings (spaces) or already normalized headings.
    Matches SQL's 0–50 mg/dL range while treating mg/dL and MG/DL alike.
    """
    with open(YAML_FEATURES, "r") as f:
        features = yaml.safe_load(f)

    crea_feat = next(
        feat for feat in features['laboratory']
        if feat['name'] == 'creatinine'
    )

    crea_unit = crea_feat['unit']
    crea_min, crea_max = crea_feat['norm_range']

    required = {'MRN', 'LAB_NAME', 'OBSERVATION_VALUE',
                'MEASUREMENT_UNITS', 'COLLECTION_DATETIME'}
    normalized = {col: str(col).strip().upper().replace(' ', '_')
                  for col in df_labs.columns}
    missing = required - set(normalized.values())
    if missing:
        raise ValueError(f'df_labs missing columns: {sorted(missing)}')

    # Filter the large full-laboratory DataFrame before creating copies.
    name_col = next(col for col, norm in normalized.items() if norm == 'LAB_NAME')
    selected = df_labs[name_col].astype('string').str.strip().eq('Creatinine').fillna(False)
    crea = df_labs.loc[selected, [col for col, norm in normalized.items()
                                   if norm in required]].copy()
    crea.rename(columns=normalized, inplace=True)

#    units_ok = (crea['MEASUREMENT_UNITS'].astype('string')
#                .str.strip().str.lower().eq('mg/dl').fillna(False))

    units_ok = (crea['MEASUREMENT_UNITS'].astype('string')
                .str.strip().str.lower().eq(crea_unit.lower()).fillna(False))
    
    values = pd.to_numeric(crea['OBSERVATION_VALUE'], errors='coerce')
    dates = _parse_datetime(crea['COLLECTION_DATETIME'])
#    valid_value = values.between(0, 50).fillna(False)
    valid_value = values.between(crea_min, crea_max).fillna(False)
    valid_date = dates.notna()
    valid_patient = crea['MRN'].notna()
    keep = units_ok & valid_value & valid_date & valid_patient

    validation = {
        'total_lab_records': len(df_labs),
        'creatinine_records': len(crea),
        'creatinine_patients': crea['MRN'].nunique(),
#        'non_mg_dl_unit': int((~units_ok).sum()),
        'non_standard_unit': int((~units_ok).sum()),
        'missing_or_invalid_value': int(values.isna().sum()),
#        'outside_0_50_mg_dl': int((values.notna() & ~valid_value).sum()),
        'outside_norm_range': int((values.notna() & ~valid_value).sum()),
        'missing_or_invalid_timestamp': int((~valid_date).sum()),
        'missing_mrn': int((~valid_patient).sum()),
        'valid_creatinine_records': int(keep.sum()),
        'valid_creatinine_patients': crea.loc[keep, 'MRN'].nunique(),
    }
    cleaned = pd.DataFrame({
        'MRN': crea.loc[keep, 'MRN'],
        'collection_datetime': dates.loc[keep],
        'creatinine': values.loc[keep].astype('float64'),
    }).reset_index(drop=True)
    return cleaned, validation


def _prepare_surgical_cohort(df_formatted):
    """Validate surgical IDs and OR timestamps."""
    patient_cols = ['MRN', 'LOG_ID', 'IN_OR_DTTM', 'OUT_OR_DTTM']
    missing = set(patient_cols) - set(df_formatted.columns)
    if missing:
        raise ValueError(f'df_formatted missing columns: {sorted(missing)}')

    # Keep all original surgical records. Validate repeated admissions.
    surgeries = df_formatted[patient_cols].copy()
    for col in ('IN_OR_DTTM', 'OUT_OR_DTTM'):
        surgeries[col] = _parse_datetime(surgeries[col])
    conflicts = (surgeries.groupby('LOG_ID', dropna=False)[
        ['MRN', 'IN_OR_DTTM', 'OUT_OR_DTTM']].nunique(dropna=False) > 1).any(axis=1)
    if conflicts.any():
        raise ValueError(f'Conflicting records for LOG_ID: {conflicts[conflicts].index[:5].tolist()}')
    surgeries = surgeries.drop_duplicates('LOG_ID').copy()
    if surgeries['LOG_ID'].isna().any() or surgeries['MRN'].isna().any():
        raise ValueError('MRN and LOG_ID must not be missing')
    if not ((surgeries['OUT_OR_DTTM'] > surgeries['IN_OR_DTTM']).all()):
        raise ValueError('Surgical cohort must have valid OR entry/exit times')
    return surgeries


def _compute_absolute_scr(d, day7, in_or, base_time, base_value, source,
                          absolute_scr_mode):
    """Return the first qualifying absolute SCr rise, or NaT.

    Fixed mode restricts candidate timestamps, not the reference algorithm.
    """
    forty_eight_hours = pd.Timedelta(hours=48)
    if absolute_scr_mode == 'postop_rolling_48h':
        absolute_scr_window = day7
    elif absolute_scr_mode == 'in_op_fixed_48h':
        absolute_scr_window = d.loc[d['collection_datetime'].between(
            in_or, in_or + forty_eight_hours)]
    else:
        raise ValueError(f'Invalid absolute_scr_mode: {absolute_scr_mode}')

    # SQL timeline: synthetic baseline at OR entry for PREOP,
    # otherwise at actual first postop measurement; then all dynamic rows.
    synthetic_time = in_or if source == 'PREOP' else base_time
    hist = [(synthetic_time, base_value)]
    hist.extend(zip(d['collection_datetime'].tolist(), d['creatinine'].tolist()))
    hist.sort(key=lambda z: z[0])
    # Sliding 48h minimum, excluding current-time measurements.
    dq = deque()
    cursor = 0
    delta_times = []
    # Iterate by unique assessment timestamps for strictly earlier semantics.
    for t, candidate in absolute_scr_window.groupby('collection_datetime', sort=True):
        while cursor < len(hist) and hist[cursor][0] < t:
            ht, hv = hist[cursor]
            while dq and dq[-1][1] >= hv:
                dq.pop()
            dq.append((ht, hv))
            cursor += 1
        cutoff = t - forty_eight_hours
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        if dq and (candidate['creatinine'] - dq[0][1] >= 0.3).any():
            delta_times.append(t)
    return min(delta_times, default=pd.NaT)


def _compute_surgery_aki(surgery, by_patient, absolute_scr_mode):
    """Classify one surgery and return its outcome and intermediate records."""
    thirty_days = pd.Timedelta(days=30)
    seven_days = pd.Timedelta(days=7)
    mrn, log_id, in_or, out_or = surgery
    intermediate = {}
    row = {'MRN': mrn, 'LOG_ID': log_id}
    row.update({k: pd.NaT if k in TIME_COLUMNS else 0 for k in OUTCOME_COLUMNS})
    row.update({'baseline_creatinine': np.nan, 'baseline_time': pd.NaT,
                'baseline_source': None, 'n_postop_7d': 0,
                'n_postop_8_30d': 0})
    patient_labs = by_patient.get(mrn)
    if patient_labs is None:
        return row, intermediate

    # Original extract_crea requires at least one postoperative lab within 30d.
    p = patient_labs.loc[
        patient_labs['collection_datetime'].between(in_or - thirty_days,
                                                      out_or + thirty_days)
    ].copy()
    if p.empty or not p['collection_datetime'].between(out_or, out_or + thirty_days).any():
        return row, intermediate
    p = p.drop_duplicates('collection_datetime', keep='first').sort_values('collection_datetime')
    p['MRN'], p['LOG_ID'] = mrn, log_id
    # Mandatory cohort requirement: at least one SCr in postoperative days 0-7.
    times = p['collection_datetime']
    n7 = int(times.between(out_or, out_or + seven_days).sum())
    n30 = int(((times > out_or + seven_days) &
               (times <= out_or + thirty_days)).sum())
    if n7 == 0:
        return row, intermediate
    intermediate['perioperative_creatinine'] = p.copy()
    pre = p.loc[p['collection_datetime'].between(in_or - thirty_days, in_or)]
    if not pre.empty:
        base = pre.iloc[-1]  # closest before surgery
        source = 'PREOP'
    else:
        post = p.loc[p['collection_datetime'].between(out_or, out_or + seven_days)]
        if post.empty:
            return row, intermediate
        base = post.iloc[0]
        source = 'POSTOP'
    base_time, base_value = base['collection_datetime'], float(base['creatinine'])
    row.update({'baseline_creatinine': base_value, 'baseline_time': base_time,
                'baseline_source': source})
    intermediate['baselines'] = {
        'MRN': mrn, 'LOG_ID': log_id, 'baseline_time': base_time,
        'baseline_creatinine': base_value, 'baseline_source': source,
    }
    aki_eligible = n7 >= (1 if source == 'PREOP' else 2)
    # The first early postoperative SCr serves as fallback baseline.
    # One additional day 8-30 measurement is sufficient for AKD.
    akd_eligible = n30 >= 1
    row.update({'n_postop_7d': n7, 'n_postop_8_30d': n30,
                'po_aki_eligible': int(aki_eligible),
                'po_akd_eligible': int(akd_eligible)})
    intermediate['eligibility'] = {
        'MRN': mrn, 'LOG_ID': log_id,
        'po_aki_eligible': int(aki_eligible), 'po_akd_eligible': int(akd_eligible),
        'n_postop_7d': n7, 'n_postop_8_30d': n30,
    }

    d = p.loc[p['collection_datetime'] >= base_time].copy()
    d['dynamic_baseline'] = np.minimum(base_value, d['creatinine'].cummin())
    # Keep exact time calculations (no rounded day-window boundary errors).
    d['postop_day'] = (d['collection_datetime'] - out_or).dt.total_seconds() / 86400
    intermediate['baseline_dynamic'] = d.copy()
    day7 = d.loc[d['collection_datetime'].between(out_or, out_or + seven_days)].copy()
    days8to30 = d.loc[(d['collection_datetime'] > out_or + seven_days) &
                      (d['collection_datetime'] <= out_or + thirty_days)].copy()

    if aki_eligible and not day7.empty:
        ratio = day7['creatinine'] >= 1.5 * day7['dynamic_baseline']
        row['po_aki_ratio_time'] = _first_time(day7, ratio)
        row['po_aki_ratio'] = int(bool(ratio.any()))

        delta_time = _compute_absolute_scr(
            d, day7, in_or, base_time, base_value, source, absolute_scr_mode
        )
        row['po_aki_delta_time'] = delta_time
        row['po_aki_delta'] = int(pd.notna(delta_time))
        row['po_aki'] = int(bool(row['po_aki_ratio'] or row['po_aki_delta']))
        row['po_aki_time'] = min(
            (t for t in (row['po_aki_ratio_time'], row['po_aki_delta_time']) if pd.notna(t)),
            default=pd.NaT)
        if not row['po_aki']:
            spo = (day7['creatinine'] >= 1.25 * day7['dynamic_baseline']) & (
                day7['creatinine'] < 1.5 * day7['dynamic_baseline'])
            row['spo_aki'] = int(bool(spo.any()))
            row['spo_aki_time'] = _first_time(day7, spo)

        # Follow source SQL's hierarchy and timestamps.
        row['kdigo_stage1'] = row['po_aki']
        row['kdigo_stage1_time'] = row['po_aki_time']
        stage2 = ((day7['creatinine'] >= 2 * day7['dynamic_baseline']) &
                  (day7['creatinine'] < 3 * day7['dynamic_baseline']))
        row['kdigo_stage2'] = int(bool(stage2.any()))
        row['kdigo_stage2_time'] = _first_time(day7, stage2)
        if row['po_aki']:
            stage3 = ((day7['creatinine'] >= 3 * day7['dynamic_baseline']) |
                      (day7['creatinine'] >= 4))
            row['kdigo_stage3'] = int(bool(stage3.any()))
            row['kdigo_stage3_time'] = _first_time(day7, stage3)
        row['max_kdigo_stage'] = (3 if row['kdigo_stage3'] else
                                  2 if row['kdigo_stage2'] else
                                  1 if row['kdigo_stage1'] else 0)

    if akd_eligible and not days8to30.empty:
        akd = days8to30['creatinine'] >= 1.5 * days8to30['dynamic_baseline']
        if akd.any():
            name = 'po_akd' if row['po_aki'] else 'denovo_akd'
            row[name] = 1
            row[name + '_time'] = _first_time(days8to30, akd)
    return row, intermediate


def _build_aki_details(results, validation):
    """Combine surgery outcomes and intermediate tables."""
    rows = [row for row, _ in results]
    outcome_df = pd.DataFrame(rows, columns=['MRN', 'LOG_ID'] + OUTCOME_COLUMNS)
    outcome_df = outcome_df.loc[outcome_df['n_postop_7d'] >= 1].copy()

    def parts(name):
        return [detail[name] for _, detail in results if name in detail]

    def combine(name, columns):
        frames = parts(name)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)

    aki_details = {
        'perioperative_creatinine': combine('perioperative_creatinine',
            ['MRN', 'LOG_ID', 'collection_datetime', 'creatinine']),
        'baselines': pd.DataFrame(parts('baselines')),
        'baseline_dynamic': combine('baseline_dynamic',
            ['MRN', 'LOG_ID', 'collection_datetime', 'creatinine', 'dynamic_baseline']),
        'eligibility': pd.DataFrame(parts('eligibility')),
        'surgery_outcomes': outcome_df,
        'creatinine_validation': pd.Series(validation, name='count'),
    }
    return outcome_df, aki_details


def _save_aki_cache(cache_file, df_formatted, aki_details):
    """Save cohort and intermediate AKI results to Parquet."""

    cache_file = Path(cache_file)
    details_dir = cache_file.parent / cache_file.stem

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    details_dir.mkdir(parents=True, exist_ok=True)

    # Save intermediate DataFrames
    detail_tables = [
        'perioperative_creatinine',
        'baselines',
        'baseline_dynamic',
        'eligibility'
    ]

    for name in detail_tables:
        aki_details[name].to_parquet(
            details_dir / f'{name}.parquet',
            index=False
        )

    # Convert validation Series to DataFrame before saving
    aki_details['creatinine_validation'].rename(
        'count'
    ).to_frame().to_parquet(
        details_dir / 'creatinine_validation.parquet'
    )

    # Save final study cohort
    df_formatted.to_parquet(cache_file, index=False)

    print(f'Cohort saved: {cache_file.name}')
    print(f'AKI details saved: {details_dir.name}')


def _load_aki_cache(cache_file):
    """Load cohort and intermediate AKI results from Parquet."""

    cache_file = Path(cache_file)
    details_dir = cache_file.parent / cache_file.stem

    detail_tables = [
        'perioperative_creatinine',
        'baselines',
        'baseline_dynamic',
        'eligibility',
        'creatinine_validation'
    ]

    # Check whether the complete cache exists
    required_files = [cache_file] + [
        details_dir / f'{name}.parquet'
        for name in detail_tables
    ]

    if not all(path.is_file() for path in required_files):
        return None

    # Load study cohort
    df_formatted = pd.read_parquet(cache_file)

    # Load intermediate results
    aki_details = {
        name: pd.read_parquet(
            details_dir / f'{name}.parquet'
        )
        for name in detail_tables
    }

    # Restore creatinine validation as Series
    aki_details['creatinine_validation'] = (
        aki_details['creatinine_validation']['count']
    )

    # Reconstruct surgery outcomes from cached cohort
    aki_details['surgery_outcomes'] = df_formatted[
        ['MRN', 'LOG_ID'] + OUTCOME_COLUMNS
    ].drop_duplicates('LOG_ID').reset_index(drop=True)

    print(f'Loading cached cohort: {cache_file.name}')
    print(f'Loading AKI details: {details_dir.name}')

    return df_formatted, aki_details



def compute_aki_flags(df_formatted, df_labs,
                      absolute_scr_mode='postop_rolling_48h',
                      force_recompute=False, show_progress=True,
                      dataset='MOVER'):
    """Return (classified cohort, aki_details).

    postop_rolling_48h: original rolling criterion during days 0–7 from OR exit.
    in_op_fixed_48h: assess absolute rises only within 48h from OR entry,
        retaining the original rolling reference and eligibility.

    Cache hits return only surgery_outcomes in aki_details. Set
    force_recompute=True for all intermediate tables or when inputs change.
    Supply the original, unclassified cohort for each mode.
    """
    '''
    if absolute_scr_mode == 'postop_rolling_48h':
        cache_file = Path(PARQUET_M_COHORT_POSTOP_ROLLING_48H)
    elif absolute_scr_mode == 'in_op_fixed_48h':
        cache_file = Path(PARQUET_M_COHORT_IN_OP_FIXED_48H)
    else:
        raise ValueError(f'Invalid absolute_scr_mode: {absolute_scr_mode}')
    '''
    if dataset == 'MOVER':
        if absolute_scr_mode == 'postop_rolling_48h':
            cache_file = Path(PARQUET_M_COHORT_POSTOP_ROLLING_48H)
        elif absolute_scr_mode == 'in_op_fixed_48h':
            cache_file = Path(PARQUET_M_COHORT_IN_OP_FIXED_48H)
        else:
            raise ValueError(f'Invalid absolute_scr_mode: {absolute_scr_mode}')

    elif dataset == 'HPHC':
        if absolute_scr_mode == 'postop_rolling_48h':
            cache_file = Path(PARQUET_HPHC_COHORT_POSTOP_ROLLING_48H)
        elif absolute_scr_mode == 'in_op_fixed_48h':
            cache_file = Path(PARQUET_HPHC_COHORT_IN_OP_FIXED_48H)
        else:
            raise ValueError(f'Invalid absolute_scr_mode: {absolute_scr_mode}')

    else:
        raise ValueError(f'Invalid dataset: {dataset}')


    # Load cached cohort and intermediate AKI details
    if not force_recompute:
        cached = _load_aki_cache(cache_file)

        if cached is not None:
            return cached

    surgeries = _prepare_surgical_cohort(df_formatted)
    if set(OUTCOME_COLUMNS).intersection(df_formatted.columns):
        raise ValueError('Supply the original cohort without AKI outcome columns')

    if show_progress:
        print(f'Absolute SCr mode: {absolute_scr_mode}')
        print('Preparing serum creatinine measurements...')
    labs, validation = _prepare_creatinine_labs(df_labs)
    labs = labs.sort_values(['MRN', 'collection_datetime', 'creatinine'])
    by_patient = {mrn: sub[['collection_datetime', 'creatinine']]
                  for mrn, sub in labs.groupby('MRN', sort=False)}

    results = [
        _compute_surgery_aki(surgery, by_patient, absolute_scr_mode)
        for surgery in tqdm(surgeries.itertuples(index=False), total=len(surgeries),
                            desc='Computing creatinine AKI', unit='admission',
                            disable=not show_progress)
    ]
    outcome_df, aki_details = _build_aki_details(results, validation)
    df_formatted = df_formatted.merge(outcome_df, on=['MRN', 'LOG_ID'],
                                      how='inner', validate='many_to_one')

    # Save cohort and intermediate AKI details
    _save_aki_cache(cache_file, df_formatted, aki_details)
    if show_progress:
        print(f'Excluded {len(surgeries) - len(outcome_df):,} admissions without early SCr')
        print(f'Patients: {df_formatted["MRN"].nunique():,}')
        print(f'Surgeries: {df_formatted["LOG_ID"].nunique():,}')
        print(f'Cohort saved: {cache_file}')
    return df_formatted, aki_details
