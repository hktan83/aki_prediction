import pandas as pd
from config import *
import yaml

CHARACTERISTICS_COLUMNS = [
    'id', 'feature_name', 'full_name', 'category', 'domain',
    'data_type', 'unit', 'cohort', 'n_total', 'n',
    'missing', 'missing_rate', 'mean', 'sd', 'median',
    'q1', 'q3', 'minimum', 'maximum', 'count',
    'percentage', 'statistical_test', 'p_value'
]


def create_cohort_characteristics():
    return pd.DataFrame(columns=CHARACTERISTICS_COLUMNS)


def cohort_characteristics(df, features_yaml, cohort='MOVER'):
    with open(YAML_M_FEATURES, 'r') as f:
        features = yaml.safe_load(f)

    rows = []
    row_id = 1

    for domain, feature_list in features.items():
        for feature in feature_list:
            col = feature['source_column']

            if col not in df.columns:
                print(f"Warning: '{col}' not found in DataFrame. Skipping {feature['name']}.")
                return df_cohort

            series = df[col]
            n_total = len(series)
            n = series.notna().sum()

            base = {
                'feature_name': feature['name'],
                'full_name': feature['full_name'],
                'domain': domain,
                'data_type': feature['data_type'],
                'unit': feature.get('unit'),
                'cohort': cohort,
                'n_total': n_total,
                'n': n,
                'missing': n_total - n,
                'missing_rate': (n_total - n) / n_total * 100
                                if n_total else None,
            }

            if feature['data_type'] == 'continuous':
                s = pd.to_numeric(series, errors='coerce')

                rows.append({
                    **base,
                    'id': row_id,
                    'category': None,
                    'n': s.count(),
                    'missing': n_total - s.count(),
                    'missing_rate': (n_total - s.count()) / n_total * 100
                                    if n_total else None,
                    'mean': s.mean(),
                    'sd': s.std(),
                    'median': s.median(),
                    'q1': s.quantile(0.25),
                    'q3': s.quantile(0.75),
                    'minimum': s.min(),
                    'maximum': s.max()
                })
                row_id += 1

            else:
                for category, count in series.value_counts().items():
                    rows.append({
                        **base,
                        'id': row_id,
                        'category': category,
                        'count': count,
                        'percentage': count / n * 100 if n else None
                    })
                    row_id += 1

    return pd.DataFrame(rows, columns=CHARACTERISTICS_COLUMNS)


def append_cohort_characteristics(df_cohort, df, feature, cohort='MOVER'):
    col = feature['source_column']
    series = df[col]

    n_total = len(series)
    n = series.notna().sum()

    row = {
        'id': len(df_cohort) + 1,
        'feature_name': feature['name'],
        'full_name': feature['full_name'],
        'domain': feature['domain'],
        'data_type': feature['data_type'],
        'unit': feature.get('unit'),
        'cohort': cohort,
        'n_total': n_total,
        'n': n,
        'missing': n_total - n,
        'missing_rate': round((n_total - n) / n_total * 100, 2) if n_total else None
    }

    if feature['data_type'] == 'continuous':
        s = pd.to_numeric(series, errors='coerce')

        row.update({
            'n': s.count(),
            'missing': n_total - s.count(),
            'missing_rate': round((n_total - s.count()) / n_total * 100, 2)
                            if n_total else None,
            'mean': round(s.mean(), 2),
            'sd': round(s.std(), 2),
            'median': round(s.median(), 2),
            'q1': s.quantile(0.25),
            'q3': s.quantile(0.75),
            'minimum': s.min(),
            'maximum': s.max()
        })

        new_rows = [row]

    else:
        new_rows = []

        categories = feature.get('source_values') or series.dropna().unique()

        for category in categories:
            values = series.astype('string').str.strip()

            if str(category).strip() in ['>=4', '≥4']:
                count = values.isin(['>=4', '≥4']).sum()
            else:
                count = values.eq(str(category).strip()).sum()

            new_rows.append({
                **row,
                'id': len(df_cohort) + len(new_rows) + 1,
                'category': category,
                'count': count,
                'percentage': round(count / n * 100, 2)  if n else None
            })

    return pd.concat(
        [df_cohort, pd.DataFrame(new_rows)],
        ignore_index=True
    )


def compile_cohort_characteristics(df, cohort='MOVER'):
    df_cohort = create_cohort_characteristics()

    with open(YAML_M_FEATURES, 'r') as f:
        features = yaml.safe_load(f)

    for domain, feature_list in features.items():
        for feature in feature_list:
            print(f"Processing: {feature['name']}")
            # Patient-level statistics for surgeries per patient
            if feature['name'] in [
                'surgeries_per_patient',
                'surgeries_per_patient_category'
            ]:
                df_source = df.drop_duplicates(subset='MRN')
            else:
                df_source = df

            df_cohort = append_cohort_characteristics(
                df_cohort, df_source, feature, cohort=cohort
            )

    return df_cohort