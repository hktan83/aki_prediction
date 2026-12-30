import pandas as pd

def number_of_patients(df):
    return df['MRN'].nunique()

def number_of_admissions(df):
    return df['LOG_ID'].nunique()

def number_of_surgeries(df, datetime_format='%m/%d/%y %H:%M'):
    in_or = pd.to_datetime(
        df['IN_OR_DTTM'],
        format=datetime_format,
        errors='coerce'
    )

    out_or = pd.to_datetime(
        df['OUT_OR_DTTM'],
        format=datetime_format,
        errors='coerce'
    )

    valid_surgery = (
        in_or.notna() &
        out_or.notna() &
        (out_or > in_or)
    )

    return df.loc[valid_surgery, 'LOG_ID'].nunique()


def number_of_gender(df, sex):
    """
    Filter records according to sex.

    Supports both raw textual values and binary values:
        Female = 0
        Male = 1
    """

    sex = str(sex).strip().lower()

    mapping = {
        "female": "0",
        "male": "1"
    }

    if sex not in mapping:
        raise ValueError(f"Invalid SEX category: {sex}")

    sex_values = (df["SEX"].astype("string").str.strip().str.lower())

    return df.loc[sex_values.isin([sex, mapping[sex]])]


def patient_stats(df, datetime_format='%m/%d/%y %H:%M'):
    print(f"Number of patients:    {number_of_patients(df):,}")
    print(f"Number of admissions:  {number_of_admissions(df):,}")
    print(f"Number of surgeries:   {number_of_surgeries(df, datetime_format=datetime_format):,}")
    """
    for sex in ["Female", "Male"]:
        df_sex = number_of_gender(df, sex)

        print(f"\n{sex}:")
        print(f"  Patients:    {df_sex['MRN'].nunique():,}")
        print(f"  Admissions:  {df_sex['LOG_ID'].nunique():,}")
    """