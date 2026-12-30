import os,sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# General parameters
OP_THRESHOLD = 0.90 # Threshold for selecting patients with at least 90% of clean data
OUTPUT_FOLDERNAME = os.path.join(os.path.expanduser('~'), "DataSet")

# BASE DIRS
BASE_DIR = '/mnt/ssd/'
DATA_FOLDER_KAROLINSKA = os.path.join(BASE_DIR, 'Karolinska')
DATA_FOLDER_MOVER = os.path.join(BASE_DIR, 'Mover')
PROJECT_DIR = os.path.join(BASE_DIR, 'caleb', 'aki', 'Model', 'PredictComplications')
CACHE_PATH = os.path.join(BASE_DIR, 'caleb', 'aki', 'cache') # for loading creatinine lab data MOVER 

# Consolidated dataset
PARQUET_M_PREPROCESSED = os.path.join(CACHE_PATH, "mover_preprocessed.parquet")
CSV_M_PREPROCESSED = os.path.join(CACHE_PATH, "mover_preprocessed.csv")

# Dataset splitting
CSV_M_SPLIT = os.path.join(CACHE_PATH, "mover_split.csv")

PARQUET_M_TRAIN = os.path.join(CACHE_PATH, "mover_train.parquet")
PARQUET_M_VAL = os.path.join(CACHE_PATH, "mover_val.parquet")
PARQUET_M_TEST = os.path.join(CACHE_PATH, "mover_test.parquet")

# Missing data imputation
PARQUET_M_TRAIN_IMPUTED = os.path.join(CACHE_PATH, "mover_train_imputed.parquet")
PARQUET_M_VAL_IMPUTED = os.path.join(CACHE_PATH, "mover_val_imputed.parquet")
PARQUET_M_TEST_IMPUTED = os.path.join(CACHE_PATH, "mover_test_imputed.parquet")

JOBLIB_M_IMPUTER = os.path.join(CACHE_PATH, "mover_imputer.joblib")


# Feature standardisation
PARQUET_M_TRAIN_SCALED = os.path.join(CACHE_PATH, "mover_train_scaled.parquet")
PARQUET_M_VAL_SCALED = os.path.join(CACHE_PATH, "mover_val_scaled.parquet")
PARQUET_M_TEST_SCALED = os.path.join(CACHE_PATH, "mover_test_scaled.parquet")

JOBLIB_M_SCALER = os.path.join(CACHE_PATH, "mover_scaler.joblib")


# Timestamp standardisation
TIMEZONE_M = "America/Los_Angeles"
DATETIME_DTYPE = "datetime64[ns]"


# Pipeline Control Variables
TARGET_COL = 'postop_aki'
DATASET = 'HPHC'             # Options: ['KARO', 'MOVER', 'HPHC']
IMPUTATION_METHOD = 'KNN'    # Options: 'KNN', 'MICE', 'STATISTICAL', 'NONE'
OPTIMIZATION_METRIC = 'F1'   # Metric used for threshold tuning and hyperparameter optimization
                             # ['PR_AUC', 'AUC_ROC', 'F1', 'Balanced_Acc', 'Precision', 'Recall', 'Accuracy']
TEST_SET_SIZE = 0.20
N_KFOLD = 5



MEASUREMENTS_DIR_M = os.path.join(DATA_FOLDER_MOVER, "flowsheets_cleaned")
MEASUREMENTS_MEMBERS_M = [os.path.join(MEASUREMENTS_DIR_M, f'flowsheet_part{i}.csv.gz') for i in range(1, 20)] #
# File in waveform dirs: "c2/c25bbbf056a6bfe0CB-2019-09-30-02-00-00-000Z.xml.gz",
#   which represents "{subdir}/{PAT_ID}{2 characters for something else}-{date}..."
# Waveform is available for the entire duration of the surgical procedure
WAVEFORM_DIRS_M = [
    os.path.join(DATA_FOLDER_MOVER, "epic_wave_1_v2", "UCI_deidentified_part1_EPIC_07_22", "Waveforms"),
    os.path.join(DATA_FOLDER_MOVER, "epic_wave_2_v2", "UCI_deidentified_part2_EPIC_08_10", "Waveforms"),
    os.path.join(DATA_FOLDER_MOVER, "epic_wave_3_v2", "UCI_deidentified_part4_EPIC_11_28", "Waveforms")
    ]

BASE_DIR_HPHC = '/mnt/newdisk'
DATA_FOLDER_HPHC = os.path.join(BASE_DIR_HPHC, 'HPHC')
METADATA_DIR_HPHC = os.path.join(DATA_FOLDER_HPHC, "260627_meta")
WAVE_DIR_HPHC = os.path.join(DATA_FOLDER_HPHC, '260627')

# Karolinska files
CSVFILENAME_K_MAIN = os.path.join(DATA_FOLDER_KAROLINSKA, "Hyppo3all.csv")
CSVFILENAME_K_LASTBATCH = os.path.join(DATA_FOLDER_KAROLINSKA,"Hyppo3last_characteristics.csv")
CSVFILENAME_K_CHAR = os.path.join(DATA_FOLDER_KAROLINSKA, "Hyppo3all_characteristics.csv")
CSVFILENAME_K_HYPODATA = os.path.join(DATA_FOLDER_KAROLINSKA, "Karolinska_hypodata457.csv")
CSVFILENAME_K_CREA = os.path.join(DATA_FOLDER_KAROLINSKA, "krea_all.csv")
KAROLINSKA_PATIENTS  = os.path.join(DATA_FOLDER_KAROLINSKA, "pp_clean457")

# HPHC files
CSV_HPHC_MAIN = os.path.join(METADATA_DIR_HPHC, "dataset_summary.csv")
CSV_HPHC_PEROP = os.path.join(METADATA_DIR_HPHC, "Perop_Data_260601_ps.csv")
CSV_HPHC_POSTOP = os.path.join(METADATA_DIR_HPHC, "Postop_Data_260601_ps.csv")
CSV_HPHC_MORT = os.path.join(METADATA_DIR_HPHC, "Mortalitet_Data_260601_ps.csv")
CSV_HPHC_CREA = os.path.join(METADATA_DIR_HPHC, "TC_Kreatinin_260601_ps.csv")
CSV_HPHC_TROPO = os.path.join(METADATA_DIR_HPHC, "TC_Troponin_260601_ps.csv")
CSV_HPHC_CHAR = os.path.join(METADATA_DIR_HPHC, "Op_Charlson_Score_260601_ps.csv")


# MOVER source dirs/files
TABULAR_DATA_DIR_M = os.path.join(DATA_FOLDER_MOVER, "EPIC_EMR", "EMR")
CSV_M_ID_MAPPING = os.path.join(DATA_FOLDER_MOVER, 'EPIC_MRN_PAT_ID.csv')
CSV_M_INFORMATION = os.path.join(TABULAR_DATA_DIR_M, "patient_information.csv")
CSV_M_MEDICATIONS = os.path.join(TABULAR_DATA_DIR_M, "patient_medications.csv")
CSV_M_LDA = os.path.join(TABULAR_DATA_DIR_M, "patient_lda.csv")
CSV_M_LABS = os.path.join(TABULAR_DATA_DIR_M, "patient_labs.csv")
CSV_M_HISTORY = os.path.join(TABULAR_DATA_DIR_M, "patient_history.csv")
CSV_M_CODING = os.path.join(TABULAR_DATA_DIR_M, "patient_coding.csv")
CSV_M_VISIT = os.path.join(TABULAR_DATA_DIR_M, "patient_visit.csv")
CSV_M_PROCEDURE_EVENTS = os.path.join(TABULAR_DATA_DIR_M, "patient_procedure events.csv")
CSV_M_POP_COMPLICATIONS = os.path.join(TABULAR_DATA_DIR_M, "patient_post_op_complications.csv")
CSV_M_LAB_AVAI = os.path.join(CACHE_PATH, "mover_lab_avai.csv")
CSV_M_LAB_FEATURES = os.path.join(CACHE_PATH, "mover_lab_features.csv")
CSV_M_WAVEFORM_FEATURES = os.path.join(CACHE_PATH, "waveform_features_v6.csv")

YAML_M_COMORBIDITIES = os.path.join(BASE_DIR,'caleb','aki','yaml','comorbidities.yaml')
YAML_M_SURGERY = os.path.join(BASE_DIR,'caleb','aki','yaml','surgery.yaml')
YAML_M_MEDICATIONS = os.path.join(BASE_DIR,'caleb','aki','yaml','medications.yaml')

# MOVER exported dirs/files
WAVEFORM_VALIDATION_DIR_M = os.path.join(CACHE_PATH, "waveform_validation")
PARQUET_M_COHORT = os.path.join(CACHE_PATH, "mover_cohort.parquet")
PARQUET_M_COMORBIDITIES = os.path.join(CACHE_PATH, "mover_comorbidities.parquet")
PARQUET_M_SURGERY = os.path.join(CACHE_PATH, "mover_surgery.parquet")
PARQUET_M_MEDICATIONS_FEATURES = os.path.join(CACHE_PATH, "mover_medications.parquet")
PARQUET_M_LABS = os.path.join(CACHE_PATH, "patient_labs.parquet")
PARQUET_M_LAB_FEATURES = os.path.join(CACHE_PATH, "mover_lab_features.parquet")
PARQUET_M_LAB_COUNTS = os.path.join(CACHE_PATH, "mover_lab_counts.parquet")
PARQUET_M_HEMO = os.path.join(CACHE_PATH, "mover_hemo.parquet") # Measurement inventory
PARQUET_M_HEMO_DUP = os.path.join(CACHE_PATH, "mover_hemo_dup.parquet") # deduplication of haemodynamic data
PARQUET_M_HEMO_PARSED = os.path.join(CACHE_PATH, "mover_hemo_parsed.parquet") # Validated numerical measurements
PARQUET_M_HEMO_ALIGNED = os.path.join(CACHE_PATH, "mover_hemo_aligned.parquet")
PARQUET_M_HEMO_COUNTS = os.path.join(CACHE_PATH, "mover_hemo_counts.parquet")
PARQUET_M_HEMO_NUM_FEATURES = os.path.join(CACHE_PATH, "mover_hemo_num_features.parquet")
PARQUET_M_HEMO_FEATURES = os.path.join(CACHE_PATH, "mover_hemo_features.parquet")
PARQUET_M_WAVEFORM_MAPPING = os.path.join(CACHE_PATH, "mover_waveform_mapping.parquet")
PARQUET_M_WAVEFORM_ALIGNED_TS = os.path.join(CACHE_PATH, "mover_waveform_aligned_ts.parquet")
PARQUET_M_WAVEFORM_RAW = os.path.join(CACHE_PATH, "mover_waveform_raw.parquet")
PARQUET_M_WAVE_FEATURES = os.path.join(CACHE_PATH, "mover_wave_features.parquet")
PARQUET_M_HEMO_PERIOP_FEATURES = os.path.join(CACHE_PATH, "mover_hemo_periop_features.parquet")

CSV_M_COHORT = os.path.join(CACHE_PATH, "mover_cohort.csv")
CSV_M_COMORBIDITIES = os.path.join(CACHE_PATH, "mover_comorbidities.csv")
CSV_M_SURGERY = os.path.join(CACHE_PATH, "mover_surgery.csv")
CSV_M_MEDICATIONS_FEATURES = os.path.join(CACHE_PATH, "mover_medications.csv")
CSV_M_LABORATORY_INVENTORY = os.path.join(CACHE_PATH, "mover_laboratory_inventory.csv")
CSV_M_HEMO_INVENTORY = os.path.join(CACHE_PATH, "mover_hemo_inventory.csv")
CSV_M_HEMO_VALIDATION = os.path.join(CACHE_PATH, "mover_hemo_validation.csv") # Measurement validation summary
CSV_M_HEMO_AVAI = os.path.join(CACHE_PATH, "mover_hemo_availability.csv")
CSV_M_HEMO_INTERVALS = os.path.join(CACHE_PATH, "mover_hemo_intervals.csv") # Sampling interval analysis
CSV_M_HEMO_NUM_FEATURES = os.path.join(CACHE_PATH, "mover_hemo_num_features.csv")
CSV_M_WAVEFORM_MAPPING = os.path.join(CACHE_PATH, "mover_waveform_mapping.csv")
CSV_M_WAVEFORM_ERRORS = os.path.join(CACHE_PATH, "mover_waveform_errors.csv")
CSV_M_WAVE_FEATURE_ERRORS = os.path.join(CACHE_PATH, "mover_wave_feature_errors.csv")
CSV_M_HEMO_SUMMARY = os.path.join(CACHE_PATH, "mover_hemo_summary.csv")
CSV_M_ART_CHANNEL_SELECTION = os.path.join(WAVEFORM_VALIDATION_DIR_M, "ART_channel_selection","ART_channel_selection.csv")
CSV_M_HEMO_PERIOP_FEATURES = os.path.join(CACHE_PATH, "mover_hemo_periop_features.csv")



# Consolidated dataset
PARQUET_M_PREPROCESSED = os.path.join(CACHE_PATH, "mover_preprocessed.parquet")
CSV_M_PREPROCESSED = os.path.join(CACHE_PATH, "mover_preprocessed.csv")
CSV_M_WAVEFORM_FEATURES = os.path.join(CACHE_PATH, "waveform_features_v6.csv")

# YAML files
YAML_UNIT_CONVERSIONS = os.path.join(BASE_DIR,'caleb','aki','yaml','unit_conversions.yaml')
YAML_FEATURES = os.path.join(BASE_DIR,'caleb','aki','yaml','features.yaml')


# Study population cohort caches
PARQUET_HPHC_COHORT = os.path.join(CACHE_PATH, "hphc_cohort.parquet")
# Study population cohort CSV
CSV_HPHC_COHORT = os.path.join(CACHE_PATH, "hphc_cohort.csv")

# MOVER study population cohort: original classification
#PARQUET_M_COHORT_POSTOP_ROLLING_48H = os.path.join(CACHE_PATH, "mover_cohort_postop_rolling_48h.parquet")
# MOVER study population cohort: alternative classification
#PARQUET_M_COHORT_IN_OP_FIXED_48H = os.path.join(CACHE_PATH, "mover_cohort_in_op_fixed_48h.parquet")

# HPHC study population cohort: original classification
#PARQUET_HPHC_COHORT_POSTOP_ROLLING_48H = os.path.join(CACHE_PATH, "hphc_cohort_postop_rolling_48h.parquet")
# HPHC study population cohort: alternative classification
#PARQUET_HPHC_COHORT_IN_OP_FIXED_48H = os.path.join(CACHE_PATH, "hphc_cohort_in_op_fixed_48h.parquet")

"""
# PO-AKI sensitivity analysis
CSV_M_COHORT_POSTOP_ROLLING_48H = os.path.join(CACHE_PATH, "mover_cohort_postop_rolling_48h.csv")
CSV_M_COHORT_IN_OP_FIXED_48H = os.path.join(CACHE_PATH, "mover_cohort_in_op_fixed_48h.csv")
CSV_HPHC_COHORT_POSTOP_ROLLING_48H = os.path.join(CACHE_PATH, "hphc_cohort_postop_rolling_48h.csv")
CSV_HPHC_COHORT_IN_OP_FIXED_48H = os.path.join(CACHE_PATH, "hphc_cohort_in_op_fixed_48h.csv")
"""

# Built Files/directories for project
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")
MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")
OUT_DATASETS_DIR = os.path.join(PROJECT_DIR, "datasets")

CSV_HPHC_WAVE_FEATURES = os.path.join(OUT_DATASETS_DIR, "HPHC_wave_features.csv")
CSV_MOVER_WAVE_FEATURES = os.path.join(OUT_DATASETS_DIR, "MOVER_wave_features.csv") # TO BE CREATED
CSV_KARO_CATEGORIZED_PROCEDURES = os.path.join(OUT_DATASETS_DIR, "HPHC_CategorizedProcedures.csv")
CSV_M_CATEGORIZED_PROCEDURES = os.path.join(OUT_DATASETS_DIR, "MOVER_CategorizedProcedures.csv")
CSV_M_MAPPED_COMORBIDITIES = os.path.join(OUT_DATASETS_DIR, "MOVER_MappedComorbidities.csv")


# ============================================================
# HPHC to MOVER column mapping
# ============================================================

HPHC_MAIN_COLUMN_MAP = {

    # Identifiers (pending confirmation)
    'StudyId': 'STUDY_ID',
    'beh_nr': 'LOG_ID',

    # Surgery timestamps
    'timestamp_kir_start': 'IN_OR_DTTM',
    'timestamp_kir_stop': 'OUT_OR_DTTM',

    # Anaesthesia timestamps
    'timestamp_ane_start': 'AN_START_DATETIME',
    'timestamp_ane_stop': 'AN_STOP_DATETIME',

    # Patient demographics
    'pat_age': 'BIRTH_DATE',
    'pat_sex': 'SEX',
    'pat_height': 'HEIGHT',
    'pat_weight': 'WEIGHT',

    # ASA classification
    'pat_asa': 'ASA_RATING_C',

    # Surgical procedure
    'op_atg_namn': 'PRIMARY_PROCEDURE_NM',
}

HPHC_MORT_COLUMN_MAP = {
    'Behandlingsnummer': 'LOG_ID',
    'Personnummer': 'MRN',
    'Operationsdatum': 'SURGERY_DATE',
    'Avliden': 'MORTALITY',
    'AvlidenTxt': 'MORTALITY_TEXT',
    'AvlidenDatum': 'DEATH_DATE',
    'MortalitetInomDagarEfterOp': 'DAYS_TO_DEATH',
    'MortalitetInom1Dag': 'MORTALITY_1D',
    'MortalitetInom7Dagar': 'MORTALITY_7D',
    'MortalitetInom14Dagar': 'MORTALITY_14D',
    'MortalitetInom30Dagar': 'MORTALITY_30D',
    'MortalitetInom60Dagar': 'MORTALITY_60D',
    'MortalitetInom90Dagar': 'MORTALITY_90D',
    'MortalitetStorreAn90Dagar': 'MORTALITY_AFTER_90D',
    'MortalitetStorreAn365Dagar': 'MORTALITY_AFTER_365D'
}

HPHC_CREA_COLUMN_MAP = {
    'Behandlingsnummer': 'LOG_ID',
    'Personnummer': 'MRN',
    'undersokning': 'LAB_INVESTIGATION',
    'provmaterial': 'SPECIMEN_TYPE',
    'analysnamn': 'LAB_NAME',
    'provtagning_datum': 'COLLECTION_DATE',
    'provtagning_tid': 'COLLECTION_TIME',
    'varde': 'OBSERVATION_VALUE',
    'enhet': 'MEASUREMENT_UNITS'
}


###############################################################################
# MOVER data management
###############################################################################

RANDOM_STATE = 42

# Dataset splitting
TRAIN_RATIO = 0.80
VAL_RATIO = 0.05
TEST_RATIO = 0.15

# Dataset identifiers
PRIMARY_ID = "LOG_ID"
GROUP_COLUMN = "MRN"

ID_COLUMNS = [GROUP_COLUMN, PRIMARY_ID]

# Outcome labels
OUTCOME_COLUMNS = ["po_aki", "spo_aki", "po_akd", "denovo_akd"]

# Primary prediction outcome
TARGET_COLUMN = "po_aki"

###############################################################################
# MOVER dataset splitting
###############################################################################

CSV_M_SPLIT = os.path.join(CACHE_PATH, "mover_split.csv")

PARQUET_M_TRAIN = os.path.join(CACHE_PATH, "mover_train.parquet")
PARQUET_M_VAL = os.path.join(CACHE_PATH, "mover_val.parquet")
PARQUET_M_TEST = os.path.join(CACHE_PATH, "mover_test.parquet")


###############################################################################
# MOVER imputation
###############################################################################

PARQUET_M_TRAIN_IMPUTED = os.path.join(CACHE_PATH, "mover_train_imputed.parquet")
PARQUET_M_VAL_IMPUTED = os.path.join(CACHE_PATH, "mover_val_imputed.parquet")
PARQUET_M_TEST_IMPUTED = os.path.join(CACHE_PATH, "mover_test_imputed.parquet")
JOBLIB_M_IMPUTER = os.path.join(CACHE_PATH, "mover_imputer.joblib")

###############################################################################
# MOVER split characteristics
###############################################################################

CSV_M_SPLIT_CHARACTERISTICS = os.path.join(CACHE_PATH, "mover_split_characteristics.csv")
CSV_M_SPLIT_MISSINGNESS = os.path.join(CACHE_PATH, "mover_split_missingness.csv")

###############################################################################
# MOVER feature standardisation
###############################################################################
# Standardised datasets
PARQUET_M_TRAIN_SCALED = os.path.join(CACHE_PATH, "mover_train_scaled.parquet")
PARQUET_M_VAL_SCALED = os.path.join(CACHE_PATH, "mover_val_scaled.parquet")
PARQUET_M_TEST_SCALED = os.path.join(CACHE_PATH, "mover_test_scaled.parquet")

# Fitted scalers
JOBLIB_M_SCALER = os.path.join(CACHE_PATH, "mover_scaler.joblib")


###############################################################################
# MOVER model development
###############################################################################

# Model configuration
MODEL_PARAMS_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yaml", "model_params.yaml")

# Model evaluation outputs
CSV_M_CV_RESULTS = os.path.join(CACHE_PATH, "mover_cv_results.csv")
CSV_M_MODEL_EVALUATION = os.path.join(CACHE_PATH, "mover_model_evaluation.csv")
CSV_M_VAL_PREDICTIONS = os.path.join(CACHE_PATH, "mover_val_predictions.csv")

# Fitted models
JOBLIB_M_LOGISTIC_REGRESSION = os.path.join(CACHE_PATH, "mover_logistic_regression.joblib")