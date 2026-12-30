###############################################################################
# MOVER Model Development
#
# Cross-validation
# Model training
# Prediction
# Model evaluation
###############################################################################

import pandas as pd
import numpy as np
import yaml
import joblib

from tqdm import tqdm
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)

from config import (
    PARQUET_M_TRAIN,
    PARQUET_M_TRAIN_SCALED,
    PARQUET_M_VAL_SCALED,
    MODEL_PARAMS_YAML,
    CSV_M_CV_RESULTS,
    CSV_M_MODEL_EVALUATION,
    CSV_M_VAL_PREDICTIONS,
    JOBLIB_M_LOGISTIC_REGRESSION,
    ID_COLUMNS,
    OUTCOME_COLUMNS,
    TARGET_COLUMN,
    GROUP_COLUMN,
    RANDOM_STATE
)

from mover_data_manager import (
    select_predictors,
    fit_imputer,
    transform_imputer,
    fit_scaler,
    transform_scaler
)

###############################################################################
# Experimental settings
###############################################################################

N_SPLITS = 3


###############################################################################
# Model configuration
###############################################################################

def load_model_params():

    with open(MODEL_PARAMS_YAML, "r") as f:
        return yaml.safe_load(f)


def initialise_model():

    model_params = load_model_params()

    settings = model_params["logistic_regression"]

    if not settings["enabled"]:
        raise ValueError("Logistic regression is disabled.")

    return LogisticRegression(
        **settings["params"],
        random_state=RANDOM_STATE
    )


###############################################################################
# Model evaluation
###############################################################################

def evaluate_model(y_true, y_prob, threshold=0.5):

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "average_precision": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "brier_score": brier_score_loss(y_true, y_prob),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


###############################################################################
# K-fold cross-validation
###############################################################################

def cross_validate_model(model, df_train):

    X, y, groups = select_predictors(df_train)

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for fold, (train_idx, val_idx) in enumerate(
        tqdm(
            cv.split(X, y, groups),
            total=N_SPLITS,
            desc="Cross-validation",
            unit="fold"
        ), start=1
    ):

        print(f"\nFold {fold}/{N_SPLITS}")

        ################################
        # Create fold datasets
        ################################

        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)

        y_train = y.iloc[train_idx].astype(int).reset_index(drop=True)
        y_val = y.iloc[val_idx].astype(int).reset_index(drop=True)

        train_patients = set(groups.iloc[train_idx])
        val_patients = set(groups.iloc[val_idx])

        if train_patients & val_patients:
            raise ValueError("Patient overlap within CV fold.")

        print(f"Training surgeries: {len(X_train):,}")
        print(f"Validation surgeries: {len(X_val):,}")

        ################################
        # Split-specific imputation
        ################################

        train_imputers = fit_imputer(X_train)

        feature_groups = {
            name: (settings["columns"], settings["strategy"])
            for name, settings in train_imputers.items()
        }

        feature_groups.setdefault("continuous", ([], "median"))
        feature_groups.setdefault("binary", ([], "most_frequent"))
        feature_groups.setdefault("categorical", ([], "most_frequent"))

        val_imputers = fit_imputer(X_val, feature_groups=feature_groups)

        X_train = transform_imputer(X_train, train_imputers)
        X_val = transform_imputer(X_val, val_imputers)

        ################################
        # Split-specific standardisation
        ################################

        continuous_columns = feature_groups["continuous"][0]

        train_scaler = fit_scaler(X_train, continuous_columns)
        val_scaler = fit_scaler(X_val, continuous_columns)

        X_train = transform_scaler(X_train, train_scaler)
        X_val = transform_scaler(X_val, val_scaler)

        ################################
        # Train and predict
        ################################

        fold_model = clone(model)

        fold_model.fit(X_train, y_train)

        y_prob = fold_model.predict_proba(X_val)[:, 1]

        ################################
        # Evaluate fold
        ################################

        metrics = evaluate_model(y_val, y_prob)

        results.append({
            "fold": fold,
            "train_surgeries": len(X_train),
            "val_surgeries": len(X_val),
            "val_po_aki": int(y_val.sum()),
            **metrics
        })

        print(pd.Series(metrics).round(4).to_string())

    df_cv_results = pd.DataFrame(results)

    df_cv_results.to_csv(CSV_M_CV_RESULTS, index=False)

    ################################
    # Cross-validation summary
    ################################

    metric_columns = [
        "auroc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "brier_score"
    ]

    df_cv_summary = (
        df_cv_results[metric_columns]
        .agg(["mean", "std"])
        .T
        .round(4)
    )

    print("\n" + "=" * 70)
    print(f"MOVER {N_SPLITS}-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 70)

    print("\nIndividual fold results:")
    print(df_cv_results.round(4).to_string(index=False))

    print("\nMean and standard deviation:")
    print(df_cv_summary.to_string())

    return df_cv_results, df_cv_summary


###############################################################################
# Final model training and validation
###############################################################################

def train_model(model):

    df_train = pd.read_parquet(PARQUET_M_TRAIN_SCALED)
    df_val = pd.read_parquet(PARQUET_M_VAL_SCALED)

    ################################
    # Separate predictors and outcomes
    ################################

    X_train = df_train.drop(columns=ID_COLUMNS + OUTCOME_COLUMNS)
    X_val = df_val.drop(columns=ID_COLUMNS + OUTCOME_COLUMNS)

    y_train = df_train[TARGET_COLUMN].astype(int)
    y_val = df_val[TARGET_COLUMN].astype(int)

    if X_train.columns.tolist() != X_val.columns.tolist():
        raise ValueError("Inconsistent predictor columns.")

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Invalid training predictor values.")

    if not np.isfinite(X_val.to_numpy(dtype=float)).all():
        raise ValueError("Invalid validation predictor values.")

    print("\nModel training datasets:")
    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")

    ################################
    # Train logistic regression
    ################################

    with tqdm(total=2, desc="Model training and validation", unit="step") as pbar:

        model.fit(X_train, y_train)

        pbar.update(1)

        y_prob = model.predict_proba(X_val)[:, 1]

        pbar.update(1)

    ################################
    # Model evaluation
    ################################

    metrics = evaluate_model(y_val, y_prob)

    df_evaluation = pd.DataFrame([{
        "model": "logistic_regression",
        "dataset": "validation",
        "surgeries": len(X_val),
        "predictors": X_val.shape[1],
        "po_aki": int(y_val.sum()),
        **metrics
    }])

    ################################
    # Save predictions and model
    ################################

    df_predictions = df_val[ID_COLUMNS + [TARGET_COLUMN]].copy()

    df_predictions["predicted_probability"] = y_prob
    df_predictions["predicted_class"] = (y_prob >= 0.5).astype(int)

    df_predictions.to_csv(CSV_M_VAL_PREDICTIONS, index=False)

    df_evaluation.to_csv(CSV_M_MODEL_EVALUATION, index=False)

    joblib.dump(model, JOBLIB_M_LOGISTIC_REGRESSION)

    ################################
    # Final summary
    ################################

    print("\n" + "=" * 70)
    print("MOVER LOGISTIC REGRESSION")
    print("=" * 70)

    print("\nValidation performance:")
    print(df_evaluation.T.to_string(header=False))

    print("\nPrediction DataFrame:")
    print(df_predictions.head().to_string(index=False))

    print(f"\nFitted model saved: {JOBLIB_M_LOGISTIC_REGRESSION}")

    print("=" * 70)

    return model, df_evaluation, df_predictions


###############################################################################
# Main execution
###############################################################################

if __name__ == "__main__":

    model = initialise_model()
    df_train = pd.read_parquet(PARQUET_M_TRAIN)
    df_cv_results, df_cv_summary = cross_validate_model(model, df_train)
    model, df_evaluation, df_predictions = train_model(model)