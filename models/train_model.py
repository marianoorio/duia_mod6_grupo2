"""Train the pneumonia classifier (HistGradientBoosting + Feature Engineering),
calibrate the clinical threshold without data leakage, and compute XAI + fairness metrics.

Usage:
    make train
    uv run python models/train_model.py
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preconsulta.config import (
    BASELINE_MODEL_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    SURROGATE_PATH,
    XGBOOST_MODEL_PATH,
)
from preconsulta.data_utils import get_dataset_path
from preconsulta.ml_service import ClinicalFeatureEngineer, ENGINEERED_FEATURE_COLUMNS
from preconsulta.schemas import BASE_FEATURE_COLUMNS

SEED = 42
DEFAULT_THRESHOLD = 0.50


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute binary classification and calibration metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    sel_rate = float(y_pred.mean()) if len(y_pred) > 0 else 0.0

    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_vpp": round(ppv, 4),
        "sensitivity_recall": round(sens, 4),
        "specificity": round(spec, 4),
        "fnr": round(fnr, 4),
        "fpr": round(fpr, 4),
        "selection_rate": round(sel_rate, 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def compute_subgroup_and_fairness(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    """Evaluate subgroup performance and formal fairness gaps across sex and age bands."""
    groups: dict[str, pd.Series] = {
        "Todos": pd.Series(True, index=df_test.index),
        "Femenino": df_test["sex"] == "F",
        "Masculino": df_test["sex"] == "M",
        "Menos de 40": df_test["age"] < 40,
        "40 a 64": (df_test["age"] >= 40) & (df_test["age"] < 65),
        "65 o más": df_test["age"] >= 65,
    }
    subgroups: dict[str, dict[str, Any]] = {}
    for name, mask in groups.items():
        idx = mask.to_numpy()
        subgroups[name] = compute_classification_metrics(y_true[idx], y_prob[idx], threshold=threshold)

    def fairness_for(group_names: list[str]) -> dict[str, float]:
        tprs = [subgroups[g]["sensitivity_recall"] for g in group_names]
        fprs = [subgroups[g]["fpr"] for g in group_names]
        sels = [subgroups[g]["selection_rate"] for g in group_names]
        tpr_diff = max(tprs) - min(tprs)
        fpr_diff = max(fprs) - min(fprs)
        return {
            "demographic_parity_difference": round(float(max(sels) - min(sels)), 4),
            "equalized_odds_difference": round(float(max(tpr_diff, fpr_diff)), 4),
            "tpr_difference": round(float(tpr_diff), 4),
            "fpr_difference": round(float(fpr_diff), 4),
        }

    fairness = {
        "sex": fairness_for(["Femenino", "Masculino"]),
        "age_group": fairness_for(["Menos de 40", "40 a 64", "65 o más"]),
    }
    return subgroups, fairness


def find_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Find the probability threshold maximizing Youden's J (Sensitivity + Specificity - 1)."""
    best_thr = 0.50
    best_j = -1.0
    for thr in np.linspace(0.15, 0.65, 51):
        m = compute_classification_metrics(y_true, y_prob, threshold=float(thr))
        j = m["sensitivity_recall"] + m["specificity"] - 1.0
        if j > best_j:
            best_j = j
            best_thr = round(float(thr), 2)
    return best_thr, round(float(best_j), 4)


def main() -> None:
    dataset_path = get_dataset_path()
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run `make data-unzip` or `make data` first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    X_all = df[BASE_FEATURE_COLUMNS + ["sex"]].copy()
    y_all = df["pneumonia_72h"].to_numpy()

    # Stratified 80/20 split BEFORE any preprocessing (prevents data leakage)
    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.20,
        stratify=y_all,
        random_state=SEED,
    )
    X_train = X_train_full[BASE_FEATURE_COLUMNS].copy()
    X_test = X_test_full[BASE_FEATURE_COLUMNS].copy()

    # 1) Simple baseline: Logistic Regression on raw features
    baseline_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    baseline_prob = baseline_pipe.predict_proba(X_test)[:, 1]
    baseline_metrics_050 = compute_classification_metrics(y_test, baseline_prob, threshold=DEFAULT_THRESHOLD)

    # 2) Main model: Clinical Feature Engineering + HistGradientBoosting (native NaN handling)
    hgb_pipe = Pipeline(
        [
            ("fe", ClinicalFeatureEngineer()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    random_state=SEED,
                    early_stopping=True,
                ),
            ),
        ]
    )

    param_dist = {
        "clf__max_iter": [120, 180, 250],
        "clf__max_depth": [3, 4, 5],
        "clf__learning_rate": [0.03, 0.05, 0.08],
        "clf__min_samples_leaf": [15, 25, 40],
        "clf__l2_regularization": [0.0, 0.5, 1.5],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Calibrate baseline LogReg threshold strictly on train OOF predictions
    logreg_oof = cross_val_predict(baseline_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    logreg_threshold, logreg_oof_j = find_youden_threshold(y_train, logreg_oof)
    baseline_metrics_calibrated = compute_classification_metrics(y_test, baseline_prob, threshold=logreg_threshold)
    baseline_metrics_calibrated["threshold"] = logreg_threshold
    baseline_metrics_calibrated["oof_youden_j"] = logreg_oof_j

    search = RandomizedSearchCV(
        estimator=hgb_pipe,
        param_distributions=param_dist,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=SEED,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_pipe: Pipeline = search.best_estimator_

    # Calibrate clinical threshold strictly on train out-of-fold predictions (zero test leakage)
    oof_probs = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    clinical_threshold, oof_youden_j = find_youden_threshold(y_train, oof_probs)

    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    metrics_050 = compute_classification_metrics(y_test, test_prob, threshold=DEFAULT_THRESHOLD)
    metrics_clinical = compute_classification_metrics(y_test, test_prob, threshold=clinical_threshold)

    subgroups_050, fairness_050 = compute_subgroup_and_fairness(
        X_test_full, y_test, test_prob, threshold=DEFAULT_THRESHOLD
    )
    subgroups_clinical, fairness_clinical = compute_subgroup_and_fairness(
        X_test_full, y_test, test_prob, threshold=clinical_threshold
    )

    # Global Permutation Feature Importance on test
    X_test_eng = best_pipe.named_steps["fe"].transform(X_test)
    perm = permutation_importance(
        best_pipe.named_steps["clf"],
        X_test_eng,
        y_test,
        scoring="roc_auc",
        n_repeats=8,
        random_state=SEED,
        n_jobs=1,
    )
    feat_importances = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(ENGINEERED_FEATURE_COLUMNS, perm.importances_mean),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # 3) XGBoost + Clinical Feature Engineering (native NaN handling)
    xgb_pipe = Pipeline(
        [
            ("fe", ClinicalFeatureEngineer()),
            (
                "clf",
                XGBClassifier(
                    eval_metric="logloss",
                    random_state=SEED,
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_param_dist = {
        "clf__n_estimators": [120, 180, 250],
        "clf__max_depth": [3, 4, 5],
        "clf__learning_rate": [0.03, 0.05, 0.08],
        "clf__min_child_weight": [5, 10, 20],
        "clf__subsample": [0.8, 1.0],
        "clf__reg_lambda": [1.0, 2.0, 5.0],
    }
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=xgb_param_dist,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=SEED,
        n_jobs=1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    best_xgb_pipe: Pipeline = xgb_search.best_estimator_
    xgb_oof_probs = cross_val_predict(best_xgb_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    xgb_threshold, xgb_oof_j = find_youden_threshold(y_train, xgb_oof_probs)
    xgb_test_prob = best_xgb_pipe.predict_proba(X_test)[:, 1]
    xgb_metrics = compute_classification_metrics(y_test, xgb_test_prob, threshold=xgb_threshold)
    xgb_subgroups, xgb_fairness = compute_subgroup_and_fairness(X_test_full, y_test, xgb_test_prob, threshold=xgb_threshold)
    best_xgb_params = {k.replace("clf__", ""): v for k, v in xgb_search.best_params_.items()}
    xgb_model_name = (
        f"XGBoost (depth {best_xgb_params['max_depth']}, lr {best_xgb_params['learning_rate']}) "
        "+ Feature Engineering"
    )

    # 4) Interpretable global surrogate tree (approximating classifier decisions at clinical threshold)
    y_train_pred = (best_pipe.predict_proba(X_train)[:, 1] >= clinical_threshold).astype(int)
    y_test_pred = (test_prob >= clinical_threshold).astype(int)

    surrogate_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("tree", DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=SEED)),
        ]
    )
    surrogate_pipe.fit(X_train[BASE_FEATURE_COLUMNS], y_train_pred)
    surr_test_pred = surrogate_pipe.predict(X_test[BASE_FEATURE_COLUMNS])
    surrogate_fidelity = float(accuracy_score(y_test_pred, surr_test_pred))

    best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    model_name = (
        f"HistGradientBoosting (depth {best_params['max_depth']}, lr {best_params['learning_rate']}) "
        "+ Feature Engineering"
    )
    joblib.dump(
        {
            "pipeline": baseline_pipe,
            "model_name": "Logistic Regression (Baseline)",
            "threshold": logreg_threshold,
            "default_threshold": DEFAULT_THRESHOLD,
            "base_features": BASE_FEATURE_COLUMNS,
        },
        BASELINE_MODEL_PATH,
    )
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": model_name,
            "best_params": best_params,
            "threshold": clinical_threshold,
            "default_threshold": DEFAULT_THRESHOLD,
            "base_features": BASE_FEATURE_COLUMNS,
            "engineered_features": ENGINEERED_FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )
    joblib.dump(
        {
            "pipeline": best_xgb_pipe,
            "model_name": xgb_model_name,
            "best_params": best_xgb_params,
            "threshold": xgb_threshold,
            "default_threshold": DEFAULT_THRESHOLD,
            "base_features": BASE_FEATURE_COLUMNS,
            "engineered_features": ENGINEERED_FEATURE_COLUMNS,
        },
        XGBOOST_MODEL_PATH,
    )
    joblib.dump(
        {
            "pipeline": surrogate_pipe,
            "feature_names": BASE_FEATURE_COLUMNS,
            "threshold": clinical_threshold,
            "test_fidelity": round(surrogate_fidelity, 4),
        },
        SURROGATE_PATH,
    )

    report = {
        "dataset": {
            "path": str(dataset_path.relative_to(PROJECT_ROOT)),
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "target": "pneumonia_72h (X-ray confirmed pneumonia within 72h)",
            "prevalence_total": round(float(y_all.mean()), 4),
            "heart_rate_missing_rate": round(float(df["heart_rate"].isna().mean()), 4),
        },
        "threshold": clinical_threshold,
        "threshold_calibration": {
            "method": "Youden index (Sensitivity + Specificity - 1) on train OOF predictions (zero data leakage)",
            "default_threshold": DEFAULT_THRESHOLD,
            "clinical_threshold": clinical_threshold,
            "oof_youden_j": oof_youden_j,
        },
        "baseline_logistic_regression": baseline_metrics_calibrated,
        "baseline_logistic_regression_at_050": baseline_metrics_050,
        "gradient_boosting_final": {
            "model_name": model_name,
            "threshold": clinical_threshold,
            "cv_roc_auc_mean": round(float(search.best_score_), 4),
            "best_params": best_params,
            "test_metrics": metrics_clinical,
            "test_metrics_at_050": metrics_050,
            "permutation_importances_auroc": feat_importances,
        },
        "xgboost": {
            "model_name": xgb_model_name,
            "threshold": xgb_threshold,
            "oof_youden_j": xgb_oof_j,
            "cv_roc_auc_mean": round(float(xgb_search.best_score_), 4),
            "best_params": best_xgb_params,
            "test_metrics": xgb_metrics,
            "subgroups_test": xgb_subgroups,
            "fairness_test": xgb_fairness,
        },
        "surrogate_tree": {
            "max_depth": 3,
            "threshold_imitated": clinical_threshold,
            "test_fidelity_vs_model": round(surrogate_fidelity, 4),
        },
        "subgroups_test": subgroups_clinical,
        "subgroups_test_at_050": subgroups_050,
        "fairness_test": fairness_clinical,
        "fairness_test_at_050": fairness_050,
        "test_predictions_for_interactive_ui": {
            "y_true": [int(v) for v in y_test],
            "y_prob": [round(float(v), 4) for v in test_prob],
            "xgb_y_prob": [round(float(v), 4) for v in xgb_test_prob],
            "baseline_y_prob": [round(float(v), 4) for v in baseline_prob],
            "sex": [str(v) for v in X_test_full["sex"].tolist()],
            "age": [int(v) for v in X_test_full["age"].tolist()],
        },
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Model saved to: {MODEL_PATH}")
    print(f"  - Calibrated clinical threshold (train OOF Youden): {clinical_threshold:.2f} (J={oof_youden_j:.4f})")
    print(
        f"  - Baseline LogReg (@0.50) Test AUROC: {baseline_metrics_050['auroc']:.4f} "
        f"| F1: {baseline_metrics_050['f1']:.4f}"
    )
    print(
        f"  - HGB + FE @ 0.50 (default)    -> AUROC: {metrics_050['auroc']:.4f} | "
        f"Sens: {metrics_050['sensitivity_recall']:.4f} | Spec: {metrics_050['specificity']:.4f} "
        f"| <40 FNR: {subgroups_050['Menos de 40']['fnr']:.4f}"
    )
    print(
        f"  - HGB + FE @ {clinical_threshold:.2f} (calibrated) -> AUROC: {metrics_clinical['auroc']:.4f} | "
        f"Sens: {metrics_clinical['sensitivity_recall']:.4f} | Spec: {metrics_clinical['specificity']:.4f} "
        f"| <40 FNR: {subgroups_clinical['Menos de 40']['fnr']:.4f}"
    )
    print(
        f"  - Fairness @ {clinical_threshold:.2f} | Sex EqOdds={fairness_clinical['sex']['equalized_odds_difference']:.4f}, "
        f"Age EqOdds={fairness_clinical['age_group']['equalized_odds_difference']:.4f}"
    )
    print(f"  - Surrogate tree test fidelity: {surrogate_fidelity:.1%}")


if __name__ == "__main__":
    main()
