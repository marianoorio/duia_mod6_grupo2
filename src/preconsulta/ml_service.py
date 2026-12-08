"""Machine Learning predictors (Adapter pattern) and Explainability (TreeSHAP + Surrogate Tree)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd
import shap
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin

from preconsulta.config import (
    BASELINE_MODEL_PATH,
    METRICS_PATH,
    MODEL_PATH,
    SURROGATE_PATH,
    XGBOOST_MODEL_PATH,
    get_gemini_api_key,
    get_gemini_model,
    get_ml_adapter,
    get_ml_threshold,
)
from preconsulta.schemas import (
    BASE_FEATURE_COLUMNS,
    FEATURE_LABELS,
    MLPredictionResult,
    PatientIntake,
    ShapContribution,
    SurrogateRuleHit,
)

ENGINEERED_FEATURE_COLUMNS = [
    *BASE_FEATURE_COLUMNS,
    "symptom_score",
]

AVAILABLE_ML_ADAPTERS: dict[str, str] = {
    "hgb": "HistGradientBoosting + Feature Engineering + TreeSHAP (Principal)",
    "xgb": "XGBoost + Feature Engineering + TreeSHAP",
    "logreg": "Regresión Logística (Baseline lineal)",
    "gemini": "Gemini LLM (Decisión clínica zero-shot)",
}


@runtime_checkable
class PneumoniaPredictorAdapter(Protocol):
    """Adapter interface for swappable pneumonia risk predictors."""

    def predict_from_dict(
        self,
        features: dict[str, Any],
        threshold: float | None = None,
    ) -> MLPredictionResult:
        """Predict pneumonia risk from a raw feature dictionary."""
        ...

    def predict_intake(
        self,
        intake: PatientIntake,
        threshold: float | None = None,
    ) -> MLPredictionResult:
        """Predict pneumonia risk from a validated `PatientIntake` instance."""
        ...


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clinical feature engineering transformer (zero data leakage inside sklearn Pipeline)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ClinicalFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[BASE_FEATURE_COLUMNS].copy()
        for col in BASE_FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["symptom_score"] = (
            df["productive_cough"].fillna(0)
            + df["dyspnea"].fillna(0)
            + df["pleuritic_pain"].fillna(0)
        )
        return df[ENGINEERED_FEATURE_COLUMNS]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _intake_dict_to_df(features: dict[str, Any]) -> pd.DataFrame:
    row = {
        "temperature": features.get("temperature"),
        "spo2": features.get("spo2"),
        "respiratory_rate": features.get("respiratory_rate"),
        "heart_rate": features.get("heart_rate"),
        "age": features.get("age"),
        "productive_cough": int(bool(features.get("productive_cough", False))),
        "dyspnea": int(bool(features.get("dyspnea", False))),
        "pleuritic_pain": int(bool(features.get("pleuritic_pain", False))),
        "copd": int(bool(features.get("copd", False))),
    }
    return pd.DataFrame([row])


def _format_feature_condition(feature: str, op: str, threshold: float) -> str:
    meta = FEATURE_LABELS.get(feature, {"label": feature, "unit": "", "bool": False})
    label = meta["label"]
    if meta.get("bool"):
        return f"Sin {label.lower()}" if op == "<=" else f"Con {label.lower()}"
    unit = f" {meta['unit']}" if meta.get("unit") else ""
    val_str = f"{threshold:.1f}" if feature == "temperature" else f"{threshold:.0f}"
    return f"{label} {op} {val_str}{unit}"


def extract_surrogate_rule(
    surrogate_bundle: dict[str, Any],
    X_row: pd.DataFrame,
) -> SurrogateRuleHit:
    """Extract the exact decision-tree surrogate path activated for one patient."""
    tree_pipe = surrogate_bundle["pipeline"]
    feature_names: list[str] = surrogate_bundle["feature_names"]
    fidelity: float = surrogate_bundle["test_fidelity"]

    X_imp = tree_pipe.named_steps["imputer"].transform(X_row[feature_names])
    clf = tree_pipe.named_steps["tree"]
    tree_ = clf.tree_

    node_indicator = clf.decision_path(X_imp)
    leaf_id = int(clf.apply(X_imp)[0])
    node_ids = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    conditions: list[str] = []
    for node_id in node_ids:
        if node_id == leaf_id:
            break
        feat_idx = int(tree_.feature[node_id])
        feat_name = feature_names[feat_idx]
        thresh = float(tree_.threshold[node_id])
        val = float(X_imp[0, feat_idx])
        op = "≤" if val <= thresh else ">"
        conditions.append(_format_feature_condition(feat_name, op, thresh))

    counts = tree_.value[leaf_id][0]
    total_leaf = int(tree_.n_node_samples[leaf_id])
    leaf_prob = float(counts[1] / counts.sum()) if counts.sum() > 0 else 0.0
    pred_label = "neumonía" if leaf_prob >= 0.5 else "no neumonía"

    return SurrogateRuleHit(
        conditions=conditions,
        predicted_label=pred_label,
        leaf_probability=round(leaf_prob, 3),
        leaf_samples=total_leaf,
        tree_fidelity=round(fidelity, 3),
    )


def extract_all_surrogate_rules(surrogate_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all leaf rules from the global surrogate tree for the Explainability view."""
    clf = surrogate_bundle["pipeline"].named_steps["tree"]
    feature_names: list[str] = surrogate_bundle["feature_names"]
    tree_ = clf.tree_
    rules: list[dict[str, Any]] = []

    def recurse(node_id: int, conds: list[str]) -> None:
        left = int(tree_.children_left[node_id])
        right = int(tree_.children_right[node_id])
        if left == right:
            counts = tree_.value[node_id][0]
            prob = float(counts[1] / counts.sum()) if counts.sum() > 0 else 0.0
            rules.append(
                {
                    "conditions": conds,
                    "predicted_label": "neumonía" if prob >= 0.5 else "no neumonía",
                    "leaf_probability": round(prob, 3),
                    "samples": int(tree_.n_node_samples[node_id]),
                }
            )
            return
        feat_name = feature_names[int(tree_.feature[node_id])]
        thresh = float(tree_.threshold[node_id])
        recurse(left, [*conds, _format_feature_condition(feat_name, "≤", thresh)])
        recurse(right, [*conds, _format_feature_condition(feat_name, ">", thresh)])

    recurse(0, [])
    return rules


def _build_contributions(
    columns: list[str],
    row_values: pd.Series,
    weights: np.ndarray,
) -> list[ShapContribution]:
    contributions: list[ShapContribution] = []
    for idx, col in enumerate(columns):
        val = row_values[col]
        is_missing = bool(pd.isna(val))
        meta = FEATURE_LABELS.get(col, {"label": col, "bool": False})
        if is_missing:
            clean_val: float | bool | None = None
        elif meta.get("bool"):
            clean_val = bool(int(round(float(val))))
        else:
            clean_val = round(float(val), 2)

        contributions.append(
            ShapContribution(
                feature=col,
                label=meta["label"],
                value=clean_val,
                missing=is_missing,
                shap_value=round(float(weights[idx]), 4),
            )
        )
    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
    return contributions


class _TreeFEExplainerAdapter:
    """Shared adapter for tree-based FE pipelines with TreeSHAP + Surrogate explanations."""

    def __init__(self, model_path: Path, default_name: str, use_shap_explainer: bool = True) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `make train` first."
            )
        self.default_name = default_name
        self.model_bundle = joblib.load(model_path)
        self.pipeline = self.model_bundle["pipeline"]
        self.feature_engineer: ClinicalFeatureEngineer = self.pipeline.named_steps["fe"]
        self.gb_model = self.pipeline.named_steps["clf"]
        self.explainer = shap.TreeExplainer(self.gb_model) if use_shap_explainer else None
        self.surrogate_bundle = joblib.load(SURROGATE_PATH) if SURROGATE_PATH.exists() else None
        self.metrics: dict[str, Any] = (
            json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
        )

    def _compute_shap(self, eng_df: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Compute local TreeSHAP vector and expected log-odds value."""
        assert self.explainer is not None
        shap_vals_raw = self.explainer.shap_values(eng_df)
        if isinstance(shap_vals_raw, list):
            return (
                np.asarray(shap_vals_raw[1][0], dtype=float),
                float(np.asarray(self.explainer.expected_value[1]).ravel()[0]),
            )
        return (
            np.asarray(shap_vals_raw[0], dtype=float),
            float(np.asarray(self.explainer.expected_value).ravel()[0]),
        )

    def predict_from_dict(
        self,
        features: dict[str, Any],
        threshold: float | None = None,
    ) -> MLPredictionResult:
        thr = (
            float(threshold)
            if threshold is not None
            else float(self.model_bundle.get("threshold", get_ml_threshold()))
        )
        raw_df = _intake_dict_to_df(features)
        eng_df = self.feature_engineer.transform(raw_df)

        prob = float(self.gb_model.predict_proba(eng_df)[0, 1])
        shap_vec, expected_val = self._compute_shap(eng_df)

        contributions = _build_contributions(ENGINEERED_FEATURE_COLUMNS, eng_df.iloc[0], shap_vec)
        missing_feats = [
            FEATURE_LABELS[col]["label"]
            for col in BASE_FEATURE_COLUMNS
            if pd.isna(raw_df.iloc[0][col])
        ]
        surrogate_hit = (
            extract_surrogate_rule(self.surrogate_bundle, raw_df)
            if self.surrogate_bundle is not None
            else None
        )

        return MLPredictionResult(
            model_name=self.model_bundle.get("model_name", self.default_name),
            probability=round(prob, 4),
            threshold=thr,
            above_threshold=prob >= thr,
            base_probability=round(_sigmoid(expected_val), 4),
            shap_contributions=contributions,
            top_factors=contributions[:4],
            surrogate_rule=surrogate_hit,
            missing_model_features=missing_feats,
        )

    def predict_intake(
        self,
        intake: PatientIntake,
        threshold: float | None = None,
    ) -> MLPredictionResult:
        return self.predict_from_dict(intake.model_dump(), threshold=threshold)

    def get_all_surrogate_rules(self) -> list[dict[str, Any]]:
        if self.surrogate_bundle is None:
            return []
        return extract_all_surrogate_rules(self.surrogate_bundle)


class HGBPredictorAdapter(_TreeFEExplainerAdapter):
    """Adapter for HistGradientBoosting + Feature Engineering + local TreeSHAP."""

    def __init__(self) -> None:
        super().__init__(MODEL_PATH, "HistGradientBoosting + Feature Engineering")


class XGBPredictorAdapter(_TreeFEExplainerAdapter):
    """Adapter for XGBoost + Feature Engineering + native XGBoost TreeSHAP."""

    def __init__(self) -> None:
        super().__init__(XGBOOST_MODEL_PATH, "XGBoost + Feature Engineering", use_shap_explainer=False)

    def _compute_shap(self, eng_df: pd.DataFrame) -> tuple[np.ndarray, float]:
        import xgboost as xgb

        contribs = self.gb_model.get_booster().predict(xgb.DMatrix(eng_df), pred_contribs=True)[0]
        return np.asarray(contribs[:-1], dtype=float), float(contribs[-1])


class LogRegPredictorAdapter:
    """Adapter for the baseline Logistic Regression pipeline with linear log-odds contributions."""

    def __init__(self) -> None:
        if not BASELINE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Baseline model not found at {BASELINE_MODEL_PATH}. Run `make train` first."
            )
        self.model_bundle = joblib.load(BASELINE_MODEL_PATH)
        self.pipeline = self.model_bundle["pipeline"]

    def predict_from_dict(
        self,
        features: dict[str, Any],
        threshold: float | None = None,
    ) -> MLPredictionResult:
        thr = (
            float(threshold)
            if threshold is not None
            else float(self.model_bundle.get("threshold", get_ml_threshold()))
        )
        raw_df = _intake_dict_to_df(features)

        prob = float(self.pipeline.predict_proba(raw_df[BASE_FEATURE_COLUMNS])[0, 1])

        # Exact linear log-odds decomposition: coef_i * x_scaled_i
        x_imp = self.pipeline.named_steps["imputer"].transform(raw_df[BASE_FEATURE_COLUMNS])
        x_scaled = self.pipeline.named_steps["scaler"].transform(x_imp)
        clf = self.pipeline.named_steps["clf"]
        contrib_vec = clf.coef_[0] * x_scaled[0]
        base_prob = _sigmoid(float(clf.intercept_[0]))

        contributions = _build_contributions(BASE_FEATURE_COLUMNS, raw_df.iloc[0], contrib_vec)
        missing_feats = [
            FEATURE_LABELS[col]["label"]
            for col in BASE_FEATURE_COLUMNS
            if pd.isna(raw_df.iloc[0][col])
        ]

        return MLPredictionResult(
            model_name=self.model_bundle.get("model_name", "Logistic Regression (Baseline)"),
            probability=round(prob, 4),
            threshold=thr,
            above_threshold=prob >= thr,
            base_probability=round(base_prob, 4),
            shap_contributions=contributions,
            top_factors=contributions[:4],
            surrogate_rule=None,
            missing_model_features=missing_feats,
        )

    def predict_intake(
        self,
        intake: PatientIntake,
        threshold: float | None = None,
    ) -> MLPredictionResult:
        return self.predict_from_dict(intake.model_dump(), threshold=threshold)


class _GeminiFactor(BaseModel):
    feature: str = Field(description="Feature key from BASE_FEATURE_COLUMNS or clinical factor name.")
    impact_score: float = Field(description="Signed estimated impact on pneumonia risk (-2.0 to +2.0).")


class _GeminiClinicalDecision(BaseModel):
    probability: float = Field(ge=0.0, le=1.0, description="Estimated probability of pneumonia within 72h.")
    factors: list[_GeminiFactor] = Field(default_factory=list, max_length=4)


class GeminiPredictorAdapter:
    """Optional zero-shot clinical risk estimator backed by Google Gemini."""

    DEFAULT_THRESHOLD = 0.50

    def __init__(self) -> None:
        api_key = get_gemini_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = f"Gemini ({get_gemini_model()})"
        self.llm = ChatGoogleGenerativeAI(
            model=get_gemini_model(),
            google_api_key=api_key,
            timeout=10.0,
            max_retries=0,
        )

    def predict_from_dict(
        self,
        features: dict[str, Any],
        threshold: float | None = None,
    ) -> MLPredictionResult:
        thr = float(threshold) if threshold is not None else self.DEFAULT_THRESHOLD
        raw_df = _intake_dict_to_df(features)
        row = raw_df.iloc[0]
        missing_feats = [
            FEATURE_LABELS[col]["label"]
            for col in BASE_FEATURE_COLUMNS
            if pd.isna(row[col])
        ]
        payload = {col: (None if pd.isna(row[col]) else float(row[col])) for col in BASE_FEATURE_COLUMNS}
        if features.get("chief_complaint"):
            payload["chief_complaint"] = features["chief_complaint"]
        if features.get("symptoms_text"):
            payload["symptoms_text"] = features["symptoms_text"]

        prompt = (
            "Sos un asistente de triage clínico (fines académicos). Estimá la probabilidad (0.0 a 1.0) "
            "de neumonía confirmable en 72h a partir de estos datos estructurados y mencioná hasta 4 factores clave:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        decision: _GeminiClinicalDecision = self.llm.with_structured_output(_GeminiClinicalDecision).invoke(prompt)
        prob = max(0.0, min(1.0, float(decision.probability)))

        contribs: list[ShapContribution] = []
        for f in decision.factors[:4]:
            meta = FEATURE_LABELS.get(f.feature, {"label": f.feature, "unit": ""})
            raw_val = row[f.feature] if f.feature in raw_df.columns else None
            is_miss = raw_val is None or pd.isna(raw_val)
            contribs.append(
                ShapContribution(
                    feature=f.feature,
                    label=meta["label"],
                    value=None if is_miss else round(float(raw_val), 2),
                    missing=is_miss,
                    shap_value=round(float(f.impact_score), 4),
                    direction="aumenta_riesgo" if f.impact_score >= 0 else "disminuye_riesgo",
                )
            )

        return MLPredictionResult(
            model_name=self.model_name,
            probability=round(prob, 4),
            threshold=thr,
            above_threshold=prob >= thr,
            base_probability=0.2436,
            shap_contributions=contribs,
            top_factors=contribs,
            surrogate_rule=None,
            missing_model_features=missing_feats,
        )

    def predict_intake(
        self,
        intake: PatientIntake,
        threshold: float | None = None,
    ) -> MLPredictionResult:
        return self.predict_from_dict(intake.model_dump(), threshold=threshold)


# Backwards-compatible alias
PneumoniaMLService = HGBPredictorAdapter

_ADAPTER_CACHE: dict[str, PneumoniaPredictorAdapter] = {}


def get_ml_service(adapter_name: str | None = None) -> PneumoniaPredictorAdapter:
    """Factory returning a cached `PneumoniaPredictorAdapter` (`hgb`, `xgb`, `logreg`, or `gemini`)."""
    name = (adapter_name or get_ml_adapter()).strip().lower()
    if name not in AVAILABLE_ML_ADAPTERS:
        raise ValueError(
            f"Unknown ML adapter '{name}'. Available adapters: {list(AVAILABLE_ML_ADAPTERS)}"
        )
    if name not in _ADAPTER_CACHE:
        if name == "hgb":
            _ADAPTER_CACHE[name] = HGBPredictorAdapter()
        elif name == "xgb":
            _ADAPTER_CACHE[name] = XGBPredictorAdapter()
        elif name == "logreg":
            _ADAPTER_CACHE[name] = LogRegPredictorAdapter()
        elif name == "gemini":
            _ADAPTER_CACHE[name] = GeminiPredictorAdapter()
    return _ADAPTER_CACHE[name]
