"""Unit and integration tests for ML pipeline, SHAP explainability, surrogate rules, and fairness metrics."""

import json

import pytest

from preconsulta.config import METRICS_PATH
from preconsulta.ml_service import (
    ClinicalFeatureEngineer,
    PneumoniaPredictorAdapter,
    get_ml_service,
)
from preconsulta.schemas import PatientIntake


def test_feature_engineer_computes_symptom_score_and_preserves_nan():
    import pandas as pd

    fe = ClinicalFeatureEngineer()
    df = pd.DataFrame(
        [
            {
                "temperature": 38.5,
                "spo2": 92,
                "respiratory_rate": 24,
                "heart_rate": None,
                "age": 60,
                "productive_cough": 1,
                "dyspnea": 1,
                "pleuritic_pain": 0,
                "copd": 1,
            }
        ]
    )
    out = fe.transform(df)
    assert out.iloc[0]["symptom_score"] == 2
    assert pd.isna(out.iloc[0]["heart_rate"])


def test_ml_prediction_shap_and_surrogate():
    ml = get_ml_service()
    high_risk = PatientIntake(
        patient_id="P-0217",
        chief_complaint="Tos productiva y fiebre",
        temperature=38.9,
        spo2=91,
        respiratory_rate=26,
        heart_rate=104,
        age=67,
        productive_cough=True,
        dyspnea=True,
        pleuritic_pain=True,
        copd=True,
    )
    low_risk = PatientIntake(
        patient_id="P-0388",
        chief_complaint="Tos seca leve",
        temperature=37.4,
        spo2=98,
        respiratory_rate=16,
        heart_rate=None,
        age=34,
    )
    r_high = ml.predict_intake(high_risk)
    r_low = ml.predict_intake(low_risk)

    assert r_high.probability > r_low.probability
    assert r_high.above_threshold is True
    assert r_low.above_threshold is False
    assert len(r_high.shap_contributions) == 10
    assert len(r_high.top_factors) == 4
    assert r_high.surrogate_rule is not None
    assert "Frec. cardíaca" in r_low.missing_model_features


def test_metrics_report_contains_fairness_and_subgroups():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert "fairness_test" in metrics
    assert "subgroups_test" in metrics
    assert "sex" in metrics["fairness_test"]
    assert "age_group" in metrics["fairness_test"]
    assert metrics["surrogate_tree"]["test_fidelity_vs_model"] > 0.70


def test_ml_adapter_pattern_supports_hgb_and_logreg():
    intake = PatientIntake(
        patient_id="P-0217",
        chief_complaint="Tos productiva y fiebre",
        temperature=38.9,
        spo2=91,
        respiratory_rate=26,
        heart_rate=104,
        age=67,
        productive_cough=True,
        dyspnea=True,
        pleuritic_pain=True,
        copd=True,
    )
    hgb = get_ml_service("hgb")
    xgb = get_ml_service("xgb")
    logreg = get_ml_service("logreg")

    assert isinstance(hgb, PneumoniaPredictorAdapter)
    assert isinstance(xgb, PneumoniaPredictorAdapter)
    assert isinstance(logreg, PneumoniaPredictorAdapter)

    res_hgb = hgb.predict_intake(intake)
    res_xgb = xgb.predict_intake(intake)
    res_lr = logreg.predict_intake(intake)

    assert res_hgb.above_threshold is True
    assert res_xgb.above_threshold is True
    assert res_lr.above_threshold is True
    assert "XGBoost" in res_xgb.model_name
    assert len(res_xgb.shap_contributions) == 10
    assert "Logistic Regression" in res_lr.model_name
    assert len(res_lr.shap_contributions) == 9
    assert res_lr.threshold == pytest.approx(0.24, abs=0.05)

    with pytest.raises(ValueError, match="Unknown ML adapter"):
        get_ml_service("nonexistent")


def test_gemini_adapter_requires_api_key_when_unconfigured(monkeypatch):
    from preconsulta.ml_service import GeminiPredictorAdapter

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiPredictorAdapter()
