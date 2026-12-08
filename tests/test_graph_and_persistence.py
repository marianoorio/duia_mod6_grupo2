"""Integration tests for TinyDB NoSQL persistence, Reflection verification, and LangGraph workflow."""

from __future__ import annotations

from preconsulta.graph import run_preconsulta, stream_preconsulta, verify_clinical_summary
from preconsulta.ml_service import get_ml_service
from preconsulta.persistence import SessionStore
from preconsulta.rag_service import get_rag_service
from preconsulta.schemas import (
    ClinicalSummary,
    PatientIntake,
    SummarySentence,
    validate_patient_intake,
)


def test_nosql_persistence_roundtrip(tmp_path):
    db_file = tmp_path / "test_sessions.json"
    store = SessionStore(db_path=db_file)

    sid = store.save_session(
        patient_id="P-0217",
        intake={"patient_id": "P-0217", "chief_complaint": "Fiebre"},
        validation={"is_valid_for_ml": True, "has_blocking_errors": False},
        ml_result={"probability": 0.91},
        rag_result={"evidence_status": "sufficient"},
        summary={"sentences": [], "pending_confirmations": []},
        verification={"passed": True},
        trace_steps=["validate_intake", "run_ml_prediction"],
    )
    loaded = store.get_session(sid)
    assert loaded is not None
    assert loaded["patient_id"] == "P-0217"
    assert loaded["physician_review"]["status"] == "pendiente"

    ok = store.update_physician_review(sid, status="revisado", comment="Coincido con el resumen.")
    assert ok is True
    updated = store.get_session(sid)
    assert updated["physician_review"]["status"] == "revisado"
    assert updated["physician_review"]["comment"] == "Coincido con el resumen."

    by_patient = store.list_sessions_by_patient("P-0217")
    assert len(by_patient) == 1


def test_citation_verifier_catches_hallucinated_note_and_diagnosis():
    intake = PatientIntake(
        patient_id="P-0388",
        chief_complaint="Tos seca",
        temperature=37.6,
        spo2=97,
        respiratory_rate=18,
        heart_rate=None,
        age=34,
        allergies="Ninguna",
    )
    val = validate_patient_intake(intake)
    ml = get_ml_service("hgb").predict_intake(intake)
    rag = get_rag_service().retrieve("P-0388", "Antecedentes de neumonía o EPOC")

    bad_summary = ClinicalSummary(
        sentences=[
            SummarySentence(
                text="El paciente tiene neumonía confirmada y antecedente N-9999-9999.",
                sources=["N-9999-9999"],
                inference=False,
            )
        ],
        pending_confirmations=[],
    )
    ver = verify_clinical_summary(bad_summary, intake, val, ml, rag)
    assert ver.passed is False
    assert "N-9999-9999" in ver.invalid_note_ids
    assert ver.no_diagnosis_claim is False
    assert ver.ml_probability_reproduced is False


def test_graph_end_to_end_blocked_valid_and_insufficient():
    # 1) Blocked out-of-range case
    blocked = PatientIntake(
        patient_id="P-0217",
        chief_complaint="Fiebre",
        temperature=3.76,
        spo2=150,
        respiratory_rate=22,
        heart_rate=90,
        age=67,
    )
    res_blocked = run_preconsulta(blocked, use_llm=False, persist=False)
    assert res_blocked["summary_mode"] == "blocked_clarification"
    assert res_blocked["ml_result"] is None
    assert res_blocked["rag_result"] is None
    assert "37.6" in res_blocked["clarification_response"]

    # 2) Valid high-risk case with both adapters
    valid = PatientIntake(
        patient_id="P-0217",
        chief_complaint="Tos con flema y fiebre alta",
        temperature=38.9,
        spo2=91,
        respiratory_rate=26,
        heart_rate=104,
        age=67,
        productive_cough=True,
        dyspnea=True,
        pleuritic_pain=True,
        copd=True,
        allergies=None,
    )
    for adapter in ("hgb", "logreg"):
        res_ok = run_preconsulta(valid, use_llm=False, persist=False, ml_adapter=adapter)
        assert res_ok["summary_mode"] == "offline_fallback"
        assert res_ok["verification"]["passed"] is True
        assert res_ok["rag_result"]["evidence_status"] == "sufficient"
        assert "N-2023-0412" in res_ok["verification"]["cited_note_ids"]

    # 3) Insufficient evidence case with missing heart_rate
    insuff = PatientIntake(
        patient_id="P-0388",
        chief_complaint="Tos seca hace 3 días",
        temperature=37.6,
        spo2=97,
        respiratory_rate=18,
        heart_rate=None,
        age=34,
        allergies="No sé",
    )
    res_ins = run_preconsulta(insuff, use_llm=False, persist=False)
    assert res_ins["rag_result"]["evidence_status"] == "insufficient"
    assert res_ins["verification"]["passed"] is True


def test_stream_preconsulta_yields_real_nodes():
    intake = PatientIntake(
        patient_id="P-0217",
        chief_complaint="Tos con flema y fiebre",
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
    nodes_seen = [node for node, _ in stream_preconsulta(intake, use_llm=False, persist=False)]
    assert nodes_seen == [
        "validate_intake",
        "run_ml_prediction",
        "retrieve_history",
        "generate_summary",
        "verify_citations",
        "persist_session",
    ]
