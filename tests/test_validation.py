"""Unit tests for deterministic clinical intake validation."""

from preconsulta.schemas import PatientIntake, validate_numeric_field, validate_patient_intake


def test_validation_detects_decimal_typos_and_blocks():
    intake = PatientIntake(
        patient_id="P-0217",
        chief_complaint="Tos y fiebre",
        temperature=3.76,
        spo2=150,
        respiratory_rate=18,
        heart_rate=84,
        age=67,
    )
    res = validate_patient_intake(intake)
    assert res.has_blocking_errors is True
    assert res.is_valid_for_ml is False
    assert len(res.blocking_errors) == 2

    temp_err = [e for e in res.blocking_errors if e.field == "Temperatura"][0]
    assert temp_err.suggestion == 37.6
    assert "37.6" in res.clarification_message


def test_validation_detects_missing_decimal_point_high_temp():
    issue = validate_numeric_field("temperature", 384)
    assert issue.status == "error"
    assert issue.suggestion == 38.4


def test_validation_rejects_nan_and_inf():
    assert validate_numeric_field("temperature", float("nan")).status == "error"
    assert validate_numeric_field("spo2", float("inf")).status == "error"


def test_validation_allows_missing_heart_rate_and_allergies():
    intake = PatientIntake(
        patient_id="P-0388",
        chief_complaint="Tos seca hace 3 días",
        temperature=37.6,
        spo2=97,
        respiratory_rate=18,
        heart_rate=None,
        age=34,
        allergies="No sé",
    )
    res = validate_patient_intake(intake)
    assert res.has_blocking_errors is False
    assert res.is_valid_for_ml is True
    missing_names = {m.field for m in res.missing_fields}
    assert "Frecuencia cardíaca" in missing_names
    assert "Alergias a medicamentos" in missing_names


def test_validation_accepts_known_none_allergies():
    intake = PatientIntake(
        patient_id="P-0388",
        chief_complaint="Tos seca hace 3 días",
        temperature=37.6,
        spo2=97,
        respiratory_rate=18,
        heart_rate=80,
        age=34,
        allergies="Ninguna",
    )
    res = validate_patient_intake(intake)
    assert res.has_blocking_errors is False
    assert res.missing_fields == []


def test_validation_blocks_when_too_many_core_signs_missing_or_empty_complaint():
    intake = PatientIntake(
        patient_id="",
        chief_complaint="   ",
        temperature=None,
        spo2=None,
        respiratory_rate=None,
        age=50,
    )
    res = validate_patient_intake(intake)
    assert res.has_blocking_errors is True
    assert res.is_valid_for_ml is False
    error_fields = {e.field for e in res.blocking_errors}
    assert {"ID de paciente", "Motivo de consulta", "Signos vitales"} <= error_fields
