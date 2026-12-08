"""Validation schemas and deterministic physiological intake checks."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

from preconsulta.schemas.patient import PatientIntake

# Valid physiological ranges for deterministic intake validation
CLINICAL_RANGES: dict[str, tuple[float, float, str]] = {
    "temperature": (34.0, 42.0, "°C"),
    "spo2": (70.0, 100.0, "%"),
    "respiratory_rate": (8.0, 60.0, "rpm"),
    "heart_rate": (30.0, 220.0, "lpm"),
    "age": (18.0, 110.0, "años"),
}

REQUIRED_CORE_SIGNS = ("temperature", "spo2", "respiratory_rate", "age")

FIELD_DISPLAY_NAMES = {
    "patient_id": "ID de paciente",
    "temperature": "Temperatura",
    "spo2": "Saturación SpO₂",
    "respiratory_rate": "Frecuencia respiratoria",
    "heart_rate": "Frecuencia cardíaca",
    "age": "Edad",
    "allergies": "Alergias a medicamentos",
    "chief_complaint": "Motivo de consulta",
}


class ValidationIssue(BaseModel):
    """Issue detected while validating a single intake field."""

    field: str
    status: Literal["valid", "corrected", "missing", "error"]
    received_value: str | None = None
    message: str
    suggestion: float | None = None


class ValidationResult(BaseModel):
    """Structured result of deterministic clinical intake validation."""

    is_valid_for_ml: bool
    has_blocking_errors: bool
    blocking_errors: list[ValidationIssue] = Field(default_factory=list)
    missing_fields: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    clarification_message: str | None = None


def validate_numeric_field(field_name: str, value: float | int | None) -> ValidationIssue:
    """Validate a numeric clinical variable against physiological ranges and suggest decimal fixes."""
    display = FIELD_DISPLAY_NAMES.get(field_name, field_name)
    lo, hi, unit = CLINICAL_RANGES[field_name]

    if value is None:
        return ValidationIssue(
            field=display,
            status="missing",
            received_value=None,
            message=f"No se registró {display.lower()}; se informará como dato faltante.",
        )

    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return ValidationIssue(
            field=display,
            status="error",
            received_value=str(value),
            message=f"Valor numérico inválido para {display.lower()} ({lo:g}–{hi:g} {unit}).",
        )

    if num < lo or num > hi:
        suggestion: float | None = None
        # Clinical heuristic: decimal point typo in temperature (e.g., 3.76 -> 37.6 °C or 376 -> 37.6 °C)
        if field_name == "temperature" and lo <= num * 10 <= hi:
            suggestion = round(num * 10, 1)
        elif field_name == "temperature" and lo <= num / 10 <= hi:
            suggestion = round(num / 10, 1)

        msg = f"Valor {num:g} {unit} fuera de rango fisiológico ({lo:g}–{hi:g} {unit})."
        if suggestion is not None:
            msg += f" ¿Quisiste decir {suggestion:.1f} {unit}?"

        return ValidationIssue(
            field=display,
            status="error",
            received_value=str(value),
            message=msg,
            suggestion=suggestion,
        )

    return ValidationIssue(
        field=display,
        status="valid",
        received_value=f"{num:g} {unit}",
        message="Dentro de rango esperado.",
    )


def validate_patient_intake(intake: PatientIntake) -> ValidationResult:
    """Validate all patient-declared fields before running the ML classifier."""
    blocking_errors: list[ValidationIssue] = []
    missing_fields: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if not intake.patient_id or not intake.patient_id.strip():
        blocking_errors.append(
            ValidationIssue(
                field=FIELD_DISPLAY_NAMES["patient_id"],
                status="error",
                received_value="",
                message="Debe seleccionar un identificador de paciente válido.",
            )
        )

    if not intake.chief_complaint or not intake.chief_complaint.strip():
        blocking_errors.append(
            ValidationIssue(
                field=FIELD_DISPLAY_NAMES["chief_complaint"],
                status="error",
                received_value="",
                message="Debe indicar un motivo de consulta breve.",
            )
        )

    for key in ("temperature", "spo2", "respiratory_rate", "heart_rate", "age"):
        val = getattr(intake, key)
        issue = validate_numeric_field(key, val)
        if issue.status == "error":
            blocking_errors.append(issue)
        elif issue.status == "missing":
            missing_fields.append(issue)
            if key in REQUIRED_CORE_SIGNS:
                warnings.append(
                    ValidationIssue(
                        field=issue.field,
                        status="missing",
                        message=f"Falta {issue.field.lower()} (variable relevante para el clasificador).",
                    )
                )

    allerg = (intake.allergies or "").strip().lower()
    if not allerg or allerg in {"no se", "no sé", "desconoce", "ns/nc", "no sabe"}:
        missing_fields.append(
            ValidationIssue(
                field=FIELD_DISPLAY_NAMES["allergies"],
                status="missing",
                received_value=intake.allergies,
                message="Alergias a medicamentos: el paciente desconoce o no lo informó.",
            )
        )

    missing_core_count = sum(1 for key in REQUIRED_CORE_SIGNS if getattr(intake, key) is None)
    if missing_core_count >= 3:
        blocking_errors.append(
            ValidationIssue(
                field="Signos vitales",
                status="error",
                message="Faltan demasiados signos vitales clave para ejecutar el clasificador con seguridad.",
            )
        )

    has_blocking = len(blocking_errors) > 0
    clarification: str | None = None
    if has_blocking:
        lines = [f"- **{e.field}**: {e.message}" for e in blocking_errors]
        clarification = (
            "Se detectaron datos fuera de rango o incompletos que requieren aclaración antes de ejecutar "
            "el clasificador y generar el resumen clínico:\n" + "\n".join(lines)
        )

    return ValidationResult(
        is_valid_for_ml=not has_blocking,
        has_blocking_errors=has_blocking,
        blocking_errors=blocking_errors,
        missing_fields=missing_fields,
        warnings=warnings,
        clarification_message=clarification,
    )
