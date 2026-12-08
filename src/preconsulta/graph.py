"""LangGraph orchestration for the Pneumonia Pre-Consultation Assistant.

StateGraph workflow:
  START
    -> validate_intake
       ├─[blocking error / out of range]─> request_clarification -> persist_session -> END
       └─[valid for ML]──────────────────> run_ml_prediction
                                             -> retrieve_history (Agentic RAG with adaptive 2nd query)
                                             -> generate_summary (Groq LLM Structured Output or offline fallback)
                                             -> verify_citations (Reflection / citation audit)
                                                ├─[failed & retries < max]─> generate_summary
                                                └─[passed or max retries]──> persist_session -> END

CLI demo usage:
    make demo
    uv run python -m preconsulta.graph --offline
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from preconsulta.config import (
    get_groq_api_key,
    get_groq_model,
    get_rag_threshold,
)
from preconsulta.persistence import SessionStore
from preconsulta.schemas import (
    ChatExtractionUpdate,
    CitationVerificationResult,
    ClinicalSummary,
    MLPredictionResult,
    PatientIntake,
    RAGRetrievalResult,
    SummarySentence,
    ValidationResult,
)
from preconsulta.tools import (
    predict_pneumonia_risk_tool,
    search_patient_history_tool,
    validate_patient_data_tool,
)


class PreconsultaState(TypedDict, total=False):
    """Shared LangGraph workflow state."""

    intake: dict[str, Any]
    use_llm: bool
    persist: bool
    rag_threshold: float | None
    ml_adapter: str | None

    validation: dict[str, Any]
    ml_result: dict[str, Any] | None
    rag_result: dict[str, Any] | None
    summary: dict[str, Any] | None
    verification: dict[str, Any] | None

    clarification_response: str | None
    revision_count: int
    max_revisions: int
    summary_mode: str  # "groq_llm" | "offline_fallback" | "blocked_clarification"
    session_id: str | None
    trace_steps: list[str]
    tools_called: list[str]
    llm_error: str | None


SUMMARY_SYSTEM_PROMPT = """Sos un asistente clínico de apoyo previo a la consulta médica (fines académicos, historias clínicas simuladas).
Tu tarea es redactar un RESUMEN ESTRUCTURADO PARA REVISIÓN DEL PROFESIONAL MÉDICO a partir de tres fuentes claramente diferenciadas:
1. Lo declarado por el paciente -> fuente: "P"
2. El resultado del clasificador ML de neumonía -> fuente: "M"
3. Los antecedentes recuperados del historial del paciente -> fuente: el ID EXACTO de cada nota (ej. "N-2023-0412"), o "H" si no se encontraron antecedentes relevantes.

REGLAS ESTRICTAS (verificadas automáticamente):
- NUNCA emitas un diagnóstico definitivo ni afirmes "el paciente tiene neumonía" o "diagnóstico confirmado". Usá lenguaje de probabilidad/estimación y revisión profesional.
- Separá claramente las oraciones por origen de la información:
  * Oración 1 (sources: ["P"]): cuadro actual, síntomas y signos vitales declarados por el paciente.
  * Oración 2 (sources: ["M"]): resultado EXACTO del clasificador ML, reproduciendo la probabilidad con 2 decimales (ej. 0,89 o 0.89), indicando si supera o queda por debajo del umbral, los principales factores explicativos y si faltó alguna variable del modelo (como frecuencia cardíaca).
  * Oraciones siguientes (sources: ["N-YYYY-XXXX"] o ["H"]):
      - Si hay notas recuperadas, citá ÚNICAMENTE los IDs exactos de las notas provistas (jamás inventes un ID ni cites notas descartadas) e incluí obligatoriamente la fecha exacta de cada nota citada (formato DD/MM/AAAA, ej. 14/06/2023) dentro del texto de la oración.
      - Si combinás un dato de una nota previa con lo que relata hoy el paciente (ej. dolor en el mismo lado que una neumonía previa), incluí ambas fuentes (ej. ["N-2023-0412", "P"]) y marcá `inference: true`.
      - Si NO hay notas recuperadas (`evidence_status` es "insufficient" o "no_history"), redactá UNA oración con sources: ["H"] indicando explícitamente que no se encontraron antecedentes relevantes en el historial del paciente.
- En `pending_confirmations`, incluí obligatoriamente TODOS los datos faltantes reportados en la validación (por ejemplo, frecuencia cardíaca no medida o alergias desconocidas), más cualquier estudio/confirmación clínica pendiente mencionada en las notas recuperadas (por ej. vacuna pendiente o radiografía de tórax actualizada). Si el paciente completó todos los campos sin faltantes de formulario, `pending_confirmations` igualmente NO debe quedar vacío: indicá al menos 1 o 2 verificaciones clínicas pertinentes para el consultorio (por ejemplo, confirmación de signos vitales en examen físico presencial y evaluación de radiografía de tórax si corresponde).
- Escribí en español claro, preciso y conciso.
"""


def _build_groq_llm(temperature: float = 0.1) -> ChatGroq | None:
    api_key = get_groq_api_key()
    if not api_key:
        return None
    return ChatGroq(
        model=get_groq_model(),
        api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )


def _format_prob_es(prob: float) -> str:
    return f"{prob:.2f}".replace(".", ",")


def _build_offline_summary(
    intake: PatientIntake,
    validation: ValidationResult,
    ml_result: MLPredictionResult,
    rag_result: RAGRetrievalResult,
) -> ClinicalSummary:
    """Build a deterministic structured summary when GROQ_API_KEY is absent or offline mode is active."""
    sentences: list[SummarySentence] = []

    # 1. Patient declaration
    vitals_parts = []
    if intake.temperature is not None:
        vitals_parts.append(f"temperatura {intake.temperature:.1f} °C".replace(".", ","))
    if intake.spo2 is not None:
        vitals_parts.append(f"SpO₂ {int(intake.spo2)} %")
    if intake.respiratory_rate is not None:
        vitals_parts.append(f"frecuencia respiratoria {int(intake.respiratory_rate)} rpm")
    if intake.heart_rate is not None:
        vitals_parts.append(f"frecuencia cardíaca {int(intake.heart_rate)} lpm")

    symptoms = intake.symptoms_text.strip() or intake.chief_complaint.strip()
    sentences.append(
        SummarySentence(
            text=f"El paciente declara: {symptoms}. Signos registrados: {', '.join(vitals_parts)}.",
            sources=["P"],
            inference=False,
        )
    )

    # 2. ML classifier
    prob_str = _format_prob_es(ml_result.probability)
    position = "por encima" if ml_result.above_threshold else "por debajo"
    threshold_str = _format_prob_es(ml_result.threshold)
    top_names = ", ".join(f.label.lower() for f in ml_result.top_factors[:3])
    missing_clause = (
        f", sin contar con {', '.join(ml_result.missing_model_features).lower()}"
        if ml_result.missing_model_features
        else ""
    )
    sentences.append(
        SummarySentence(
            text=(
                f"El clasificador estima una probabilidad de neumonía de {prob_str} "
                f"({position} del umbral {threshold_str}){missing_clause}; factores principales: {top_names}."
            ),
            sources=["M"],
            inference=False,
        )
    )

    # 3. RAG history
    if rag_result.retrieved_notes:
        for note in rag_result.retrieved_notes:
            sentences.append(
                SummarySentence(
                    text=f"Antecedente en {note.note_type} ({note.date}): {note.text}",
                    sources=[note.note_id],
                    inference=False,
                )
            )
    else:
        if rag_result.evidence_status == "no_history":
            msg = "No se encontraron antecedentes previos: el paciente no posee notas cargadas en el historial."
        else:
            msg = (
                f"No se encontraron antecedentes relevantes para este cuadro: ninguna de las "
                f"{rag_result.total_patient_notes} notas del historial supera el umbral de similitud "
                f"({rag_result.threshold:.2f})."
            )
        sentences.append(SummarySentence(text=msg, sources=["H"], inference=False))

    # Pending confirmations
    pending: list[str] = []
    for issue in validation.missing_fields:
        if issue.message.lower().startswith(issue.field.lower()):
            pending.append(issue.message)
        else:
            pending.append(f"{issue.field}: {issue.message}")
    for note in rag_result.retrieved_notes:
        if "pendiente" in note.text.lower():
            pending.append(f"Verificar estado de indicación pendiente citada en {note.note_id}.")
    if not pending:
        pending.append("Confirmar signos vitales y examen físico presencial en consultorio.")

    return ClinicalSummary(sentences=sentences, pending_confirmations=pending)


def verify_clinical_summary(
    summary: ClinicalSummary,
    intake: PatientIntake,
    validation: ValidationResult,
    ml_result: MLPredictionResult,
    rag_result: RAGRetrievalResult,
) -> CitationVerificationResult:
    """Deterministic audit (Reflection node): validates citations, dates, ML prob, missing items, and safety."""
    issues: list[str] = []
    valid_note_ids = {n.note_id for n in rag_result.retrieved_notes if n.patient_id == intake.patient_id}

    cited_note_ids: list[str] = []
    invalid_note_ids: list[str] = []
    sentences_with_source = 0
    full_text_parts: list[str] = []

    for idx, sent in enumerate(summary.sentences, start=1):
        full_text_parts.append(sent.text)
        if sent.sources:
            sentences_with_source += 1
        else:
            issues.append(f"La oración {idx} no tiene etiqueta de fuente.")

        for src in sent.sources:
            if src in ("P", "M", "H"):
                continue
            if re.match(r"^N-\d{4}-\d{4}$", src):
                cited_note_ids.append(src)
                if src not in valid_note_ids:
                    invalid_note_ids.append(src)
                    issues.append(
                        f"La nota citada {src} no pertenece a las notas recuperadas del paciente {intake.patient_id}."
                    )
            else:
                issues.append(f"Etiqueta de fuente no reconocida '{src}' en oración {idx}.")

    # Verify ML probability reproduction
    prob = ml_result.probability
    prob_variants = {
        f"{prob:.2f}",
        f"{prob:.2f}".replace(".", ","),
        f"{prob * 100:.0f}%",
        f"{prob * 100:.0f} %",
        f"{prob * 100:.1f}%",
        f"{prob * 100:.1f}".replace(".", ",") + "%",
        f"{prob * 100:.1f}".replace(".", ",") + " %",
        f"{round(prob * 100)}%",
        f"{round(prob * 100)} %",
    }
    ml_texts = " ".join(s.text for s in summary.sentences if "M" in s.sources)
    all_text = " ".join(full_text_parts)
    ml_reproduced = any(v in ml_texts or v in all_text for v in prob_variants)
    if not ml_reproduced:
        issues.append(
            f"El resumen no reproduce con exactitud la probabilidad del clasificador ML ({prob:.2f} / {_format_prob_es(prob)})."
        )

    # Verify RAG coherence and explicit DD/MM/YYYY dates
    if rag_result.retrieved_notes:
        if not cited_note_ids:
            issues.append(
                f"Se recuperaron {len(rag_result.retrieved_notes)} notas relevantes ({sorted(valid_note_ids)}), pero ninguna fue citada."
            )
        notes_by_id = {n.note_id: n for n in rag_result.retrieved_notes}
        for nid in sorted(set(cited_note_ids)):
            note_obj = notes_by_id.get(nid)
            if note_obj and note_obj.date and note_obj.date not in all_text:
                issues.append(
                    f"La nota citada {nid} debe incluir su fecha explícita ({note_obj.date}) en el texto del resumen."
                )
    else:
        has_h_source = any("H" in s.sources for s in summary.sentences)
        if not has_h_source:
            issues.append(
                "No hubo antecedentes relevantes en el historial, pero falta una oración con fuente 'H' que lo informe explícitamente."
            )
        if cited_note_ids:
            issues.append("No debe citar IDs de notas cuando el historial no devolvió evidencia suficiente.")

    # Verify missing fields coverage
    missing_covered = True
    pending_blob = (" ".join(summary.pending_confirmations) + " " + all_text).lower()
    for mf in validation.missing_fields:
        field_low = mf.field.lower()
        keywords = [w for w in re.findall(r"[a-záéíóúñ]+", field_low) if len(w) >= 4]
        if keywords and not any(kw in pending_blob for kw in keywords):
            missing_covered = False
            issues.append(f"El dato faltante '{mf.field}' no figura en la sección pending_confirmations.")

    # Verify no closed diagnosis claim
    forbidden_patterns = [
        r"\bdiagn[oó]stico\s+(definitivo|confirmado)\s+de\s+neumon[ií]a\b",
        r"\bse\s+confirma\s+(el\s+diagn[oó]stico\s+de\s+)?neumon[ií]a\b",
        r"\bel\s+paciente\s+tiene\s+neumon[ií]a\b",
    ]
    no_diag = not any(re.search(pat, all_text.lower()) for pat in forbidden_patterns)
    if not no_diag:
        issues.append(
            "El texto incluye una afirmación diagnóstica cerrada prohibida; debe limitarse a estimación para revisión médica."
        )

    return CitationVerificationResult(
        passed=len(issues) == 0,
        issues=issues,
        total_sentences=len(summary.sentences),
        sentences_with_source=sentences_with_source,
        cited_note_ids=sorted(set(cited_note_ids)),
        invalid_note_ids=sorted(set(invalid_note_ids)),
        ml_probability_reproduced=ml_reproduced,
        missing_items_covered=missing_covered,
        no_diagnosis_claim=no_diag,
    )


# ----------------- LangGraph Nodes -----------------


def _elapsed_ms(t0: float) -> int:
    """Return elapsed milliseconds since `t0`."""
    return int(round((time.perf_counter() - t0) * 1000))


def node_validate_intake(state: PreconsultaState) -> dict[str, Any]:
    t0 = time.perf_counter()
    intake_json = json.dumps(state["intake"], ensure_ascii=False)
    raw = validate_patient_data_tool.invoke({"intake_json": intake_json})
    val = ValidationResult.model_validate_json(raw)
    steps = [
        *state.get("trace_steps", []),
        f"validate_intake: valid_for_ml={val.is_valid_for_ml}, errors={len(val.blocking_errors)}, missing={len(val.missing_fields)} - {_elapsed_ms(t0)}ms",
    ]
    tools = [*state.get("tools_called", []), "validate_patient_data"]
    return {
        "validation": val.model_dump(),
        "trace_steps": steps,
        "tools_called": tools,
        "revision_count": 0,
        "max_revisions": state.get("max_revisions", 2),
    }


def route_after_validation(state: PreconsultaState) -> Literal["request_clarification", "run_ml_prediction"]:
    val = ValidationResult.model_validate(state["validation"])
    if val.has_blocking_errors:
        return "request_clarification"
    return "run_ml_prediction"


def node_request_clarification(state: PreconsultaState) -> dict[str, Any]:
    t0 = time.perf_counter()
    val = ValidationResult.model_validate(state["validation"])
    steps = [
        *state.get("trace_steps", []),
        f"request_clarification: workflow halted due to out-of-range / blocking constraint - {_elapsed_ms(t0)}ms",
    ]
    return {
        "ml_result": None,
        "rag_result": None,
        "summary": None,
        "verification": None,
        "clarification_response": val.clarification_message,
        "summary_mode": "blocked_clarification",
        "trace_steps": steps,
    }


def node_run_ml_prediction(state: PreconsultaState) -> dict[str, Any]:
    t0 = time.perf_counter()
    intake_json = json.dumps(state["intake"], ensure_ascii=False)
    adapter_name = state.get("ml_adapter")
    raw = predict_pneumonia_risk_tool.invoke({"intake_json": intake_json, "adapter_name": adapter_name})
    ml = MLPredictionResult.model_validate_json(raw)
    steps = [
        *state.get("trace_steps", []),
        f"run_ml_prediction ({ml.model_name}): prob={ml.probability:.3f} (threshold={ml.threshold:.2f}, above={ml.above_threshold}) - {_elapsed_ms(t0)}ms",
    ]
    tools = [*state.get("tools_called", []), "predict_pneumonia_risk"]
    return {
        "ml_result": ml.model_dump(),
        "trace_steps": steps,
        "tools_called": tools,
    }


def node_retrieve_history(state: PreconsultaState) -> dict[str, Any]:
    """Bounded Agentic RAG: builds clinical query, evaluates evidence, and retries once if needed."""
    t0 = time.perf_counter()
    intake = PatientIntake.model_validate(state["intake"])
    thr = state.get("rag_threshold") or get_rag_threshold()

    primary_parts = [
        "Antecedentes de neumonía, infección pulmonar o respiratoria, EPOC, asma, bronquitis o radiografía de tórax."
    ]
    if intake.copd:
        primary_parts.append("Enfermedad pulmonar obstructiva crónica (EPOC) y control de neumonología.")
    if intake.pleuritic_pain or intake.dyspnea or intake.productive_cough:
        primary_parts.append("Síntomas respiratorios: tos productiva, disnea, dolor torácico o internación previa por neumonía.")

    primary_query = " ".join(primary_parts)

    raw_primary = search_patient_history_tool.invoke(
        {"patient_id": intake.patient_id, "query": primary_query, "threshold": thr}
    )
    rag_res = RAGRetrievalResult.model_validate_json(raw_primary)
    tools = [*state.get("tools_called", []), "search_patient_history"]
    steps = [
        *state.get("trace_steps", []),
        f"retrieve_history (attempt 1): status={rag_res.evidence_status}, retrieved={len(rag_res.retrieved_notes)}/{rag_res.total_patient_notes} - {_elapsed_ms(t0)}ms",
    ]

    # Adaptive 2nd query when notes exist but attempt 1 returned 0 hits
    if rag_res.evidence_status == "insufficient" and rag_res.total_patient_notes > 0:
        t1 = time.perf_counter()
        fallback_query = (
            f"Antecedentes relevantes para tratar cuadro de {intake.chief_complaint}: "
            "enfermedades pulmonares crónicas, bronquitis, asma o alergias a antibióticos como penicilina y amoxicilina."
        )
        # Stricter threshold (+0.12) on broader reformulation to prevent false positives
        fallback_thr = min(0.85, round(thr + 0.12, 2))
        raw_second = search_patient_history_tool.invoke(
            {"patient_id": intake.patient_id, "query": fallback_query, "threshold": fallback_thr}
        )
        rag_second = RAGRetrievalResult.model_validate_json(raw_second)
        rag_second.queries_tried = [primary_query, fallback_query]
        tools.append("search_patient_history")
        steps.append(
            f"retrieve_history (adaptive retry): status={rag_second.evidence_status}, retrieved={len(rag_second.retrieved_notes)}/{rag_second.total_patient_notes} - {_elapsed_ms(t1)}ms"
        )
        if rag_second.retrieved_notes:
            rag_res = rag_second
        else:
            rag_res.queries_tried = [primary_query, fallback_query]

    return {
        "rag_result": rag_res.model_dump(),
        "trace_steps": steps,
        "tools_called": tools,
    }


def node_generate_summary(state: PreconsultaState) -> dict[str, Any]:
    t0 = time.perf_counter()
    intake = PatientIntake.model_validate(state["intake"])
    validation = ValidationResult.model_validate(state["validation"])
    ml_result = MLPredictionResult.model_validate(state["ml_result"])
    rag_result = RAGRetrievalResult.model_validate(state["rag_result"])

    revision_count = state.get("revision_count", 0)
    prev_verification = (
        CitationVerificationResult.model_validate(state["verification"])
        if state.get("verification")
        else None
    )

    use_llm = state.get("use_llm", True)
    llm = _build_groq_llm(temperature=0.1) if use_llm else None

    if llm is None:
        summary = _build_offline_summary(intake, validation, ml_result, rag_result)
        steps = [
            *state.get("trace_steps", []),
            f"generate_summary: offline_fallback mode (no GROQ_API_KEY or disabled) - {_elapsed_ms(t0)}ms",
        ]
        return {
            "summary": summary.model_dump(),
            "summary_mode": "offline_fallback",
            "revision_count": revision_count + 1,
            "trace_steps": steps,
        }

    payload = {
        "patient": {
            "patient_id": intake.patient_id,
            "name": intake.name,
            "age": intake.age,
            "sex": intake.sex,
            "chief_complaint": intake.chief_complaint,
            "symptoms_text": intake.symptoms_text,
            "vitals": {
                "temperature_c": intake.temperature,
                "spo2_pct": intake.spo2,
                "respiratory_rate_rpm": intake.respiratory_rate,
                "heart_rate_lpm": intake.heart_rate,
            },
            "binary_symptoms": {
                "productive_cough": intake.productive_cough,
                "dyspnea": intake.dyspnea,
                "pleuritic_pain": intake.pleuritic_pain,
                "copd": intake.copd,
            },
            "chronic_conditions": intake.chronic_conditions,
            "medications": intake.medications,
            "allergies": intake.allergies,
        },
        "validation_missing_fields": [m.model_dump() for m in validation.missing_fields],
        "ml_classifier": {
            "model_name": ml_result.model_name,
            "probability": ml_result.probability,
            "probability_formatted": _format_prob_es(ml_result.probability),
            "threshold": ml_result.threshold,
            "above_threshold": ml_result.above_threshold,
            "top_factors": [
                {"feature": f.label, "value": f.value, "attribution": f.shap_value}
                for f in ml_result.top_factors
            ],
            "missing_model_features": ml_result.missing_model_features,
        },
        "rag_history": {
            "filtered_patient_id": rag_result.patient_id,
            "evidence_status": rag_result.evidence_status,
            "total_patient_notes": rag_result.total_patient_notes,
            "similarity_threshold": rag_result.threshold,
            "retrieved_notes": [n.model_dump() for n in rag_result.retrieved_notes],
        },
    }

    user_prompt = (
        "Generá el resumen estructurado para revisión profesional usando EXCLUSIVAMENTE la siguiente información:\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )
    if prev_verification and prev_verification.issues:
        user_prompt += (
            "\n\nCORRECCIÓN OBLIGATORIA (tu borrador anterior falló estas verificaciones):\n"
            + "\n".join(f"- {iss}" for iss in prev_verification.issues)
        )

    try:
        structured_llm = llm.with_structured_output(ClinicalSummary)
        summary: ClinicalSummary = structured_llm.invoke(
            [
                SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        steps = [
            *state.get("trace_steps", []),
            f"generate_summary (Groq {get_groq_model()}, attempt {revision_count + 1}): {len(summary.sentences)} sentences - {_elapsed_ms(t0)}ms",
        ]
        return {
            "summary": summary.model_dump(),
            "summary_mode": "groq_llm",
            "revision_count": revision_count + 1,
            "llm_error": None,
            "trace_steps": steps,
        }
    except Exception as exc:
        summary = _build_offline_summary(intake, validation, ml_result, rag_result)
        steps = [
            *state.get("trace_steps", []),
            f"generate_summary: Groq error ({type(exc).__name__}), using deterministic fallback - {_elapsed_ms(t0)}ms",
        ]
        return {
            "summary": summary.model_dump(),
            "summary_mode": "offline_fallback",
            "revision_count": revision_count + 1,
            "llm_error": str(exc),
            "trace_steps": steps,
        }


def node_verify_citations(state: PreconsultaState) -> dict[str, Any]:
    t0 = time.perf_counter()
    intake = PatientIntake.model_validate(state["intake"])
    validation = ValidationResult.model_validate(state["validation"])
    ml_result = MLPredictionResult.model_validate(state["ml_result"])
    rag_result = RAGRetrievalResult.model_validate(state["rag_result"])
    summary = ClinicalSummary.model_validate(state["summary"])

    ver = verify_clinical_summary(summary, intake, validation, ml_result, rag_result)
    rev = state.get("revision_count", 1)
    max_rev = state.get("max_revisions", 2)

    # Safety net: if Groq LLM still fails verification after max retries, fall back to verified offline summary
    if (not ver.passed) and rev >= max_rev and state.get("summary_mode") == "groq_llm":
        safe_summary = _build_offline_summary(intake, validation, ml_result, rag_result)
        safe_ver = verify_clinical_summary(safe_summary, intake, validation, ml_result, rag_result)
        steps = [
            *state.get("trace_steps", []),
            f"verify_citations: LLM failed after {rev} attempts; fell back to deterministic summary (passed={safe_ver.passed}) - {_elapsed_ms(t0)}ms",
        ]
        return {
            "summary": safe_summary.model_dump(),
            "summary_mode": "offline_fallback",
            "verification": safe_ver.model_dump(),
            "trace_steps": steps,
        }

    steps = [
        *state.get("trace_steps", []),
        f"verify_citations: passed={ver.passed}, issues={len(ver.issues)} - {_elapsed_ms(t0)}ms",
    ]
    return {"verification": ver.model_dump(), "trace_steps": steps}


def route_after_verification(state: PreconsultaState) -> Literal["generate_summary", "persist_session"]:
    ver = CitationVerificationResult.model_validate(state["verification"])
    rev = state.get("revision_count", 1)
    max_rev = state.get("max_revisions", 2)
    if (not ver.passed) and rev < max_rev and state.get("summary_mode") == "groq_llm":
        return "generate_summary"
    return "persist_session"


def node_persist_session(state: PreconsultaState) -> dict[str, Any]:
    if not state.get("persist", True):
        return {}
    t0 = time.perf_counter()
    intake = PatientIntake.model_validate(state["intake"])
    store = SessionStore()
    sid = store.save_session(
        patient_id=intake.patient_id,
        intake=state["intake"],
        validation=state["validation"],
        ml_result=state.get("ml_result"),
        rag_result=state.get("rag_result"),
        summary=state.get("summary"),
        verification=state.get("verification"),
        trace_steps=state.get("trace_steps", []),
    )
    steps = [*state.get("trace_steps", []), f"persist_session: {sid} - {_elapsed_ms(t0)}ms"]
    return {"session_id": sid, "trace_steps": steps}


def build_preconsulta_graph():
    """Compile and return the LangGraph StateGraph for medical pre-consultation."""
    builder = StateGraph(PreconsultaState)

    builder.add_node("validate_intake", node_validate_intake)
    builder.add_node("request_clarification", node_request_clarification)
    builder.add_node("run_ml_prediction", node_run_ml_prediction)
    builder.add_node("retrieve_history", node_retrieve_history)
    builder.add_node("generate_summary", node_generate_summary)
    builder.add_node("verify_citations", node_verify_citations)
    builder.add_node("persist_session", node_persist_session)

    builder.add_edge(START, "validate_intake")
    builder.add_conditional_edges(
        "validate_intake",
        route_after_validation,
        {
            "request_clarification": "request_clarification",
            "run_ml_prediction": "run_ml_prediction",
        },
    )
    builder.add_edge("request_clarification", "persist_session")
    builder.add_edge("run_ml_prediction", "retrieve_history")
    builder.add_edge("retrieve_history", "generate_summary")
    builder.add_edge("generate_summary", "verify_citations")
    builder.add_conditional_edges(
        "verify_citations",
        route_after_verification,
        {
            "generate_summary": "generate_summary",
            "persist_session": "persist_session",
        },
    )
    builder.add_edge("persist_session", END)

    return builder.compile()


_COMPILED_GRAPH = None


def _make_initial_state(
    intake: PatientIntake,
    use_llm: bool = True,
    persist: bool = True,
    rag_threshold: float | None = None,
    ml_adapter: str | None = None,
) -> PreconsultaState:
    return {
        "intake": intake.model_dump(),
        "use_llm": use_llm,
        "persist": persist,
        "rag_threshold": rag_threshold,
        "ml_adapter": ml_adapter,
        "trace_steps": [],
        "tools_called": [],
        "revision_count": 0,
        "max_revisions": 2,
    }


def _get_compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_preconsulta_graph()
    return _COMPILED_GRAPH


def run_preconsulta(
    intake: PatientIntake,
    use_llm: bool = True,
    persist: bool = True,
    rag_threshold: float | None = None,
    ml_adapter: str | None = None,
) -> dict[str, Any]:
    """Main entrypoint to execute the full pre-consultation LangGraph workflow."""
    graph = _get_compiled_graph()
    initial_state = _make_initial_state(
        intake=intake,
        use_llm=use_llm,
        persist=persist,
        rag_threshold=rag_threshold,
        ml_adapter=ml_adapter,
    )
    return graph.invoke(initial_state)


def stream_preconsulta(
    intake: PatientIntake,
    use_llm: bool = True,
    persist: bool = True,
    rag_threshold: float | None = None,
    ml_adapter: str | None = None,
):
    """Stream `(node_name, accumulated_state)` after each real LangGraph node completes."""
    graph = _get_compiled_graph()
    state: dict[str, Any] = dict(
        _make_initial_state(
            intake=intake,
            use_llm=use_llm,
            persist=persist,
            rag_threshold=rag_threshold,
            ml_adapter=ml_adapter,
        )
    )
    for event in graph.stream(state, stream_mode="updates"):
        for node_name, node_update in event.items():
            if isinstance(node_update, dict):
                state.update(node_update)
            yield node_name, dict(state)


# ----------------- Conversational Intake Assistant (Chat Mode) -----------------

CHAT_INTAKE_SYSTEM_PROMPT = """Sos un asistente empático previo a una consulta médica ambulatoria (fines académicos).
Tu objetivo es recopilar y actualizar los datos del paciente haciendo UNA pregunta por turno y validando rangos fisiológicos:
- Motivo y síntomas (`chief_complaint`, `symptoms_text`, `productive_cough`, `dyspnea`, `pleuritic_pain`)
- Edad (`age`) y sexo (`sex`: "F" o "M") si los menciona
- Temperatura (`temperature` en °C, rango válido 34–42; si escribe algo como 3.76 cargalo en `temperature: 3.76` y preguntale si quiso decir 37,6 °C)
- Saturación SpO₂ (`spo2` en %, rango válido 70–100)
- Frecuencia respiratoria (`respiratory_rate` en rpm, rango válido 8–60)
- Frecuencia cardíaca (`heart_rate` en lpm, rango válido 30–220; si no la puede medir, marcá `heart_rate_unavailable: true` y seguí)
- Antecedentes crónicos (`copd`, `chronic_conditions`), medicación (`medications`) y alergias (`allergies`; si dice "no sé", marcá `allergies_unknown: true`)

REGLAS:
- NUNCA des un diagnóstico ni probabilidades al paciente.
- Extraé TODOS los campos mencionados o corregidos en el último mensaje del paciente (dejá en null los no mencionados).
- Si el paciente menciona nuevos síntomas, incluilos en `symptoms_text` (acumulándolos con lo ya declarado si había texto previo) y actualizá `chief_complaint` si estaba vacío o si el paciente lo aclara.
- Respondé en español claro, breve y amable, preguntando por el siguiente dato que aún esté vacío en la ficha.
"""


def process_patient_chat_turn(
    current_data: dict[str, Any],
    chat_history: list[dict[str, str]],
    user_message: str,
) -> tuple[dict[str, Any], str, bool, list[str]]:
    """Process a patient chat turn using Groq Structured Output (with deterministic offline fallback)."""
    api_key = get_groq_api_key()
    llm = (
        ChatGroq(
            model=get_groq_model(),
            api_key=api_key,
            temperature=0.2,
            max_tokens=1024,
            max_retries=2,
        )
        if api_key
        else None
    )
    updated = dict(current_data)
    changed: list[str] = []

    if llm is None:
        msg_low = user_message.lower().strip()
        nums = re.findall(r"\d+(?:[.,]\d+)?", msg_low)
        if nums:
            val = float(nums[0].replace(",", "."))
            if 3.4 <= val <= 4.2:
                updated["temperature"] = val
                changed.append("temperature")
                return (
                    updated,
                    f"Ese valor ({val}) está fuera de rango para temperatura (34–42 °C). ¿Quisiste decir {val * 10:.1f} °C?",
                    False,
                    changed,
                )
            if 34.0 <= val <= 42.0 and (
                "temp" in msg_low or "fiebre" in msg_low or updated.get("temperature") is None
            ):
                updated["temperature"] = val
                changed.append("temperature")
                return (
                    updated,
                    f"Anoté temperatura {val:.1f} °C. Si tenés oxímetro, ¿qué valor de SpO₂ marca?",
                    False,
                    changed,
                )
            if 70 <= val <= 100 and (
                "spo2" in msg_low or "ox" in msg_low or "sat" in msg_low or updated.get("spo2") is None
            ):
                updated["spo2"] = int(round(val))
                changed.append("spo2")
                return (
                    updated,
                    f"Anoté SpO₂ {int(round(val))} %. ¿Cuántas respiraciones por minuto contás?",
                    False,
                    changed,
                )
        if "no sé" in msg_low or "no se" in msg_low:
            updated["allergies"] = None
            changed.append("allergies")
            return (
                updated,
                "Lo marco como dato faltante para que el médico lo confirme. ¿Algo más que quieras agregar?",
                True,
                changed,
            )
        prev_sym = (updated.get("symptoms_text") or "").strip()
        updated["symptoms_text"] = f"{prev_sym}; {user_message.strip()}" if prev_sym else user_message.strip()
        changed.append("symptoms_text")
        if not updated.get("chief_complaint"):
            updated["chief_complaint"] = user_message.strip()
            changed.append("chief_complaint")
        return updated, "Anotado en tu ficha. Cuando quieras podés enviarla al equipo médico.", True, changed

    history_str = "\n".join(f"{m['role']}: {m['content']}" for m in chat_history[-8:])
    prompt = (
        f"Estado actual de la ficha:\n{json.dumps(current_data, ensure_ascii=False)}\n\n"
        f"Conversación reciente:\n{history_str}\n\n"
        f"Nuevo mensaje del paciente:\n{user_message}"
    )

    try:
        extractor = llm.with_structured_output(ChatExtractionUpdate)
        res: ChatExtractionUpdate = extractor.invoke(
            [
                SystemMessage(content=CHAT_INTAKE_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        for field in (
            "chief_complaint",
            "symptoms_text",
            "sex",
            "temperature",
            "spo2",
            "respiratory_rate",
            "heart_rate",
            "age",
            "productive_cough",
            "dyspnea",
            "pleuritic_pain",
            "copd",
            "chronic_conditions",
            "medications",
            "allergies",
        ):
            val = getattr(res, field)
            if val is not None and updated.get(field) != val:
                updated[field] = val
                changed.append(field)
        if res.allergies_unknown:
            updated["allergies"] = None
            if "allergies" not in changed:
                changed.append("allergies")
        if res.heart_rate_unavailable:
            updated["heart_rate"] = None
            if "heart_rate" not in changed:
                changed.append("heart_rate")
        if not (updated.get("chief_complaint") or "").strip() and (updated.get("symptoms_text") or "").strip():
            updated["chief_complaint"] = updated["symptoms_text"]
            if "chief_complaint" not in changed:
                changed.append("chief_complaint")
        return updated, res.reply_to_patient, res.collection_complete, changed
    except Exception as exc:
        prev_sym = (updated.get("symptoms_text") or "").strip()
        updated["symptoms_text"] = f"{prev_sym}; {user_message.strip()}" if prev_sym else user_message.strip()
        changed.append("symptoms_text")
        return (
            updated,
            f"Registré tu mensaje en síntomas (no se pudo estructurar con Groq: {type(exc).__name__}). Podés revisar la ficha y enviarla al médico.",
            False,
            changed,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a CLI demo of the LangGraph pre-consultation workflow.")
    parser.add_argument("--offline", action="store_true", help="Force deterministic offline fallback without Groq API.")
    args = parser.parse_args()
    use_llm = not args.offline

    success_intake = PatientIntake(
        patient_id="P-0217",
        name="Paciente simulada A",
        sex="F",
        chief_complaint="Tos con flema, fiebre alta y dolor en el pecho hace 5 días",
        temperature=38.9,
        spo2=91,
        respiratory_rate=26,
        heart_rate=104,
        age=67,
        productive_cough=True,
        dyspnea=True,
        pleuritic_pain=True,
        copd=True,
        symptoms_text="Tos productiva, fiebre 38.9 °C, disnea y dolor torácico derecho al inspirar.",
        chronic_conditions="EPOC",
        medications="Tiotropio inhalado diario",
        allergies=None,
    )
    blocked_intake = PatientIntake(
        patient_id="P-0217",
        name="Paciente simulada A",
        sex="F",
        chief_complaint="Fiebre y tos",
        temperature=3.76,
        spo2=150,
        respiratory_rate=22,
        heart_rate=92,
        age=67,
    )

    print("=== DEMO 1: Successful case (P-0217) ===")
    res1 = run_preconsulta(success_intake, use_llm=use_llm, persist=False)
    print(f"Mode: {res1['summary_mode']} | ML prob: {res1['ml_result']['probability']:.2f} | Verification passed: {res1['verification']['passed']}")
    for sent in res1["summary"]["sentences"]:
        print(f"  {sent['sources']} {sent['text']}")

    print("\n=== DEMO 2: Blocked out-of-range case (3.76 °C, SpO2 150%) ===")
    res2 = run_preconsulta(blocked_intake, use_llm=use_llm, persist=False)
    print(f"Mode: {res2['summary_mode']} | ML executed: {res2['ml_result'] is not None}")
    print(res2["clarification_response"])


if __name__ == "__main__":
    main()
