# Evaluación y Benchmark (`eval/`)

Contiene el conjunto de casos de prueba clínicos y los reportes generados por `src/preconsulta/evaluator.py`.

## Contenido

- **`benchmark_cases.json`**: **6 casos de referencia** que evalúan validación bloqueante, casos típicos con historial, datos faltantes, evidencia RAG insuficiente y aislamiento estricto entre pacientes.
- **`results/`**:
  - `eval_results_<modo>_<YYYYMMDD_HHMMSS>.json` y `eval_report_<modo>_<YYYYMMDD_HHMMSS>.md`: artefactos versionados por modo (`offline` u `online`) y marca temporal en cada corrida.
  - `eval_results.json` y `eval_report.md`: último snapshot actualizado.
  - `manual_review.md`: revisión cualitativa manual de salidas.

## Métricas evaluadas

- **Verificaciones determinísticas:** bloqueo ante signos fuera de rango, ausencia de afirmaciones diagnósticas definitivas, separación por fuentes, presencia de confirmaciones pendientes y aislamiento estricto de `patient_id` en RAG.
- **G-Eval (`LLM-as-a-judge`, solo en `make eval-online`):** evaluación automática con Groq (`GROQ_JUDGE_MODEL`) sobre coherencia clínica, fidelidad a fuentes y seguridad.

## Cómo ejecutar

```bash
make eval         # Modo offline determinístico (6/6 casos)
make eval-online  # Modo online con Groq LLM + LLM-as-a-judge

# Vía Docker Compose (guarda en ./eval/results/):
docker compose run --rm app python -m preconsulta.evaluator --offline
```
