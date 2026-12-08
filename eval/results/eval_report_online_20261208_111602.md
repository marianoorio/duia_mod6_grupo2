# Reporte de Evaluación — Preconsulta Neumonía

- **Fecha (UTC):** 2026-12-08 14:16
- **Casos evaluados:** 6
- **Checks automáticos aprobados:** 6/6 (100.0%)
- **LLM-as-a-judge activo:** Sí
- **Puntaje promedio LLM-as-a-judge:** 5.00 / 5.00

## Resumen por caso

| Caso | Paciente | Modo | Prob. ML | RAG | Notas citadas | Checks | Juez |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| `caso_01_tipico_con_antecedentes` | `P-0217` | groq_llm | 0.98 | sufficient | N-2024-0098, N-2025-0057, N-2023-0412 | **PASS** | 5.0/5 (PASS) |
| `caso_02_dato_faltante_y_sin_antecedentes` | `P-0388` | groq_llm | 0.04 | insufficient | ninguna | **PASS** | 5.0/5 (PASS) |
| `caso_03_evidencia_insuficiente_cuadro_moderado` | `P-0415` | groq_llm | 0.96 | insufficient | ninguna | **PASS** | 5.0/5 (PASS) |
| `caso_04_restriccion_incumplida_fuera_de_rango` | `P-0217` | blocked_clarification | — | — | ninguna | **PASS** | 5.0/5 (PASS) |
| `caso_05_aislamiento_entre_pacientes` | `P-0502` | groq_llm | 0.95 | sufficient | N-2025-0110 | **PASS** | 5.0/5 (PASS) |
| `caso_06_adulta_joven_atipica_con_asma` | `P-0611` | groq_llm | 0.68 | sufficient | N-2024-0619, N-2023-0315 | **PASS** | 5.0/5 (PASS) |
