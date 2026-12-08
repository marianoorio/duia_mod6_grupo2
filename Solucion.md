# Arquitectura del Flujo de Trabajo (`Solucion.md`)

Este documento describe la arquitectura agéntica implementada para el **Asistente de Preconsulta Médica (Neumonía)** y el detalle paso a paso de su ejecución.

---

## 1. Arquitectura y nivel de agencia seleccionado

En un dominio clínico sensible, un agente autónomo libre (por ejemplo, un bucle *ReAct* sin restricciones) introduce variabilidad innecesaria y el riesgo de omitir validaciones bloqueantes o alterar el identificador del paciente al consultar el historial.

Por ello, la solución implementa un **flujo controlado con `StateGraph` de LangGraph** (Nivel 1–2 de agencia) que combina:

- **Ruteo determinista (*Guardrail*):** la validación fisiológica se ejecuta en Python puro antes de invocar cualquier modelo de ML o LLM.
- **Aislamiento estricto por paciente:** el filtro `patient_id` se aplica en la frontera de la herramienta RAG (`where={"patient_id": patient_id}`), sin delegar esa decisión al LLM.
- **Agentic RAG acotado:** si la consulta clínica primaria no supera el umbral de similitud coseno (`0,38`), el nodo ejecuta una única reformulación adaptativa con un umbral más estricto (`0,50`) para evitar falsos positivos.
- **Adaptadores intercambiables con umbral calibrado por modelo:** la interfaz `PneumoniaPredictorAdapter` permite alternar en vivo entre `HistGradientBoosting` (`hgb`, umbral `0,21`), `XGBoost` (`xgb`, umbral `0,21`), `Regresión Logística` (`logreg`, umbral `0,24`) y `Gemini LLM zero-shot` (`gemini`, umbral `0,50`, opcional con `GEMINI_API_KEY`).
- **Patrón *Evaluator-Optimizer* (*Reflection*):** un nodo verificador audita determinísticamente las citas (`N-YYYY-XXXX`), fechas (`DD/MM/AAAA`), probabilidad del modelo ML, datos faltantes y ausencia de diagnósticos cerrados, con hasta 2 reintentos correctivos antes de entregar el resumen (y *fallback* determinístico si persiste el error).
- **Trazabilidad y Human-in-the-Loop (HITL):** cada nodo registra su tiempo de ejecución (`- <N>ms`) en `trace_steps` y la sesión se persiste en TinyDB (NoSQL) para que el profesional médico apruebe, edite o rechace el resumen.

```mermaid
flowchart TD
    IN["Entrada del paciente (Formulario o Chat Groq)"] --> V["1. validate_intake\n(Tool: validate_patient_data)"]
    V -->|"Error bloqueante\n(fuera de rango o >=3 vitales faltantes)"| C["2a. request_clarification\n(Bloquea ML y RAG, sugiere corrección)"]
    C --> P["7. persist_session\n(TinyDB NoSQL)"]
    V -->|"Válido para ML"| ML["2b. run_ml_prediction\n(HGB / XGBoost / LogReg / Gemini + XAI)"]
    ML --> RAG["3. retrieve_history\n(Agentic RAG en ChromaDB filtrado por patient_id)"]
    RAG -->|"0 notas en intento 1"| RAG2["Reformulación adaptativa\n(umbral +0,12 = 0,50)"]
    RAG2 --> GEN
    RAG -->|">=1 nota"| GEN["4. generate_summary\n(Groq LLM + Pydantic o fallback offline)"]
    GEN --> VER["5. verify_citations\n(Nodo Reflection: audita citas, fechas, prob. y seguridad)"]
    VER -->|"Falla auditoría y reintentos < 2"| GEN
    VER -->|"Aprobado (o máx. reintentos)"| P
    P --> DOC["Revisión del Profesional Médico (HITL)"]
```

---

## 2. Resumen paso a paso de la ejecución

1. **Entrada (Formulario o Chat conversacional):** El paciente elige escenario o inicia vacío y completa sus datos mediante el **Formulario guiado** (5 pasos) o el **Chat conversacional** (3 pasos, habilitado cuando `GROQ_API_KEY` está configurada; el botón de envío se habilita automáticamente cuando el extractor `ChatExtractionUpdate` marca `collection_complete=True`).
2. **Validación determinista (`validate_intake`):** Verifica rangos fisiológicos y campos obligatorios.
   - **Si hay datos inválidos o fuera de rango** (ej. `temperature = 3,76 °C` o `SpO₂ = 150 %`): deriva a **`request_clarification`**, bloquea la ejecución de ML y RAG, sugiere correcciones (`37,6 °C`), persiste la sesión y finaliza.
   - **Si es válido** (incluso si faltan `heart_rate` o `allergies`): continúa el flujo registrando explícitamente los campos faltantes.
3. **Predicción ML y Explicabilidad (`run_ml_prediction`):**
   - `ClinicalFeatureEngineer` deriva `symptom_score` (`0–3`) dentro del `Pipeline`.
   - `HGB` y `XGBoost` manejan `heart_rate = NaN` de forma nativa sin escalado y calculan **TreeSHAP** local (`shap.TreeExplainer` para `HGB`; `pred_contribs=True` nativo de `DMatrix` para `XGBoost`).
   - `LogReg` imputa por mediana, normaliza con `StandardScaler()` y descompone aportes lineales en *log-odds*.
   - Cada modelo compara su probabilidad contra su propio umbral calibrado por índice de Youden OOF (`0,21` en `HGB`/`XGBoost`, `0,24` en `LogReg`; `0,50` en `Gemini`).
4. **RAG aislado por paciente (`retrieve_history`):** Consulta ChromaDB restringiendo estrictamente por `where={"patient_id": patient_id}` con umbral `0,38` (y reintento adaptativo con `0,50` si `insufficient` con notas existentes).
5. **Generación de resumen estructurado (`generate_summary`):** El LLM en Groq (o el *fallback* determinista en modo `--offline`) genera un objeto `ClinicalSummary` separando `[P]` (paciente), `[M]` (ML), `[N-YYYY-XXXX]` / `[H]` (historial) y `[Inferencia]`, junto con `pending_confirmations` y el aviso académico.
6. **Auditoría *Reflection* (`verify_citations`):** Verifica determinísticamente los IDs de notas citadas, el formato `DD/MM/AAAA`, la reproducción exacta de la probabilidad ML, la cobertura de faltantes y la ausencia de diagnósticos cerrados (hasta 2 reintentos).
7. **Persistencia NoSQL (`persist_session`):** Guarda la traza completa con tiempos por nodo (`- <N>ms`), entradas, salidas y el estado `physician_review: "pendiente"` en TinyDB (`data/processed/sessions_nosql.json`).
8. **Revisión médica (HITL) y Simulación:** En la vista **Médico**, el profesional revisa el wizard de 3 pasos, registra su decisión (`Aprobar`, `Editar`, `Rechazar`) e inspecciona **Estado**, **Explicabilidad** (TreeSHAP de 10 variables) y **Desempeño** (matriz de confusión). En **Simulación**, puede explorar escenarios *What-If* (incluyendo `Sexo` y `symptom_score`) y comparar un umbral fijo frente a uno dinámico en test (`n = 963`) con brechas de equidad (*Equalized Odds*).
