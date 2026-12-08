# Paquete fuente (`src/preconsulta/`)

Código de dominio, servicios y orquestación agéntica (implementado en inglés siguiendo la convención del proyecto).

## Módulos

- **`config.py`**: Rutas centralizadas (`PROJECT_ROOT`, `DATA_RAW_DIR`, `MODELS_DIR`, `CHROMA_DIR`, `EVAL_RESULTS_DIR`), carga de `.env`, getters de credenciales/umbrales (`GROQ_API_KEY`, `GEMINI_API_KEY`, `RAG_SIMILARITY_THRESHOLD`, `ML_DECISION_THRESHOLD`) y guardas OpenMP (`OMP_NUM_THREADS=1`, `KMP_DUPLICATE_LIB_OK=TRUE`) para evitar colisiones `libomp` en macOS entre `torch` y `xgboost`.
- **`data_utils.py`**: Carga del catálogo de pacientes (`patients.json`), notas clínicas (`notes.json`) y resolución automática del último dataset CSV descomprimido en `data/raw/raw-*/`.
- **`schemas/`**: Modelos Pydantic v2 (`PatientIntake`, `ValidationResult`, `MLPredictionResult`, `RAGRetrievalResult`, `ClinicalSummary`, `CitationVerificationResult`, `DataGenerationConfig`), validadores fisiológicos y detección de errores decimales.
- **`ml_service.py`**: Patrón *Adapter* (`HGBPredictorAdapter`, `XGBPredictorAdapter`, `LogRegPredictorAdapter`, `GeminiPredictorAdapter`), `ClinicalFeatureEngineer` (`symptom_score`), TreeSHAP y reglas del árbol sustituto.
- **`rag_service.py`**: Indexación y consulta vectorial en ChromaDB con filtrado estricto `where={"patient_id": ...}` y clasificación de estado de evidencia (`sufficient`, `insufficient`, `no_history`).
- **`persistence.py`**: `SessionStore` sobre TinyDB (`data/processed/sessions_nosql.json`) para trazabilidad y revisión médica HITL.
- **`tools.py`**: Herramientas LangChain (`validate_patient_data_tool`, `predict_pneumonia_risk_tool`, `search_patient_history_tool`).
- **`graph.py`**: Grafo `StateGraph` de LangGraph (`run_preconsulta` y `stream_preconsulta` con tiempos por nodo `- <N>ms`), verificación de citas, plantilla `offline_fallback` y extractor conversacional `process_patient_chat_turn`.
- **`evaluator.py`**: Ejecutor de benchmark determinístico + G-Eval con versionado temporal en `eval/results/`.
