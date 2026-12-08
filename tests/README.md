# Suite de Pruebas Automatizadas (`tests/`)

Pruebas unitarias e integración con `pytest` (**22 pruebas**) que validan todo el flujo de extremo a extremo sin requerir conexión a internet ni claves de API.

## Cobertura por archivo

- **`test_config.py`**: Resolución de rutas del paquete y manejo seguro de `GROQ_API_KEY` ausente o con valor placeholder.
- **`test_data_generation.py`**: Esquema/distribuciones del dataset sintético, validación Pydantic de `notes.json` y ciclo `generate` → `zip` → `unzip`.
- **`test_validation.py`**: Detección de errores decimales (`3.76 °C`), valores fuera de rango, `NaN`/`Inf`, permisos para `heart_rate = None` y `allergies = None`, y bloqueo ante exceso de signos faltantes.
- **`test_ml_service.py`**: Cálculo de `symptom_score` preservando `NaN`, predicción y TreeSHAP para `hgb` y `xgb`, baseline `logreg` con umbral calibrado, reporte de *fairness* y validación de `GEMINI_API_KEY` en `GeminiPredictorAdapter`.
- **`test_rag_service.py`**: Aislamiento estricto por `patient_id` en ChromaDB y detección de evidencia insuficiente.
- **`test_graph_and_persistence.py`**: Persistencia TinyDB, verificador de citas (citas alucinadas/diagnósticos), ejecución completa del grafo (`blocked`, `valid`, `insufficient`) y `stream_preconsulta`.
- **`test_evaluator.py`**: Ejecución determinística offline de los 6 casos de `eval/benchmark_cases.json`.

## Cómo ejecutar

```bash
make test         # Local con uv
make docker-test  # Dentro del contenedor Docker
```
