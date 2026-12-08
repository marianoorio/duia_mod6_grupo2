# Preconsulta Neumonía — Asistente con Agentes, LLMs, RAG y ML

**Diplomatura Universitaria en Inteligencia Artificial (DUIA) · Módulo 6**  
**Trabajo Práctico Grupal (TPE) · Grupo 2**

## Integrantes

- **Valeria Lucchesi**
- **Mariano Orio**

## Tema elegido

**Tema 1 · Asistente para preparar una consulta médica** *(fines estrictamente académicos con datos e historias clínicas simuladas)*.

El sistema recopila y valida los datos declarados por el paciente antes de la consulta (mediante formulario guiado o chat conversacional con Groq), ejecuta un clasificador de riesgo de neumonía intercambiable con explicabilidad local, recupera antecedentes relevantes del historial del propio paciente mediante RAG agéntico y genera un resumen verificable con citas para revisión *Human-in-the-Loop* del profesional médico.

Podés consultar el detalle de la arquitectura en [Solucion.md](Solucion.md) y en la documentación específica de cada módulo:
- [app/README.md](app/README.md) — Interfaz Streamlit (vistas Paciente, Médico y Simulación).
- [data/README.md](data/README.md) — Generación sintética, corpus RAG y versionado `raw-*`.
- [models/README.md](models/README.md) — Entrenamiento, normalización, umbrales por modelo, TreeSHAP y *fairness*.
- [src/preconsulta/README.md](src/preconsulta/README.md) — Orquestación LangGraph, adaptadores ML, RAG y persistencia.
- [eval/README.md](eval/README.md) — Benchmark de 6 casos, G-Eval (`LLM-as-a-judge`) y reportes versionados.
- [tests/README.md](tests/README.md) — Suite de pruebas automatizadas (`pytest`).

---

## Estrategias implementadas

1. **Validación clínica y *guardrails* de entrada (`validate_intake`)**:
   - Bloquea valores fisiológicamente imposibles o errores de tipeo decimal (ej. temperatura `3.76 °C` o `SpO₂ = 150%`), `NaN`/`Inf` o exceso de signos vitales faltantes, desviando el grafo a `request_clarification` antes de ejecutar ML o RAG.
   - Permite faltantes reales como `heart_rate = None` o `allergies = None` ("No sé") y los propaga explícitamente como confirmaciones pendientes.
2. **Patrón *Adapter* de modelos y *Feature Engineering*** (`src/preconsulta/ml_service.py`):
   - `ClinicalFeatureEngineer` deriva **`symptom_score`** (`0–3`, suma de tos productiva, disnea y dolor pleurítico) dentro del `Pipeline` de `scikit-learn` (cero *data leakage*).
   - Cuatro adaptadores intercambiables en vivo: **`hgb`** (`HistGradientBoosting` + `TreeSHAP`), **`xgb`** (`XGBoost` + `TreeSHAP` nativo `pred_contribs=True`), **`logreg`** (`Regresión Logística` estandarizada) y **`gemini`** (decisión *zero-shot* opcional vía `GEMINI_API_KEY` con timeout de 10 s).
3. **RAG agéntico acotado y aislado por paciente (`retrieve_history`)**:
   - Busca en ChromaDB (`paraphrase-multilingual-MiniLM-L12-v2`) filtrando estrictamente por `patient_id`.
   - Si el primer intento devuelve `insufficient` pero el paciente tiene notas previas, ejecuta un **reintento adaptativo** con consulta reformulada y umbral más estricto (`+0.12`). Si no hay evidencia suficiente, lo declara explícitamente sin inventar antecedentes.
4. **Orquestación LangGraph, verificación de citas y modo *Offline*** (`graph.py`):
   - **Con `GROQ_API_KEY` (`groq_llm`)**: Groq redacta el resumen clínico estructurado (`ClinicalSummary`) y alimenta el chat conversacional del paciente (`ChatExtractionUpdate`).
   - **Verificador de citas (`verify_citations`)**: Audita que cada oración cite su origen (`[P]`, `[M]`, `[N-YYYY-XXXX]` o `[H]`), que no haya diagnósticos definitivos y que las fechas/IDs coincidan; si falla tras `max_revisions`, cae a un resumen determinístico seguro.
   - **Modo Offline (`offline_fallback`)**: Si no hay `GROQ_API_KEY` (o `use_llm=False`), todo el pipeline (validación, ML + TreeSHAP, RAG, verificación y persistencia NoSQL) funciona 100% local y determinístico con plantilla clínica verificada.

---

## Entrenamiento y calibración de umbrales por modelo

Cada modelo estadístico se entrena en `models/train_model.py` sobre un split estratificado **80/20** (`3.849` train / `963` test) previo a cualquier preprocesamiento:

- **Normalización selectiva**: `logreg` imputa por mediana y normaliza con `StandardScaler()` (requerido por modelos lineales); `hgb` y `xgb` operan sin escalar y manejan `NaN` de forma nativa (conservando unidades clínicas para TreeSHAP).
- **Por qué el umbral calibrado es `0.21` (`hgb` / `xgb`) y `0.24` (`logreg`) en lugar de `0.50`**:
  1. **Desbalance de clases:** La prevalencia de neumonía en el dataset es **24.36%**, por lo que las probabilidades bien calibradas se concentran por debajo de `0.50`.
  2. **Priorización de sensibilidad en triage:** El umbral se calibra por modelo sobre predicciones *out-of-fold* de entrenamiento (sin *data leakage*) maximizando el índice de **Youden (`Sensibilidad + Especificidad - 1`)**. En test (`n = 963`), pasar de `0.50` a `0.21` en `HGB` reduce los falsos negativos del **40.4%** (`95` casos) al **17.9%** (`42` casos), elevando la sensibilidad de **0.60** a **0.82** (`Especificidad = 0.77`, `AUROC = 0.87`), delegando los falsos positivos al profesional en la revisión *Human-in-the-Loop*.
  3. **`gemini`**: Al ser un evaluador LLM *zero-shot* no calibrado sobre la cohorte, usa umbral por defecto **`0.50`**.

---

## Ejecución local con `make` (`uv`, Python 3.12)

1. **Instalar dependencias:**
   ```bash
   make setup
   ```
2. **Configurar credenciales (opcional para modo offline):**
   ```bash
   cp .env.example .env
   # Completar GROQ_API_KEY (resumen LLM, chat del paciente y G-Eval online)
   # Opcional: completar GEMINI_API_KEY (adaptador Gemini zero-shot)
   ```
3. **Preparar datos, entrenar modelos e indexar RAG:**
   ```bash
   make data-unzip   # Descomprime el último data/raw/raw-*.zip
   make train        # Entrena LogReg, HGB, XGBoost y árbol sustituto + metrics.json
   make index        # Construye el índice vectorial ChromaDB en data/processed/chroma_db
   ```
   *(Opcional: `make data` y `make data-zip` regeneran y comprimen una nueva cohorte sintética.)*
4. **Iniciar la aplicación web (`http://localhost:8501`):**
   ```bash
   make app
   ```
5. **Pruebas y evaluación:**
   ```bash
   make test         # Suite pytest (22 pruebas)
   make demo         # Demo CLI del grafo LangGraph (--offline)
   make eval         # Benchmark de 6 casos offline (versionado en eval/results/)
   make eval-online  # Benchmark completo con Groq LLM + G-Eval
   ```

---

## Ejecución con Docker y Docker Compose

El contenedor (`Dockerfile` + `docker-compose.yml`) monta `./data`, `./models` y `./eval/results` como volúmenes compartidos con el host, carga `.env` automáticamente si existe (`required: false`) y autodescomprime/indexa si falta `data/raw/raw-*` o `data/processed/chroma_db`.

```bash
# Construir imagen y levantar Streamlit en http://localhost:8501
make docker-up
# (o en segundo plano: docker compose up --build -d && docker compose logs -f app)

# Ejecutar pruebas y flujos dentro del contenedor (compartiendo volúmenes con el host)
make docker-test
docker compose run --rm app python -m preconsulta.graph --offline
docker compose run --rm app python -m preconsulta.evaluator --offline
docker compose run --rm app python models/train_model.py

# Detener contenedores
make docker-down
```

---

## Estructura del repositorio

```text
mod6-tpe-grupo2/
├── Makefile                  # Comandos unificados (setup, datos, train, app, test, docker)
├── Dockerfile / docker-compose.yml / .dockerignore
├── pyproject.toml / uv.lock  # Dependencias fijadas (Python 3.12)
├── .env.example              # Plantilla de variables de entorno (GROQ_API_KEY, GEMINI_API_KEY)
├── Solucion.md               # Diseño de arquitectura y flujo agéntico
├── demo_ui_*.mov             # Videos de demostración de la interfaz Streamlit
├── app/                      # Interfaz web Streamlit modular (ver app/README.md)
├── data/                     # Config declarativa, fuentes curadas y raw/*.zip (ver data/README.md)
├── eval/                     # Benchmark de 6 casos y resultados versionados (ver eval/README.md)
├── models/                   # train_model.py, .joblib y metrics.json (ver models/README.md)
├── src/preconsulta/          # Paquete Python en inglés (ver src/preconsulta/README.md)
└── tests/                    # Suite automatizada pytest (ver tests/README.md)
```

## Videos de demostración

- **[demo_ui_chat_valid.mov](demo_ui_chat_valid.mov)** — Flujo completo en modo **Chat conversacional** (Groq) con datos válidos, ejecución del grafo LangGraph (`E → V → M → R → G → C → P`), revisión del profesional médico (HITL) e inspector de explicabilidad/desempeño.
- **[demo_ui_form_invalid_input.mov](demo_ui_form_invalid_input.mov)** — Flujo en **Formulario guiado** con signos vitales fuera de rango (`guardrail` determinístico que bloquea ML y RAG y solicita corrección).
- **[demo_ui_simulation.mov](demo_ui_simulation.mov)** — Vista **Simulación** (*What-If* clínico con `symptom_score` y comparación de **umbral fijo vs. dinámico** con brechas de equidad *Equalized Odds*).
