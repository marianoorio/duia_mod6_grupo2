# Interfaz Web Streamlit (`app/`)

Interfaz modular multi-vista diseñada para separar el flujo del paciente, la revisión clínica del médico y la simulación de escenarios.

## Estructura

- **`streamlit_app.py`**: Punto de entrada, carga de CSS (`assets/styles.css`), barra de navegación superior, selector global de modelo (`Modelo activo:` con botón condicional `↻` de re-ejecución cuando cambia respecto al último modelo ejecutado) y pie de estado (`footer.py`).
- **`presets.py`**: 8 escenarios clínicos precargados (`QUICK_PRESETS`, incluyendo caso típico, datos faltantes, evidencia insuficiente, signos vitales fuera de rango, aislamiento RAG, adulta joven `<40`, paciente nuevo y bajo riesgo afebril) con `chat_seed` para pruebas rápidas en chat, más `execute_workflow(...)` con *rollback* seguro ante errores de modelo.
- **`components/`**:
  - `navbar.py`: Navegación centrada (`Paciente`, `Médico`, `Simulación`).
  - `state_machine.py`: Visualizador de nodos circulares (`E → V → M → R → G → C → P`) con detalle de ejecución y tiempos por paso (`- <N>ms`).
  - `gauge.py`: Anillo SVG de probabilidad proporcional (`0–100%`), coloreado en verde cuando supera el umbral del modelo.
  - `chips.py`: Etiquetas de trazabilidad por oración (`[P]`, `[M]`, `[N-YYYY-XXXX]`, `[H]`, `[Inferencia]`).
  - `footer.py`: Estado en vivo de Groq/Offline, ChromaDB, adaptador ML activo y TinyDB.
- **`views/`**:
  - `patient_view.py`: Wizard de carga (Paso 1: escenario o vacío; Paso 2: `Formulario guiado` de 5 pasos o `Chat conversacional` de 3 pasos habilitado con `GROQ_API_KEY` y botón **Enviar al equipo médico** bloqueado hasta `collection_complete`), botón **Reiniciar** global y redirección automática 3-2-1 a **Médico**.
  - `physician_view.py`: Wizard de 3 pasos (`Resumen clínico`, `Declarado por el paciente + Clasificación`, `Historial RAG`), barra de revisión HITL (`Aprobar`, `Editar`, `Rechazar`) e inspector inferior (`Estado`, `Explicabilidad` TreeSHAP de 10 barras, `Desempeño` con matriz de confusión adaptada a tema claro/oscuro).
  - `explainability_view.py`: Simulador **What-If** (temperatura, SpO₂, FR, FC, edad, sexo y síntomas para `symptom_score`) y comparador de **umbral fijo vs. dinámico** sobre test (`n = 963`) con indicadores verde/rojo/gris y brechas de equidad (*Equalized Odds*) en español.

## Ejecución

```bash
make app         # Local en http://localhost:8501
make docker-up   # Vía Docker Compose en http://localhost:8501
```
