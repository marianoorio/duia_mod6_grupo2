# Modelos de Machine Learning, Explicabilidad y Fairness (`models/`)

Esta carpeta contiene el script de entrenamiento (`train_model.py`) y todos los artefactos serializados para la estimación de riesgo de neumonía (`pneumonia_72h`).

## Artefactos generados por `make train`

- `hgb_pneumonia.joblib` — Modelo principal: `HistGradientBoostingClassifier` + `ClinicalFeatureEngineer` (`symptom_score`), calibrado con umbral **`0.21`** (`AUROC = 0.8712`).
- `xgb_pneumonia.joblib` — Modelo alternativo: `XGBClassifier` + `ClinicalFeatureEngineer` (`symptom_score`), calibrado con umbral **`0.21`** (`AUROC = 0.8711`).
- `baseline_logreg.joblib` — Baseline lineal: `SimpleImputer(median)` + `StandardScaler()` + `LogisticRegression`, calibrado con umbral **`0.24`** (`AUROC = 0.8791`).
- `surrogate_tree.joblib` — Árbol de decisión global interpretable (`max_depth=3`) que aproxima las decisiones del clasificador principal (`fidelidad ~86.7%`).
- `metrics.json` — Reporte completo de métricas en test (`n = 963`), importancias por permutación, subgrupos por sexo/franja etaria, métricas de *fairness* y probabilidades `y_prob`, `xgb_y_prob` y `baseline_y_prob` para el simulador interactivo.

## Decisiones técnicas

1. **Split estratificado 80/20 previo a todo preprocesamiento (`3.849` train / `963` test):** evita cualquier *data leakage*.
2. **Normalización selectiva:**
   - `LogisticRegression` normaliza con `StandardScaler()` e imputa faltantes por mediana para que variables en distintas escalas (`°C`, `%`, `0/1`) reciban penalización L2 homogénea.
   - `HistGradientBoosting` y `XGBoost` **no** escalan las variables y manejan `heart_rate = NaN` de forma nativa, manteniendo unidades clínicas legibles en TreeSHAP.
3. **Feature Engineering (`symptom_score`):** `ClinicalFeatureEngineer` calcula `productive_cough + dyspnea + pleuritic_pain` (`0–3`) dentro del `Pipeline`, sumando una 10.ª variable predictiva.
4. **Calibración de umbral por modelo (Índice de Youden OOF):** cada modelo calibra su propio umbral maximizando `Sensibilidad + Especificidad - 1` sobre predicciones *out-of-fold* de entrenamiento (`cv = 5`), priorizando sensibilidad clínica sobre el corte ingenuo `0.50`.
5. **Explicabilidad (XAI):**
   - `HGBPredictorAdapter` usa `shap.TreeExplainer`.
   - `XGBPredictorAdapter` usa `pred_contribs=True` nativo de `xgboost.DMatrix` (evita incompatibilidades de `shap` con `XGBoost 3.x`).
   - `LogRegPredictorAdapter` descompone el aporte lineal exacto `coef_i * x_scaled_i`.
   - `GeminiPredictorAdapter` (opcional con `GEMINI_API_KEY`) devuelve probabilidad *zero-shot* y factores cualitativos con umbral `0.50` y timeout de `10 s`.

## Cómo entrenar

```bash
# En local:
make train

# O dentro de Docker (compartiendo ./models con el host):
docker compose run --rm app python models/train_model.py
```
