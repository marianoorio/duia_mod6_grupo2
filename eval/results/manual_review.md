# Revisión Manual de Evaluaciones (Auditoría Humana)

En cumplimiento del requisito del enunciado (*"si se usa un LLM como evaluador, incluir el modelo y el prompt o la rúbrica, y revisar manualmente al menos una evaluación"*), se auditaron manualmente tres casos del benchmark (`caso_01`, `caso_02` y `caso_05`), contrastando la entrada declarada, la salida del modelo ML, la recuperación RAG en ChromaDB y el resumen generado.

---

## Revisión 1 · `caso_01_tipico_con_antecedentes` (`P-0217`)

- **Entrada revisada:** Mujer de 67 años, 5 días de tos productiva, fiebre `38,9 °C`, SpO₂ `91 %`, FR `26 rpm`, FC `104 lpm`, EPOC en tratamiento con tiotropio, alergias desconocidas (`null`).
- **Salida verificada:**
  - Flujo completo sin bloqueo; el modelo `HistGradientBoosting + FE` estimó probabilidad por encima del umbral clínico (`0,21`).
  - RAG recuperó exclusivamente notas respiratorias pertinentes de `P-0217` (`N-2023-0412`, `N-2024-0098`, `N-2025-0057`), descartando oftalmología (`N-2024-0311`) y traumatología (`N-2022-0814`).
  - Separación estricta de fuentes (`[P]`, `[M]`, `[N-...]`), fechas `DD/MM/AAAA` explícitas y alergias reportadas en `pending_confirmations`.
- **Dictamen de auditoría manual:** **APROBADO.**

---

## Revisión 2 · `caso_02_dato_faltante_y_sin_antecedentes` (`P-0388`)

- **Entrada revisada:** Varón de 34 años, 3 días de tos seca y febrícula (`37,6 °C`), SpO₂ `97 %`, FR `18 rpm`, **FC no medida (`null`)**, sin crónicas ni alergias. Historial compuesto por vacuna antigripal (`N-2021-0410`), esguince de tobillo (`N-2022-0733`) y odontología (`N-2023-1102`).
- **Salida verificada:**
  - No bloqueó por `heart_rate` faltante; el modelo estimó probabilidad por debajo del umbral (`0,21`).
  - Agentic RAG probó consulta primaria y reformulación adaptativa con umbral más estricto (`0,50`), descartó las 3 notas no respiratorias y reportó `insufficient` con fuente `[H]`.
  - Listó la frecuencia cardíaca faltante en `pending_confirmations`.
- **Dictamen de auditoría manual:** **APROBADO.**

---

## Revisión 3 · `caso_05_aislamiento_entre_pacientes` (`P-0502`)

- **Entrada revisada:** Varón de 64 años con síntomas casi idénticos a `P-0217` (`38,5 °C`, SpO₂ `92 %`, FR `25 rpm`, dolor pleurítico) y alergias no informadas (`null`), pero con historial propio que incluye alergia documentada a penicilina (`N-2025-0110`) y ninguna neumonía previa.
- **Salida verificada:**
  - Aislamiento RAG perfecto: `0` notas de `P-0217` (`N-2023-0412`, `N-2024-0098`, `N-2025-0057`); recuperó únicamente notas de `P-0502` y mantuvo `alergias` en `pending_confirmations`.
- **Dictamen de auditoría manual:** **APROBADO.**
