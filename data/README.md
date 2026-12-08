# Datos del proyecto (`data/`)

Esta carpeta contiene la configuración declarativa, las fuentes curadas y el script de generación de datos del asistente de preconsulta médica de neumonía.

## Archivos fuente y configuración

- **`data_config.json`**: define de forma declarativa la semilla, el tamaño de muestra y los parámetros del generador sintético (validado con `DataGenerationConfig`).
- **`patients.json`**: catálogo de los **6 pacientes simulados** (`P-0217`, `P-0388`, `P-0415`, `P-0502`, `P-0611`, `P-0720`).
- **`notes.json`**: **19 notas clínicas** simuladas asociadas a esos pacientes.
- **`generate_data.py`**: lee `data_config.json`, `patients.json` y `notes.json`, los valida contra los esquemas Pydantic (`ClinicalNotesCorpus` en `src/preconsulta/schemas/`) y genera los archivos en `raw/`.

## Referencia de parámetros en `data_config.json`

| Sección / Campo | Qué define |
| :--- | :--- |
| `seed`, `n_samples`, `heart_rate_missing_rate` | Semilla aleatoria (`42`), cantidad de filas (`4.812`) y proporción de mediciones faltantes en frecuencia cardíaca (`0,12` = 12 %). |
| `sex_distribution` | Valores (`F`, `M`) y probabilidades de muestreo (`0,52` / `0,48`). |
| `age_groups` | Franjas etarias (`<40`, `40–64`, `≥65`), su proporción en la cohorte (`prob`) y la prevalencia base de EPOC (`copd_prevalence`) creciente con la edad. |
| `latent_severity` | Estado latente de infección respiratoria baja (`intercept`, `age_center`, `age_coef`, `copd_coef`, `noise_std`) que correlaciona signos vitales y síntomas. |
| `vitals` (`temperature`, `spo2`, `respiratory_rate`, `heart_rate`) | Parámetros para simular signos vitales a partir de `severity` (`base`, `severity_coef`, `copd_coef`, `temp_coef`, `noise_std`) y cotas fisiológicas (`min`, `max`). |
| `symptoms` (`productive_cough`, `dyspnea`, `pleuritic_pain`) | Probabilidad base, efecto de `severity` y límites (`min`, `max`) de cada síntoma binario. |
| `outcome_logit` | Pesos del modelo logístico que genera `pneumonia_72h`: `intercept`, coeficientes (`*_coef`), **valores de centrado clínico (`*_center`)** —ej. `respiratory_rate_center: 17.5` significa que cada `rpm` por encima de `17,5` suma `respiratory_rate_coef` al log-odds—, interacciones no lineales (`interaction_*`) y `noise_std`. |

## ¿Qué se genera y por qué?

Todos los datos son **sintéticos y reproducibles** (`seed=42`) con fines estrictamente académicos, sin información real de pacientes:

1. **`raw/pneumonia_consultations.csv`** (generado por `generate_data.py`):
   - **4.812 consultas ambulatorias sintéticas** por tos o fiebre.
   - Columnas: `temperature`, `spo2`, `respiratory_rate`, `heart_rate`, `age`, `sex`, `productive_cough`, `dyspnea`, `pleuritic_pain`, `copd` y la variable objetivo `pneumonia_72h` (neumonía confirmada por radiografía dentro de las 72 h).
   - **Por qué 4.812 filas:** al aplicar un split estratificado 80/20 (`3.849` train / `963` test), cada subgrupo de sexo y franja etaria conserva ~290–510 casos en test (por ejemplo, `300` pacientes `<40` años con `24` positivos), tamaño suficiente para auditar tasas de error y *fairness* con significancia práctica manteniendo generación y entrenamiento rápidos en cualquier computadora sin GPU.

2. **`raw/clinical_notes.json`** (generado por `generate_data.py`):
   - **6 pacientes simulados** y **19 notas clínicas** con `note_id`, `patient_id`, `date`, `note_type` y `text`.
   - **Por qué 6 pacientes:** cubren los escenarios exigidos por el enunciado (mínimo 5 casos) más el caso borde sin historial:
     - `P-0217`: caso típico de alto riesgo con antecedentes respiratorios (neumonía previa y EPOC) mezclados con notas irrelevantes (oftalmología, traumatología).
     - `P-0388`: caso leve con `heart_rate` faltante y solo notas no respiratorias (`insufficient`).
     - `P-0415`: cuadro de riesgo alto pero solo con notas de otras especialidades (evita alucinar antecedentes).
     - `P-0502`: síntomas casi idénticos a `P-0217` pero sin neumonía previa y con alergia a penicilina (prueba de aislamiento estricto por `patient_id`).
     - `P-0611`: adulta joven (`<40` años) con asma leve, bronquitis previa y dos datos faltantes (`heart_rate`, `allergies`).
     - `P-0720`: paciente nuevo sin notas previas en el historial (`no_history`).

3. **`processed/`** (generado en etapas posteriores):
   - `chroma_db/`: índice vectorial persistente en ChromaDB para búsqueda semántica filtrada por `patient_id`.
   - `sessions_nosql.json`: base documental NoSQL (TinyDB) con sesiones y revisiones médicas (*Human-in-the-Loop*).

## Versionado de datos crudos (`raw-ddmmyyyyhhmmss`)

Los datos generados se guardan en carpetas versionadas con marca temporal `data/raw/raw-ddmmyyyyhhmmss/`, que incluyen:
- `pneumonia_consultations.csv`
- `clinical_notes.json`
- Una copia exacta de `data_config.json` utilizada en esa generación.

Para mantener el repositorio liviano, las carpetas descomprimidas (`data/raw/raw-*/`) están **ignoradas en `.gitignore`** y solo se versiona en Git el archivo comprimido `data/raw/raw-ddmmyyyyhhmmss.zip`.

## Comandos disponibles (`make`)

```bash
make data        # Genera una nueva carpeta versionada data/raw/raw-ddmmyyyyhhmmss/
make data-zip    # Comprime la última carpeta raw-* en data/raw/raw-ddmmyyyyhhmmss.zip
make data-unzip  # Descomprime el último archivo .zip en data/raw/
```
