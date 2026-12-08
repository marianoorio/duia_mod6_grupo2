"""Reproducibly generate, zip, and unzip versioned raw clinical datasets.

Outputs are stored in `data/raw/raw-ddmmyyyyhhmmss/` alongside a copy of
`data_config.json`. Unzipped `raw-*` directories are git-ignored; only the
`.zip` archives are committed.

Usage:
    make data
    make data-zip
    make data-unzip
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from preconsulta.config import DATA_RAW_DIR
from preconsulta.data_utils import (
    DATASET_FILENAME,
    NOTES_FILENAME,
    RAW_DIR_PREFIX,
    RAW_TIMESTAMP_FMT,
    get_latest_raw_dir,
    parse_raw_timestamp,
)
from preconsulta.schemas import BASE_FEATURE_COLUMNS, ClinicalNotesCorpus, DataGenerationConfig

DATA_DIR = Path(__file__).resolve().parent
DATA_CONFIG_PATH = DATA_DIR / "data_config.json"
PATIENTS_SOURCE_PATH = DATA_DIR / "patients.json"
NOTES_SOURCE_PATH = DATA_DIR / "notes.json"


def load_data_config(path: Path = DATA_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate synthetic dataset generation parameters from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    validated = DataGenerationConfig.model_validate(raw)
    return validated.model_dump()


def generate_synthetic_dataset(
    n_samples: int | None = None,
    seed: int | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Generate synthetic outpatient consultations using `data_config.json` parameters."""
    cfg = config or load_data_config()
    n = n_samples if n_samples is not None else int(cfg["n_samples"])
    rng = np.random.default_rng(seed if seed is not None else int(cfg["seed"]))

    sex_cfg = cfg["sex_distribution"]
    sex = rng.choice(sex_cfg["values"], size=n, p=sex_cfg["probabilities"])

    groups = cfg["age_groups"]
    age_group_idx = rng.choice(len(groups), size=n, p=[g["prob"] for g in groups])

    age = np.empty(n, dtype=int)
    p_copd = np.empty(n, dtype=float)
    for idx, grp in enumerate(groups):
        mask = age_group_idx == idx
        age[mask] = rng.integers(grp["min"], grp["max"], size=int(mask.sum()))
        p_copd[mask] = grp["copd_prevalence"]
    copd = rng.binomial(1, p_copd)

    lat = cfg["latent_severity"]
    base_latent = (
        lat["intercept"]
        + lat["age_coef"] * (age - lat["age_center"])
        + lat["copd_coef"] * copd
        + rng.normal(0, lat["noise_std"], size=n)
    )
    severity = 1.0 / (1.0 + np.exp(-base_latent))

    v = cfg["vitals"]
    temperature = np.clip(
        v["temperature"]["base"]
        + v["temperature"]["severity_coef"] * severity
        + rng.normal(0, v["temperature"]["noise_std"], size=n),
        v["temperature"]["min"],
        v["temperature"]["max"],
    )
    spo2 = np.clip(
        np.round(
            v["spo2"]["base"]
            + v["spo2"]["severity_coef"] * severity
            + v["spo2"]["copd_coef"] * copd
            + rng.normal(0, v["spo2"]["noise_std"], size=n)
        ),
        v["spo2"]["min"],
        v["spo2"]["max"],
    )
    respiratory_rate = np.clip(
        np.round(
            v["respiratory_rate"]["base"]
            + v["respiratory_rate"]["severity_coef"] * severity
            + v["respiratory_rate"]["copd_coef"] * copd
            + rng.normal(0, v["respiratory_rate"]["noise_std"], size=n)
        ),
        v["respiratory_rate"]["min"],
        v["respiratory_rate"]["max"],
    )
    heart_rate = np.clip(
        np.round(
            v["heart_rate"]["base"]
            + v["heart_rate"]["severity_coef"] * severity
            + v["heart_rate"]["temp_coef"] * (temperature - v["heart_rate"]["temp_center"])
            + rng.normal(0, v["heart_rate"]["noise_std"], size=n)
        ),
        v["heart_rate"]["min"],
        v["heart_rate"]["max"],
    )

    sym = cfg["symptoms"]
    productive_cough = rng.binomial(
        1,
        np.clip(
            sym["productive_cough"]["base"] + sym["productive_cough"]["severity_coef"] * severity,
            sym["productive_cough"]["min"],
            sym["productive_cough"]["max"],
        ),
    )
    dyspnea = rng.binomial(
        1,
        np.clip(
            sym["dyspnea"]["base"] + sym["dyspnea"]["severity_coef"] * severity + sym["dyspnea"]["copd_coef"] * copd,
            sym["dyspnea"]["min"],
            sym["dyspnea"]["max"],
        ),
    )
    pleuritic_pain = rng.binomial(
        1,
        np.clip(
            sym["pleuritic_pain"]["base"] + sym["pleuritic_pain"]["severity_coef"] * severity,
            sym["pleuritic_pain"]["min"],
            sym["pleuritic_pain"]["max"],
        ),
    )

    w = cfg["outcome_logit"]
    logit = (
        w["intercept"]
        + w["temperature_coef"] * (temperature - w["temperature_center"])
        + w["spo2_coef"] * (spo2 - w["spo2_center"])
        + w["respiratory_rate_coef"] * (respiratory_rate - w["respiratory_rate_center"])
        + w["heart_rate_coef"] * (heart_rate - w["heart_rate_center"])
        + w["age_coef"] * (age - w["age_center"])
        + w["productive_cough_coef"] * productive_cough
        + w["dyspnea_coef"] * dyspnea
        + w["pleuritic_pain_coef"] * pleuritic_pain
        + w["copd_coef"] * copd
        + w["interaction_hypoxia_tachypnea"] * ((spo2 <= 93) & (respiratory_rate >= 22)).astype(float)
        + w["interaction_fever_pleurisy"] * ((temperature >= 38.3) & (pleuritic_pain == 1)).astype(float)
        + w["interaction_young_normoxia"] * ((age < 40) & (spo2 >= 95)).astype(float)
        + rng.normal(0, w["noise_std"], size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    pneumonia_72h = rng.binomial(1, prob)

    hr_float = heart_rate.astype(float)
    miss_mask = rng.random(n) < float(cfg["heart_rate_missing_rate"])
    hr_float[miss_mask] = np.nan

    return pd.DataFrame(
        {
            "temperature": np.round(temperature, v["temperature"]["decimals"]),
            "spo2": spo2.astype(int),
            "respiratory_rate": respiratory_rate.astype(int),
            "heart_rate": hr_float,
            "age": age.astype(int),
            "sex": sex,
            "productive_cough": productive_cough.astype(int),
            "dyspnea": dyspnea.astype(int),
            "pleuritic_pain": pleuritic_pain.astype(int),
            "copd": copd.astype(int),
            "pneumonia_72h": pneumonia_72h.astype(int),
        }
    )


def build_simulated_notes(
    patients_path: Path = PATIENTS_SOURCE_PATH,
    notes_path: Path = NOTES_SOURCE_PATH,
) -> ClinicalNotesCorpus:
    """Load and validate simulated patients and clinical notes against Pydantic schemas."""
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    notes = json.loads(notes_path.read_text(encoding="utf-8"))
    return ClinicalNotesCorpus(patients=patients, notes=notes)


def generate_versioned_raw(
    raw_root: Path = DATA_RAW_DIR,
    config_path: Path = DATA_CONFIG_PATH,
    timestamp: str | None = None,
) -> Path:
    """Generate a versioned `raw-ddmmyyyyhhmmss` folder with data and config snapshot."""
    ts = timestamp or datetime.now().strftime(RAW_TIMESTAMP_FMT)
    target_dir = raw_root / f"{RAW_DIR_PREFIX}{ts}"
    target_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_data_config(config_path)
    df = generate_synthetic_dataset(config=cfg)
    expected_cols = {*BASE_FEATURE_COLUMNS, "sex", "pneumonia_72h"}
    if set(df.columns) != expected_cols:
        raise ValueError(f"Generated dataset columns mismatch: {set(df.columns)} != {expected_cols}")

    dataset_path = target_dir / DATASET_FILENAME
    df.to_csv(dataset_path, index=False)

    corpus = build_simulated_notes()
    notes_path = target_dir / NOTES_FILENAME
    notes_path.write_text(corpus.model_dump_json(indent=2), encoding="utf-8")

    shutil.copy2(config_path, target_dir / config_path.name)

    prevalence = df["pneumonia_72h"].mean()
    hr_missing = df["heart_rate"].isna().mean()
    print(f"Versioned raw data created at: {target_dir}")
    print(f"  - {DATASET_FILENAME}: {len(df)} rows (prevalence={prevalence:.1%}, missing heart_rate={hr_missing:.1%})")
    print(f"  - {NOTES_FILENAME}: {len(corpus.patients)} patients, {len(corpus.notes)} notes")
    print(f"  - Snapshot saved: {config_path.name}")
    return target_dir


def zip_latest_raw(raw_root: Path = DATA_RAW_DIR) -> Path:
    """Compress the latest `raw-ddmmyyyyhhmmss` directory into `<name>.zip`."""
    latest_dir = get_latest_raw_dir(raw_root)
    if latest_dir is None:
        raise FileNotFoundError(f"No versioned raw-* directory found in {raw_root}. Run `make data` first.")

    zip_path = raw_root / f"{latest_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(latest_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{latest_dir.name}/{file_path.relative_to(latest_dir)}")
    print(f"Compressed {latest_dir.name} -> {zip_path}")
    return zip_path


def unzip_latest_raw(raw_root: Path = DATA_RAW_DIR) -> Path:
    """Extract the latest `raw-ddmmyyyyhhmmss.zip` archive into `data/raw/`."""
    zips: list[tuple[datetime, Path]] = []
    if raw_root.exists():
        for entry in raw_root.iterdir():
            if entry.is_file() and entry.name.startswith(RAW_DIR_PREFIX) and entry.suffix == ".zip":
                try:
                    zips.append((parse_raw_timestamp(entry), entry))
                except ValueError:
                    continue
    if not zips:
        raise FileNotFoundError(f"No raw-*.zip archive found in {raw_root}.")

    zips.sort(key=lambda item: item[0], reverse=True)
    latest_zip = zips[0][1]
    with zipfile.ZipFile(latest_zip, "r") as zf:
        zf.extractall(raw_root)

    extracted_dir = raw_root / latest_zip.stem
    print(f"Extracted {latest_zip.name} -> {extracted_dir}")
    return extracted_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate, zip, or unzip versioned raw data.")
    parser.add_argument(
        "action",
        nargs="?",
        default="generate",
        choices=["generate", "zip", "unzip"],
        help="Action to run (default: generate)",
    )
    args = parser.parse_args()

    if args.action == "generate":
        generate_versioned_raw()
    elif args.action == "zip":
        zip_latest_raw()
    elif args.action == "unzip":
        unzip_latest_raw()


if __name__ == "__main__":
    main()
