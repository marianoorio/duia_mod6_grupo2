"""Utilities for resolving versioned raw data directories and files."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from preconsulta.config import DATA_RAW_DIR
from preconsulta.schemas import ClinicalNotesCorpus, SimulatedPatient

RAW_DIR_PREFIX = "raw-"
RAW_TIMESTAMP_FMT = "%d%m%Y%H%M%S"
DATASET_FILENAME = "pneumonia_consultations.csv"
NOTES_FILENAME = "clinical_notes.json"


def parse_raw_timestamp(path: Path) -> datetime:
    """Parse timestamp from `raw-ddmmyyyyhhmmss` directory or zip stem."""
    stem = path.stem if path.is_file() else path.name
    ts_str = stem.removeprefix(RAW_DIR_PREFIX)
    return datetime.strptime(ts_str, RAW_TIMESTAMP_FMT)


def get_latest_raw_dir(raw_root: Path = DATA_RAW_DIR) -> Path | None:
    """Return the latest unzipped `raw-ddmmyyyyhhmmss` directory, or None if not found."""
    candidates: list[tuple[datetime, Path]] = []
    if not raw_root.exists():
        return None
    for entry in raw_root.iterdir():
        if entry.is_dir() and entry.name.startswith(RAW_DIR_PREFIX):
            try:
                candidates.append((parse_raw_timestamp(entry), entry))
            except ValueError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def get_dataset_path(raw_root: Path = DATA_RAW_DIR) -> Path:
    """Resolve the path to `pneumonia_consultations.csv` in the latest versioned raw folder."""
    latest = get_latest_raw_dir(raw_root)
    if latest is not None:
        return latest / DATASET_FILENAME
    return raw_root / DATASET_FILENAME


def get_notes_path(raw_root: Path = DATA_RAW_DIR) -> Path:
    """Resolve the path to `clinical_notes.json` in the latest versioned raw folder."""
    latest = get_latest_raw_dir(raw_root)
    if latest is not None:
        return latest / NOTES_FILENAME
    return raw_root / NOTES_FILENAME


def load_patient_catalog(raw_root: Path = DATA_RAW_DIR) -> list[SimulatedPatient]:
    """Load the simulated patient catalog from the latest versioned `clinical_notes.json`."""
    notes_path = get_notes_path(raw_root)
    if not notes_path.exists():
        return []
    raw = json.loads(notes_path.read_text(encoding="utf-8"))
    corpus = ClinicalNotesCorpus.model_validate(raw)
    return corpus.patients
