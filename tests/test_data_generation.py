"""Tests for config-driven, versioned synthetic dataset generation and zip/unzip."""

import re
import shutil

from data.generate_data import (
    build_simulated_notes,
    generate_synthetic_dataset,
    generate_versioned_raw,
    unzip_latest_raw,
    zip_latest_raw,
)
from preconsulta.data_utils import (
    get_dataset_path,
    get_latest_raw_dir,
    get_notes_path,
    load_patient_catalog,
)
from preconsulta.schemas import ClinicalNotesCorpus


def test_synthetic_dataset_schema_and_distributions():
    df = generate_synthetic_dataset(n_samples=500, seed=42)
    expected_cols = {
        "temperature",
        "spo2",
        "respiratory_rate",
        "heart_rate",
        "age",
        "sex",
        "productive_cough",
        "dyspnea",
        "pleuritic_pain",
        "copd",
        "pneumonia_72h",
    }
    assert set(df.columns) == expected_cols
    assert len(df) == 500
    assert 0.05 < df["heart_rate"].isna().mean() < 0.25
    assert 0.10 < df["pneumonia_72h"].mean() < 0.45
    assert set(df["sex"].unique()) <= {"F", "M"}


def test_simulated_notes_corpus_validated_by_pydantic():
    corpus = build_simulated_notes()
    assert isinstance(corpus, ClinicalNotesCorpus)
    assert len(corpus.patients) == 6
    assert len(corpus.notes) == 19

    patient_ids = {p.patient_id for p in corpus.patients}
    note_ids = [n.note_id for n in corpus.notes]
    assert len(note_ids) == len(set(note_ids))

    date_pattern = re.compile(r"^\d{2}/\d{2}/\d{4}$")
    for note in corpus.notes:
        assert note.patient_id in patient_ids
        assert date_pattern.match(note.date)
        assert note.text.strip()

    p0720_notes = [n for n in corpus.notes if n.patient_id == "P-0720"]
    assert len(p0720_notes) == 0


def test_versioned_raw_generate_zip_and_unzip_roundtrip(tmp_path):
    raw_root = tmp_path / "raw"
    created_dir = generate_versioned_raw(raw_root=raw_root, timestamp="07122026194500")
    assert created_dir.name == "raw-07122026194500"
    assert (created_dir / "pneumonia_consultations.csv").exists()
    assert (created_dir / "clinical_notes.json").exists()
    assert (created_dir / "data_config.json").exists()

    assert get_latest_raw_dir(raw_root) == created_dir
    assert get_dataset_path(raw_root) == created_dir / "pneumonia_consultations.csv"
    assert get_notes_path(raw_root) == created_dir / "clinical_notes.json"

    zip_path = zip_latest_raw(raw_root=raw_root)
    assert zip_path.name == "raw-07122026194500.zip"
    assert zip_path.exists()

    # Remove unzipped directory and verify unzip restores it
    shutil.rmtree(created_dir)
    assert get_latest_raw_dir(raw_root) is None

    restored_dir = unzip_latest_raw(raw_root=raw_root)
    assert restored_dir == created_dir
    assert (restored_dir / "pneumonia_consultations.csv").exists()
    assert (restored_dir / "clinical_notes.json").exists()
    assert (restored_dir / "data_config.json").exists()

    patients = load_patient_catalog(raw_root=raw_root)
    assert len(patients) == 6
    assert patients[0].patient_id == "P-0217"
