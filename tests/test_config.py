"""Initial configuration and package smoke tests."""

from preconsulta import __version__
from preconsulta.config import (
    PROJECT_ROOT,
    get_groq_api_key,
    get_ml_threshold,
    get_rag_threshold,
)
from preconsulta.schemas import CLINICAL_RANGES


def test_package_version_and_paths():
    assert __version__ == "0.1.0"
    assert PROJECT_ROOT.name == "mod6-tpe-grupo2"
    assert "temperature" in CLINICAL_RANGES
    assert get_rag_threshold() == 0.38
    assert get_ml_threshold() == 0.21


def test_missing_api_key_returns_none(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert get_groq_api_key() is None
    monkeypatch.setenv("GROQ_API_KEY", "gsk_replace_with_your_key")
    assert get_groq_api_key() is None
