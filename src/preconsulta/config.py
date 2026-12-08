"""Centralized paths and environment configuration for the Pneumonia Pre-Consultation Assistant."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dotenv import load_dotenv

# Repository root (src/preconsulta/config.py -> ../../)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EVAL_DIR = PROJECT_ROOT / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"

CHROMA_DIR = DATA_PROCESSED_DIR / "chroma_db"
NOSQL_DB_PATH = DATA_PROCESSED_DIR / "sessions_nosql.json"

MODEL_PATH = MODELS_DIR / "hgb_pneumonia.joblib"
XGBOOST_MODEL_PATH = MODELS_DIR / "xgb_pneumonia.joblib"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logreg.joblib"
SURROGATE_PATH = MODELS_DIR / "surrogate_tree.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_COLLECTION_NAME = "clinical_notes_pneumonia"

load_dotenv(PROJECT_ROOT / ".env")


def get_groq_api_key() -> str | None:
    """Return the configured Groq API key, or None if missing/placeholder."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key in {"gsk_replace_with_your_key", "gsk_reemplazar_con_tu_clave"}:
        return None
    return key


def get_groq_model() -> str:
    """Return the Groq model name used for clinical summary generation."""
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()


def get_groq_judge_model() -> str:
    """Return the Groq model name used for LLM-as-a-judge evaluation."""
    return os.getenv("GROQ_JUDGE_MODEL", "qwen/qwen3.8-27b").strip()


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key, or None if missing/placeholder."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key in {"AIza_replace_with_your_key", "your_gemini_api_key"}:
        return None
    return key


def get_gemini_model() -> str:
    """Return the Gemini model name used for optional LLM risk decisions."""
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()


def get_rag_threshold() -> float:
    """Return the cosine similarity threshold for RAG retrieval."""
    return float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.38"))


def get_ml_threshold() -> float:
    """Return the clinical decision threshold for the pneumonia classifier."""
    return float(os.getenv("ML_DECISION_THRESHOLD", "0.21"))


def get_ml_adapter() -> str:
    """Return the default ML predictor adapter name (`hgb` or `logreg`)."""
    return os.getenv("ML_ADAPTER", "hgb").strip().lower()
