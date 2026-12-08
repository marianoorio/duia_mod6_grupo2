"""Automated test verifying all 6 benchmark cases pass deterministic checks."""

import json

from preconsulta.config import EVAL_DIR
from preconsulta.evaluator import evaluate_benchmark


def test_benchmark_all_six_cases_pass_deterministic_offline():
    cases = json.loads((EVAL_DIR / "benchmark_cases.json").read_text(encoding="utf-8"))
    assert len(cases) == 6

    report = evaluate_benchmark(cases, use_llm=False, use_judge=False)
    assert report["total_cases"] == 6
    assert report["deterministic_passed"] == 6
    assert report["deterministic_pass_rate"] == 1.0
