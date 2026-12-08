"""Pydantic schema for declarative synthetic dataset generation configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SexDistributionConfig(BaseModel):
    values: list[Literal["F", "M"]]
    probabilities: list[float]


class AgeGroupConfig(BaseModel):
    name: str
    min: int
    max: int
    prob: float
    copd_prevalence: float


class LatentSeverityConfig(BaseModel):
    intercept: float
    age_center: float
    age_coef: float
    copd_coef: float
    noise_std: float


class VitalSignGenConfig(BaseModel):
    base: float
    severity_coef: float
    noise_std: float
    min: float
    max: float
    copd_coef: float = 0.0
    temp_center: float = 37.0
    temp_coef: float = 0.0
    decimals: int = 0


class VitalsGenConfig(BaseModel):
    temperature: VitalSignGenConfig
    spo2: VitalSignGenConfig
    respiratory_rate: VitalSignGenConfig
    heart_rate: VitalSignGenConfig


class SymptomGenConfig(BaseModel):
    base: float
    severity_coef: float
    min: float
    max: float
    copd_coef: float = 0.0


class SymptomsGenConfig(BaseModel):
    productive_cough: SymptomGenConfig
    dyspnea: SymptomGenConfig
    pleuritic_pain: SymptomGenConfig


class OutcomeLogitConfig(BaseModel):
    intercept: float
    temperature_center: float
    temperature_coef: float
    spo2_center: float
    spo2_coef: float
    respiratory_rate_center: float
    respiratory_rate_coef: float
    heart_rate_center: float
    heart_rate_coef: float
    age_center: float
    age_coef: float
    productive_cough_coef: float
    dyspnea_coef: float
    pleuritic_pain_coef: float
    copd_coef: float
    interaction_hypoxia_tachypnea: float
    interaction_fever_pleurisy: float
    interaction_young_normoxia: float
    noise_std: float


class DataGenerationConfig(BaseModel):
    """Validated configuration schema for `data/data_config.json`."""

    seed: int = Field(..., ge=0)
    n_samples: int = Field(..., gt=0)
    heart_rate_missing_rate: float = Field(..., ge=0.0, le=1.0)
    sex_distribution: SexDistributionConfig
    age_groups: list[AgeGroupConfig]
    latent_severity: LatentSeverityConfig
    vitals: VitalsGenConfig
    symptoms: SymptomsGenConfig
    outcome_logit: OutcomeLogitConfig
