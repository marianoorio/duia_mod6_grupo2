"""Simulation view: What-If clinical simulator and model-reactive test subgroup/fairness explorer."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from app.components.gauge import render_probability_ring_html
from preconsulta.config import METRICS_PATH, MODEL_PATH, get_gemini_api_key
from preconsulta.ml_service import AVAILABLE_ML_ADAPTERS, get_ml_service
from preconsulta.schemas import PatientIntake


def _compute_equalized_odds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    masks: list[np.ndarray],
) -> float:
    """Compute max(|TPR_i - TPR_j|, |FPR_i - FPR_j|) across subgroup masks."""
    tprs: list[float] = []
    fprs: list[float] = []
    for mask in masks:
        yt, yp = y_true[mask], y_pred[mask]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        tprs.append(tp / (tp + fn) if (tp + fn) else 0.0)
        fprs.append(fp / (fp + tn) if (fp + tn) else 0.0)
    return max(max(tprs) - min(tprs), max(fprs) - min(fprs))


def _compute_subgroup_snapshot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sex_arr: np.ndarray,
    age_arr: np.ndarray,
    threshold: float,
) -> tuple[list[dict[str, Any]], float, float]:
    """Compute subgroup metrics and equalized-odds gaps at `threshold`."""
    y_pred_all = (y_prob >= threshold).astype(int)
    rows: list[dict[str, Any]] = []
    for label, mask in [
        ("Todos", np.ones_like(y_true, dtype=bool)),
        ("Femenino", sex_arr == "F"),
        ("Masculino", sex_arr == "M"),
        ("Menos de 40", age_arr < 40),
        ("40 a 64", (age_arr >= 40) & (age_arr < 65)),
        ("65 o más", age_arr >= 65),
    ]:
        yt, yp = y_true[mask], y_pred_all[mask]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        rows.append(
            {
                "Subgrupo": label,
                "n": int(mask.sum()),
                "Positivos": int(yt.sum()),
                "sens": round(sens, 3),
                "spec": round(spec, 3),
                "fnr": round(fnr, 3),
            }
        )
    eq_sex = _compute_equalized_odds(y_true, y_pred_all, [sex_arr == "F", sex_arr == "M"])
    eq_age = _compute_equalized_odds(
        y_true,
        y_pred_all,
        [age_arr < 40, (age_arr >= 40) & (age_arr < 65), age_arr >= 65],
    )
    return rows, eq_sex, eq_age


def _delta_color_css(dyn_val: float, fix_val: float, higher_is_better: bool) -> str:
    """Return CSS color string comparing dynamic vs fixed metric."""
    diff = dyn_val - fix_val
    if abs(diff) < 1e-6:
        return "color: #9CA3AF"
    is_better = diff > 0 if higher_is_better else diff < 0
    return "color: #22C55E; font-weight: 600" if is_better else "color: #EF4444; font-weight: 600"


def render_explainability_view() -> None:
    """Render interactive What-If and threshold/fairness simulations with model selection."""
    st.subheader("Simulación y Análisis de Escenarios")

    if not MODEL_PATH.exists():
        st.warning("Modelo no entrenado aún. Ejecutá `make train`.")
        return

    adapter_keys = [k for k in AVAILABLE_ML_ADAPTERS if k != "gemini" or get_gemini_api_key()]
    default_adapter = st.session_state.get("active_ml_adapter", "hgb")
    sim_adapter = st.selectbox(
        "Modelo a simular:",
        adapter_keys,
        index=adapter_keys.index(default_adapter) if default_adapter in adapter_keys else 0,
        format_func=lambda k: AVAILABLE_ML_ADAPTERS[k],
        key="sim_model_adapter",
    )
    ml_service = get_ml_service(sim_adapter)
    intake: PatientIntake | None = st.session_state.get("last_intake")

    st.markdown("#### Simulador interactivo *What-If*")
    base = (
        intake.model_dump()
        if intake
        else {
            "temperature": 38.5,
            "spo2": 93,
            "respiratory_rate": 24,
            "heart_rate": 98,
            "age": 60,
            "sex": "M",
            "productive_cough": True,
            "dyspnea": True,
            "pleuritic_pain": False,
            "copd": False,
        }
    )
    w1, w2, w3, w4, w5, w6 = st.columns([1.2, 1.2, 1.2, 1.2, 1.2, 0.9])
    sim_temp = w1.slider("Temperatura (°C)", 35.0, 41.0, float(np.clip(base.get("temperature") or 38.0, 35.0, 41.0)), 0.1)
    sim_spo2 = w2.slider("SpO₂ (%)", 80, 100, int(np.clip(base.get("spo2") or 94, 80, 100)), 1)
    sim_fr = w3.slider("Frec. resp. (rpm)", 10, 40, int(np.clip(base.get("respiratory_rate") or 22, 10, 40)), 1)
    sim_fc = w4.slider("Frec. card. (lpm)", 50, 140, int(np.clip(base.get("heart_rate") or 90, 50, 140)), 1)
    sim_age = w5.slider("Edad (años)", 18, 95, int(np.clip(base.get("age") or 55, 18, 95)), 1)
    sim_sex = w6.selectbox(
        "Sexo",
        ["F", "M"],
        index=0 if base.get("sex", "M") == "F" else 1,
        format_func=lambda s: "Femenino" if s == "F" else "Masculino",
    )

    s1, s2, s3, s4, s5 = st.columns([1.1, 1.0, 1.1, 1.0, 1.4], vertical_alignment="center")
    sim_cough = s1.checkbox("Tos productiva", value=bool(base.get("productive_cough", True)), key="sim_cough")
    sim_dysp = s2.checkbox("Disnea", value=bool(base.get("dyspnea", True)), key="sim_dysp")
    sim_pain = s3.checkbox("Dolor pleurítico", value=bool(base.get("pleuritic_pain", False)), key="sim_pain")
    sim_copd = s4.checkbox("EPOC", value=bool(base.get("copd", False)), key="sim_copd")
    symptom_score = int(sim_cough) + int(sim_dysp) + int(sim_pain)
    s5.caption(f"Carga sintomática (`symptom_score`): **{symptom_score} / 3**")

    try:
        sim_res = ml_service.predict_from_dict(
            {
                **base,
                "temperature": sim_temp,
                "spo2": sim_spo2,
                "respiratory_rate": sim_fr,
                "heart_rate": sim_fc,
                "age": sim_age,
                "sex": sim_sex,
                "productive_cough": sim_cough,
                "dyspnea": sim_dysp,
                "pleuritic_pain": sim_pain,
                "copd": sim_copd,
            }
        )
        st.markdown(
            render_probability_ring_html(
                probability=float(sim_res.probability),
                threshold=float(sim_res.threshold),
                above_threshold=bool(sim_res.above_threshold),
            ),
            unsafe_allow_html=True,
        )
        st.caption(f"{sim_res.model_name} · Carga sintomática: {symptom_score}/3")
    except Exception as exc:
        st.error(f"Error al usar el modelo `{sim_adapter}` ({type(exc).__name__}): {exc}")

    if sim_adapter == "gemini":
        st.divider()
        st.info("Gemini es un evaluador LLM zero-shot: la simulación de umbral sobre el test (`n = 963`) aplica únicamente a los modelos estadísticos entrenados (`HGB`, `XGBoost`, `LogReg`).")
    elif METRICS_PATH.exists():
        st.divider()
        st.markdown(f"#### Simulación de umbral en test, subgrupos y Fairness (`{AVAILABLE_ML_ADAPTERS[sim_adapter]}`)")
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        test_preds = metrics.get("test_predictions_for_interactive_ui", {})
        if test_preds:
            if sim_adapter == "logreg":
                default_thr = float(metrics.get("baseline_logistic_regression", {}).get("threshold", 0.24))
                prob_key = "baseline_y_prob" if "baseline_y_prob" in test_preds else "y_prob"
            elif sim_adapter == "xgb":
                default_thr = float(metrics.get("xgboost", {}).get("threshold", metrics.get("threshold", 0.21)))
                prob_key = "xgb_y_prob" if "xgb_y_prob" in test_preds else "y_prob"
            else:
                default_thr = float(metrics.get("gradient_boosting_final", {}).get("threshold", metrics.get("threshold", 0.21)))
                prob_key = "y_prob"
            col_fix, col_dyn = st.columns([1.2, 2.8], gap="medium")
            fixed_thr = col_fix.number_input(
                "Umbral fijo (referencia):",
                min_value=0.10,
                max_value=0.70,
                value=default_thr,
                step=0.01,
                format="%.2f",
                key=f"sim_thr_fixed_{sim_adapter}",
            )
            thr_slider = col_dyn.slider(
                "Umbral dinámico (explorar en test `n = 963`):",
                0.10,
                0.70,
                default_thr,
                0.01,
                key=f"sim_thr_slider_{sim_adapter}",
            )
            y_true = np.asarray(test_preds["y_true"])
            y_prob = np.asarray(test_preds[prob_key])
            sex_arr = np.asarray(test_preds["sex"])
            age_arr = np.asarray(test_preds["edad"] if "edad" in test_preds else test_preds["age"])

            fix_rows, eq_sex_fix, eq_age_fix = _compute_subgroup_snapshot(
                y_true, y_prob, sex_arr, age_arr, float(fixed_thr)
            )
            dyn_rows, eq_sex_dyn, eq_age_dyn = _compute_subgroup_snapshot(
                y_true, y_prob, sex_arr, age_arr, float(thr_slider)
            )

            disp_rows: list[dict[str, Any]] = []
            style_matrix: list[list[str]] = []
            for f_row, d_row in zip(fix_rows, dyn_rows):
                disp_rows.append(
                    {
                        "Subgrupo": d_row["Subgrupo"],
                        "n": d_row["n"],
                        "Positivos": d_row["Positivos"],
                        "Sensibilidad (fijo → din.)": f"{f_row['sens']:.3f} → {d_row['sens']:.3f}",
                        "Especificidad (fijo → din.)": f"{f_row['spec']:.3f} → {d_row['spec']:.3f}",
                        "Tasa falsos neg. (fijo → din.)": f"{f_row['fnr']:.3f} → {d_row['fnr']:.3f}",
                    }
                )
                style_matrix.append(
                    [
                        "",
                        "",
                        "",
                        _delta_color_css(d_row["sens"], f_row["sens"], higher_is_better=True),
                        _delta_color_css(d_row["spec"], f_row["spec"], higher_is_better=True),
                        _delta_color_css(d_row["fnr"], f_row["fnr"], higher_is_better=False),
                    ]
                )

            comp_df = pd.DataFrame(disp_rows)
            styled_df = comp_df.style.apply(
                lambda _df: pd.DataFrame(style_matrix, index=comp_df.index, columns=comp_df.columns),
                axis=None,
            )
            st.dataframe(styled_df, width="stretch", hide_index=True)

            f1, f2 = st.columns(2)
            diff_sex = eq_sex_dyn - eq_sex_fix
            diff_age = eq_age_dyn - eq_age_fix
            f1.metric(
                "Brecha de equidad (Equalized Odds) · Sexo",
                f"{eq_sex_dyn:.4f} (fijo: {eq_sex_fix:.4f})",
                delta=f"{diff_sex:+.4f}" if abs(diff_sex) >= 1e-6 else "0.0000 (igual)",
                delta_color="off" if abs(diff_sex) < 1e-6 else "inverse",
                help="Diferencia máxima entre Femenino y Masculino en sensibilidad (TPR) y falsos positivos (FPR). Más cercano a 0 es más equitativo.",
            )
            f2.metric(
                "Brecha de equidad (Equalized Odds) · Edad",
                f"{eq_age_dyn:.4f} (fijo: {eq_age_fix:.4f})",
                delta=f"{diff_age:+.4f}" if abs(diff_age) >= 1e-6 else "0.0000 (igual)",
                delta_color="off" if abs(diff_age) < 1e-6 else "inverse",
                help="Diferencia máxima entre franjas etarias en sensibilidad (TPR) y falsos positivos (FPR). Más cercano a 0 es más equitativo.",
            )
