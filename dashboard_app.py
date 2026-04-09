"""
dashboard_app.py

Streamlit dashboard for the ASHRAE Global Thermal Comfort Database II
decision support system. The app provides thermal discomfort risk prediction,
adaptive action recommendations, model insights, optimization insights, and
scenario exploration in a single Streamlit file.
"""

from __future__ import annotations

import ast
from itertools import product
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# Configuration
# =============================================================================

st.set_page_config(
    page_title="Thermal Comfort Decision Support System",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_DIR / "outputs"
ML_OUTPUTS_DIR = PROJECT_DIR / "ml_outputs"
OPTIMIZATION_OUTPUTS_DIR = PROJECT_DIR / "optimization_outputs"

CLEANED_DATA_PATH = OUTPUTS_DIR / "cleaned_dataset.csv"
BEST_MODEL_PATH = ML_OUTPUTS_DIR / "best_model.joblib"
BEST_PREPROCESSOR_PATH = ML_OUTPUTS_DIR / "best_preprocessor.joblib"
FEATURE_IMPORTANCE_PATH = ML_OUTPUTS_DIR / "feature_importance.csv"
MODEL_COMPARISON_PATH = ML_OUTPUTS_DIR / "model_comparison.csv"
TEST_SET_PREDICTIONS_PATH = ML_OUTPUTS_DIR / "test_set_predictions.csv"
CASE_LEVEL_RECOMMENDATIONS_PATH = OPTIMIZATION_OUTPUTS_DIR / "case_level_recommendations.csv"
OPTIMIZATION_SUMMARY_PATH = OPTIMIZATION_OUTPUTS_DIR / "optimization_summary.csv"
LAMBDA_SENSITIVITY_PATH = OPTIMIZATION_OUTPUTS_DIR / "lambda_sensitivity_results.csv"

ACTION_VARS = ["fan", "window", "heater", "blind_curtain", "door"]
ACTION_COSTS = {
    "fan": 0.10,
    "window": 0.15,
    "heater": 0.30,
    "blind_curtain": 0.05,
    "door": 0.05,
}
MAX_CHANGES = 2
CONFLICT_CONSTRAINTS = [("heater", "window"), ("heater", "fan")]

DISPLAY_LABELS = {
    "ta": "Air Temperature (ta, deg C)",
    "top": "Operative Temperature (top, deg C)",
    "tr": "Mean Radiant Temperature (tr, deg C)",
    "rh": "Indoor Relative Humidity (rh, %)",
    "vel": "Air Speed (vel, m/s)",
    "clo": "Clothing Insulation (clo)",
    "met": "Metabolic Rate (met)",
    "t_out": "Outdoor Temperature (t_out, deg C)",
    "t_out_isd": "Outdoor Temperature ISD (t_out_isd, deg C)",
    "t_mot_isd": "Running Mean Outdoor Temp (t_mot_isd, deg C)",
    "rh_out": "Outdoor Relative Humidity (rh_out, %)",
    "rh_out_isd": "Outdoor Relative Humidity ISD (rh_out_isd, %)",
    "building_type": "Building Type",
    "cooling_type": "Cooling Type",
    "climate": "Climate",
    "season": "Season",
    "country": "Country",
    "fan": "Fan",
    "window": "Window",
    "heater": "Heater",
    "blind_curtain": "Blind / Curtain",
    "door": "Door",
}

NUMERIC_INPUTS = [
    "ta",
    "top",
    "tr",
    "rh",
    "vel",
    "clo",
    "met",
    "t_out",
    "t_out_isd",
    "t_mot_isd",
    "rh_out",
    "rh_out_isd",
]
CATEGORICAL_INPUTS = ["building_type", "cooling_type", "climate", "season", "country"]
BINARY_INPUTS = ACTION_VARS

KNOWN_MODEL_METRICS = {
    "best_model_name": "Random Forest",
    "scenario": "Scenario B - With Control Variables",
    "roc_auc": 0.7837,
    "f1_score": 0.5137,
    "accuracy": 0.7864,
    "precision": 0.5897,
    "recall": 0.4551,
}

KNOWN_OPTIMIZATION_SUMMARY = {
    "average_baseline_probability": 0.3151,
    "average_optimized_probability": 0.2904,
    "average_probability_reduction": 0.0246,
    "average_number_of_action_changes": 0.4400,
    "percentage_with_change": 33.60,
}

KNOWN_TOP_FEATURES = pd.DataFrame(
    {
        "feature": ["ta", "rh", "clo", "tr", "vel"],
        "importance": [0.1402, 0.1223, 0.1184, 0.0956, 0.0902],
    }
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #16324f;
        margin-bottom: 0.25rem;
    }
    .subtle-text {
        color: #506172;
        font-size: 1rem;
    }
    .metric-card {
        background: linear-gradient(145deg, #f6fafc, #e7f0f7);
        border: 1px solid #d9e5ef;
        padding: 1rem 1.1rem;
        border-radius: 0.9rem;
        margin-bottom: 0.75rem;
    }
    .metric-card h4 {
        margin: 0 0 0.35rem 0;
        color: #16324f;
        font-size: 0.95rem;
    }
    .metric-card p {
        margin: 0;
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f4c5c;
    }
    .section-note {
        background: #f7f9fb;
        border-left: 4px solid #5b8e7d;
        padding: 0.85rem 1rem;
        border-radius: 0.35rem;
        color: #2f3e46;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_cleaned_dataset() -> pd.DataFrame | None:
    if CLEANED_DATA_PATH.exists():
        return pd.read_csv(CLEANED_DATA_PATH)
    return None


@st.cache_resource(show_spinner=False)
def load_model_artifacts() -> tuple[object | None, object | None]:
    model = joblib.load(BEST_MODEL_PATH) if BEST_MODEL_PATH.exists() else None
    preprocessor = joblib.load(BEST_PREPROCESSOR_PATH) if BEST_PREPROCESSOR_PATH.exists() else None
    return model, preprocessor


@st.cache_data(show_spinner=False)
def load_optional_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def get_dataset_defaults(df: pd.DataFrame | None) -> dict[str, object]:
    defaults: dict[str, object] = {}
    if df is None:
        defaults.update(
            {
                "ta": 23.22,
                "top": 23.44,
                "tr": 23.59,
                "rh": 47.94,
                "vel": 0.11,
                "clo": 0.57,
                "met": 1.17,
                "t_out": 23.45,
                "t_out_isd": 24.34,
                "t_mot_isd": 24.20,
                "rh_out": 67.75,
                "rh_out_isd": 63.12,
                "building_type": "office",
                "cooling_type": "air conditioned",
                "climate": "humid subtropical",
                "season": "summer",
                "country": "australia",
                "fan": 0,
                "window": 0,
                "heater": 0,
                "blind_curtain": 0,
                "door": 0,
            }
        )
        return defaults

    for column in NUMERIC_INPUTS + BINARY_INPUTS:
        if column in df.columns:
            defaults[column] = float(df[column].median())
        else:
            defaults[column] = 0.0

    for column in CATEGORICAL_INPUTS:
        if column in df.columns and df[column].dropna().nunique() > 0:
            defaults[column] = str(df[column].dropna().mode().iloc[0])
        else:
            defaults[column] = "Unknown"

    for column in BINARY_INPUTS:
        defaults[column] = int(round(defaults[column]))

    return defaults


@st.cache_data(show_spinner=False)
def get_categorical_options(df: pd.DataFrame | None) -> dict[str, list[str]]:
    options: dict[str, list[str]] = {}
    for column in CATEGORICAL_INPUTS:
        if df is not None and column in df.columns:
            values = sorted(df[column].dropna().astype(str).unique().tolist())
            options[column] = values if values else ["Unknown"]
        else:
            options[column] = ["Unknown"]
    return options


def get_required_model_features(model: object | None, preprocessor: object | None) -> list[str]:
    if model is not None and hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if preprocessor is not None and hasattr(preprocessor, "feature_names_in_"):
        return list(preprocessor.feature_names_in_)
    return NUMERIC_INPUTS + CATEGORICAL_INPUTS + BINARY_INPUTS


def initialize_session_state(defaults: dict[str, object]) -> None:
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "lambda_penalty" not in st.session_state:
        st.session_state["lambda_penalty"] = 0.25


def safe_metric_card(title: str, value: str, caption: str | None = None) -> None:
    html = f"""
    <div class="metric-card">
        <h4>{title}</h4>
        <p>{value}</p>
        {f'<div class="subtle-text">{caption}</div>' if caption else ''}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def parse_literal(value: object) -> object:
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def build_input_row(required_features: list[str], defaults: dict[str, object]) -> pd.DataFrame:
    row = {}
    for feature in required_features:
        if feature in st.session_state:
            row[feature] = st.session_state[feature]
        elif feature in defaults:
            row[feature] = defaults[feature]
        elif feature in ACTION_VARS:
            row[feature] = 0
        else:
            row[feature] = np.nan
    return pd.DataFrame([row], columns=required_features)


def predict_probability(input_df: pd.DataFrame, model: object | None, preprocessor: object | None) -> float | None:
    if model is None:
        return None
    if hasattr(model, "named_steps") and hasattr(model, "predict_proba"):
        return float(model.predict_proba(input_df)[0, 1])
    if preprocessor is not None and hasattr(model, "predict_proba"):
        transformed = preprocessor.transform(input_df)
        return float(model.predict_proba(transformed)[0, 1])
    return None


def classify_risk(probability: float | None) -> tuple[str, str]:
    if probability is None:
        return "Unavailable", "Model artifacts are not available."
    if probability < 0.25:
        return "Low Risk", "Thermal conditions are predicted to have a relatively low risk of being unacceptable."
    if probability < 0.50:
        return "Moderate Risk", "Thermal conditions show a moderate risk of occupant discomfort."
    return "High Risk", "Thermal conditions show a relatively high predicted risk of being unacceptable."


def extract_action_state_from_row(input_df: pd.DataFrame) -> dict[str, int]:
    row = input_df.iloc[0]
    state = {}
    for action in ACTION_VARS:
        value = row[action] if action in input_df.columns else 0
        state[action] = int(round(float(value))) if pd.notna(value) else 0
    return state


def generate_feasible_action_combinations(available_actions: list[str]) -> list[dict[str, int]]:
    if not available_actions:
        return [{}]
    feasible = []
    for values in product([0, 1], repeat=len(available_actions)):
        combo = dict(zip(available_actions, values))
        if any(
            first in combo and second in combo and combo[first] + combo[second] > 1
            for first, second in CONFLICT_CONSTRAINTS
        ):
            continue
        feasible.append(combo)
    return feasible


def compute_change_indicators(baseline: dict[str, int], candidate: dict[str, int]) -> dict[str, int]:
    return {action: int(candidate.get(action, 0) != baseline.get(action, 0)) for action in baseline}


def compute_penalty(change_indicators: dict[str, int], lambda_penalty: float) -> float:
    weighted_cost = sum(ACTION_COSTS[action] * indicator for action, indicator in change_indicators.items())
    return lambda_penalty * weighted_cost


def action_label(action_state: dict[str, int]) -> str:
    active = [action for action, value in action_state.items() if value == 1]
    return "None active" if not active else ", ".join(active)


def recommend_actions(
    input_df: pd.DataFrame,
    model: object | None,
    preprocessor: object | None,
    lambda_penalty: float,
) -> tuple[dict[str, object] | None, pd.DataFrame]:
    if model is None:
        return None, pd.DataFrame()

    required_features = list(input_df.columns)
    available_actions = [action for action in ACTION_VARS if action in input_df.columns]
    feasible_actions = generate_feasible_action_combinations(available_actions)
    baseline_action_state = extract_action_state_from_row(input_df)
    baseline_probability = predict_probability(input_df, model, preprocessor)
    if baseline_probability is None:
        return None, pd.DataFrame()

    candidates = []
    for combo in feasible_actions:
        change_indicators = compute_change_indicators(baseline_action_state, combo)
        number_of_changes = int(sum(change_indicators.values()))
        if number_of_changes > MAX_CHANGES:
            continue

        candidate_df = input_df.copy()
        for action, value in combo.items():
            candidate_df.loc[0, action] = value

        probability = predict_probability(candidate_df[required_features], model, preprocessor)
        if probability is None:
            continue

        penalty = compute_penalty(change_indicators, lambda_penalty)
        objective = probability + penalty
        changed_actions = [action for action, indicator in change_indicators.items() if indicator == 1]
        candidates.append(
            {
                "action_state": combo,
                "label": action_label(combo),
                "predicted_probability": probability,
                "penalty": penalty,
                "objective": objective,
                "changed_actions": changed_actions,
                "number_of_changes": number_of_changes,
            }
        )

    if not candidates:
        return None, pd.DataFrame()

    candidates_df = pd.DataFrame(candidates).sort_values("objective").reset_index(drop=True)
    best = candidates_df.iloc[0].to_dict()
    recommendation = {
        "baseline_probability": baseline_probability,
        "baseline_action_state": baseline_action_state,
        "recommended_action_state": best["action_state"],
        "recommended_label": best["label"],
        "optimized_probability": float(best["predicted_probability"]),
        "probability_reduction": float(baseline_probability - best["predicted_probability"]),
        "changed_actions": best["changed_actions"],
        "number_of_changes": int(best["number_of_changes"]),
        "penalty": float(best["penalty"]),
        "objective": float(best["objective"]),
    }
    return recommendation, candidates_df


def render_shared_sidebar_inputs(defaults: dict[str, object], categorical_options: dict[str, list[str]]) -> None:
    st.sidebar.markdown("## Input Scenario")
    st.sidebar.caption("Adjust a building condition profile for prediction, recommendation, and what-if analysis.")

    for feature in NUMERIC_INPUTS:
        default_value = float(st.session_state.get(feature, defaults.get(feature, 0.0)))
        st.sidebar.number_input(DISPLAY_LABELS[feature], value=default_value, step=0.1, key=feature)

    for feature in CATEGORICAL_INPUTS:
        options = categorical_options.get(feature, ["Unknown"])
        current_value = str(st.session_state.get(feature, defaults.get(feature, options[0])))
        selected_index = options.index(current_value) if current_value in options else 0
        st.sidebar.selectbox(DISPLAY_LABELS[feature], options=options, index=selected_index, key=feature)

    st.sidebar.markdown("### Control States")
    for feature in BINARY_INPUTS:
        default_value = bool(int(st.session_state.get(feature, defaults.get(feature, 0))))
        st.sidebar.checkbox(DISPLAY_LABELS[feature], value=default_value, key=feature)

    st.sidebar.markdown("---")
    st.sidebar.slider(
        "Optimization Penalty (lambda)",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state.get("lambda_penalty", 0.25)),
        step=0.05,
        key="lambda_penalty",
        help="Higher values discourage changing control actions unless the predicted benefit is strong.",
    )


def render_overview_page(model_comparison_df: pd.DataFrame | None, optimization_summary: dict[str, float]) -> None:
    st.markdown('<div class="main-title">Thermal Comfort Decision Support System</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="subtle-text">
        A Streamlit-based decision support system built on the ASHRAE Global Thermal Comfort Database II.
        The app predicts thermal discomfort risk and recommends adaptive control settings for building managers.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        safe_metric_card("Best Model", KNOWN_MODEL_METRICS["best_model_name"], KNOWN_MODEL_METRICS["scenario"])
    with col2:
        safe_metric_card("Test ROC-AUC", f"{KNOWN_MODEL_METRICS['roc_auc']:.4f}")
    with col3:
        safe_metric_card("Test F1-Score", f"{KNOWN_MODEL_METRICS['f1_score']:.4f}")
    with col4:
        safe_metric_card("Avg Optimization Gain", f"{optimization_summary['average_probability_reduction']:.4f}")

    st.markdown("### Project Purpose")
    st.markdown(
        """
        This dashboard presents the final user-facing layer of the project. It supports a building manager in
        understanding thermal discomfort risk, reviewing model evidence, receiving adaptive control recommendations,
        and testing what-if scenarios under different environmental and operational conditions.
        """
    )

    st.markdown("### Project Pipeline")
    pipeline_cols = st.columns(4)
    pipeline_steps = [
        ("1. Data Preparation", "Cleaned the ASHRAE thermal comfort records and created a modelling-ready dataset."),
        ("2. Machine Learning", "Compared classification models and selected Random Forest under Scenario B."),
        ("3. Optimization", "Enumerated feasible control combinations and selected low-risk action settings."),
        ("4. Dashboard / DSS", "Delivered an interactive decision support interface for prediction and recommendations."),
    ]
    for column, (title, desc) in zip(pipeline_cols, pipeline_steps):
        with column:
            st.markdown(f"**{title}**")
            st.caption(desc)

    if model_comparison_df is not None:
        st.markdown("### Best Model Context")
        best_row = model_comparison_df.sort_values(["roc_auc", "f1_score"], ascending=[False, False]).iloc[0]
        st.write(
            f"The best-performing model in the saved comparison table is **{best_row['model']}** under "
            f"**{best_row['scenario']}**, with ROC-AUC = **{best_row['roc_auc']:.4f}** and "
            f"F1-score = **{best_row['f1_score']:.4f}**."
        )


def render_risk_prediction_page(
    required_features: list[str],
    defaults: dict[str, object],
    model: object | None,
    preprocessor: object | None,
) -> None:
    st.title("Risk Prediction")
    st.markdown(
        '<div class="section-note">Use the current scenario inputs from the sidebar to estimate the probability that thermal conditions will be unacceptable to occupants.</div>',
        unsafe_allow_html=True,
    )

    input_df = build_input_row(required_features, defaults)
    probability = predict_probability(input_df, model, preprocessor)
    predicted_class = int(probability >= 0.5) if probability is not None else None
    risk_level, interpretation = classify_risk(probability)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Predicted Probability of Unacceptability", f"{probability:.4f}" if probability is not None else "N/A")
    with col2:
        st.metric("Predicted Class", "Unacceptable (1)" if predicted_class == 1 else "Acceptable (0)" if predicted_class == 0 else "N/A")
    with col3:
        st.metric("Risk Band", risk_level)

    st.write(interpretation)
    st.markdown("### Scenario Used for Prediction")
    st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)


def render_action_recommendation_page(
    required_features: list[str],
    defaults: dict[str, object],
    model: object | None,
    preprocessor: object | None,
) -> None:
    st.title("Action Recommendation")
    st.markdown(
        '<div class="section-note">This page evaluates feasible adaptive control combinations and recommends the one with the lowest objective value: predicted discomfort risk plus an action-change penalty.</div>',
        unsafe_allow_html=True,
    )

    input_df = build_input_row(required_features, defaults)
    lambda_penalty = float(st.session_state.get("lambda_penalty", 0.25))
    recommendation, candidates_df = recommend_actions(input_df, model, preprocessor, lambda_penalty)

    if recommendation is None:
        st.warning("The model artifacts are unavailable, so recommendations cannot be generated.")
        return

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Baseline Risk", f"{recommendation['baseline_probability']:.4f}")
    with col2:
        st.metric("Optimized Risk", f"{recommendation['optimized_probability']:.4f}")
    with col3:
        st.metric("Probability Reduction", f"{recommendation['probability_reduction']:.4f}")
    with col4:
        st.metric("Number of Changes", str(recommendation["number_of_changes"]))

    st.markdown("### Recommended Control Setting")
    rec_cols = st.columns(2)
    with rec_cols[0]:
        st.write("**Recommended action state**")
        st.json(recommendation["recommended_action_state"])
    with rec_cols[1]:
        st.write("**Decision summary**")
        st.write(f"- Changed actions: {', '.join(recommendation['changed_actions']) if recommendation['changed_actions'] else 'No change'}")
        st.write(f"- Recommendation label: {recommendation['recommended_label']}")
        st.write(f"- Penalty term: {recommendation['penalty']:.4f}")
        st.write(f"- Objective value: {recommendation['objective']:.4f}")

    st.markdown("### Top 3 Candidate Action Combinations")
    table_df = candidates_df.head(3).copy()
    table_df["changed_actions"] = table_df["changed_actions"].apply(lambda values: ", ".join(values) if values else "No change")
    table_df["action_state"] = table_df["action_state"].apply(str)
    st.dataframe(
        table_df[["label", "predicted_probability", "penalty", "objective", "changed_actions", "number_of_changes"]],
        use_container_width=True,
    )


def render_model_insights_page(
    model_comparison_df: pd.DataFrame | None,
    feature_importance_df: pd.DataFrame | None,
) -> None:
    st.title("Model Insights")
    st.markdown(
        '<div class="section-note">Review the predictive modelling results, compare candidate models, and examine which variables most strongly influence the thermal discomfort classifier.</div>',
        unsafe_allow_html=True,
    )

    if model_comparison_df is not None:
        st.markdown("### Model Comparison")
        st.dataframe(model_comparison_df, use_container_width=True)
    else:
        st.warning("`ml_outputs/model_comparison.csv` was not found. Showing known summary metrics only.")
        fallback_df = pd.DataFrame([KNOWN_MODEL_METRICS])
        st.dataframe(fallback_df, use_container_width=True)

    st.markdown("### Feature Importance")
    if feature_importance_df is None or feature_importance_df.empty:
        feature_importance_df = KNOWN_TOP_FEATURES.copy()
    else:
        feature_importance_df = feature_importance_df.copy()
        if "importance" not in feature_importance_df.columns:
            feature_importance_df = KNOWN_TOP_FEATURES.copy()

    top_features = feature_importance_df.sort_values("importance", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=top_features, x="importance", y="feature", color="#4C72B0", ax=ax)
    ax.set_title("Most Influential Predictors")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    st.pyplot(fig, use_container_width=True)

    st.markdown("### Interpretation")
    st.write(
        """
        The strongest predictors emphasize the physical and personal determinants of thermal comfort.
        Air temperature (`ta`) and radiant temperature (`tr`) capture the thermal conditions directly felt by occupants.
        Relative humidity (`rh`) and air speed (`vel`) influence heat exchange and perceived comfort.
        Clothing insulation (`clo`) matters because occupants with different clothing levels tolerate the same indoor condition differently.
        """
    )


def compute_optimization_summary_from_cases(case_df: pd.DataFrame | None) -> dict[str, float]:
    if case_df is None or case_df.empty:
        return KNOWN_OPTIMIZATION_SUMMARY.copy()
    return {
        "average_baseline_probability": float(case_df["baseline_probability"].mean()),
        "average_optimized_probability": float(case_df["optimized_probability"].mean()),
        "average_probability_reduction": float(case_df["absolute_probability_reduction"].mean()),
        "average_number_of_action_changes": float(case_df["number_of_action_changes"].mean()),
        "percentage_with_change": float(case_df["change_recommended"].mean() * 100),
    }


def render_optimization_insights_page(
    case_df: pd.DataFrame | None,
    optimization_summary_df: pd.DataFrame | None,
    sensitivity_df: pd.DataFrame | None,
) -> None:
    st.title("Optimization Insights")
    st.markdown(
        '<div class="section-note">This page summarizes how the recommendation engine changes action settings and how sensitive the recommendations are to the penalty parameter.</div>',
        unsafe_allow_html=True,
    )

    if optimization_summary_df is not None and not optimization_summary_df.empty:
        summary = optimization_summary_df.iloc[0].to_dict()
    else:
        summary = compute_optimization_summary_from_cases(case_df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Avg Baseline Risk", f"{summary['average_baseline_probability']:.4f}")
    with c2:
        st.metric("Avg Optimized Risk", f"{summary['average_optimized_probability']:.4f}")
    with c3:
        st.metric("Avg Probability Reduction", f"{summary['average_probability_reduction']:.4f}")
    with c4:
        st.metric("Cases with Change", f"{summary['percentage_with_change']:.2f}%")

    if case_df is None or case_df.empty:
        st.warning("Optimization case-level output was not found. Showing summary values only.")
    else:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("### Recommended Action Frequency")
            parsed_actions = case_df["changed_action_variables"].apply(parse_literal)
            action_counts = {action: 0 for action in ACTION_VARS}
            for actions in parsed_actions:
                if isinstance(actions, list):
                    for action in actions:
                        if action in action_counts:
                            action_counts[action] += 1
                elif isinstance(actions, str) and actions not in {"No change", ""}:
                    for action in [a.strip() for a in actions.split(",")]:
                        if action in action_counts:
                            action_counts[action] += 1
            action_df = pd.DataFrame({"action": list(action_counts.keys()), "count": list(action_counts.values())})
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(data=action_df, x="action", y="count", color="#5B8E7D", ax=ax)
            ax.set_xlabel("Action Variable")
            ax.set_ylabel("Recommendation Count")
            ax.set_title("Frequency of Recommended Changes")
            plt.xticks(rotation=20)
            st.pyplot(fig, use_container_width=True)

        with chart_col2:
            st.markdown("### Most Common Recommended Combinations")
            combo_counts = case_df["recommended_action_label"].value_counts().head(10)
            combo_df = combo_counts.rename_axis("combination").reset_index(name="count")
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(data=combo_df, x="count", y="combination", color="#4C72B0", ax=ax)
            ax.set_xlabel("Count")
            ax.set_ylabel("Action Combination")
            ax.set_title("Most Common Recommended Action Sets")
            st.pyplot(fig, use_container_width=True)

    st.markdown("### Lambda Sensitivity")
    if sensitivity_df is None or sensitivity_df.empty:
        st.warning("`optimization_outputs/lambda_sensitivity_results.csv` was not found.")
    else:
        st.dataframe(sensitivity_df, use_container_width=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.lineplot(data=sensitivity_df, x="lambda", y="average_probability_reduction", marker="o", ax=ax)
        ax.set_title("Average Probability Reduction vs. Lambda")
        ax.set_xlabel("Lambda Penalty")
        ax.set_ylabel("Average Probability Reduction")
        st.pyplot(fig, use_container_width=True)


def render_scenario_explorer_page(
    required_features: list[str],
    defaults: dict[str, object],
    model: object | None,
    preprocessor: object | None,
) -> None:
    st.title("Scenario Explorer")
    st.markdown(
        '<div class="section-note">Use this page for what-if testing. Adjust the scenario in the sidebar and compare the predicted discomfort risk with the optimized recommendation.</div>',
        unsafe_allow_html=True,
    )

    input_df = build_input_row(required_features, defaults)
    probability = predict_probability(input_df, model, preprocessor)
    recommendation, _ = recommend_actions(input_df, model, preprocessor, float(st.session_state.get("lambda_penalty", 0.25)))

    left, right = st.columns(2)
    with left:
        st.markdown("### Current Scenario")
        st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)
    with right:
        st.markdown("### Scenario Results")
        st.metric("Predicted Discomfort Risk", f"{probability:.4f}" if probability is not None else "N/A")
        if recommendation is not None:
            st.metric("Optimized Risk", f"{recommendation['optimized_probability']:.4f}")
            st.metric("Risk Reduction", f"{recommendation['probability_reduction']:.4f}")
            st.write(f"**Recommended controls:** {recommendation['recommended_label']}")
            st.write(
                f"**Changed actions:** {', '.join(recommendation['changed_actions']) if recommendation['changed_actions'] else 'No change'}"
            )
        else:
            st.warning("Recommendation output is unavailable because the model artifacts could not be loaded.")


def main() -> None:
    cleaned_df = load_cleaned_dataset()
    model, preprocessor = load_model_artifacts()
    feature_importance_df = load_optional_csv(FEATURE_IMPORTANCE_PATH)
    model_comparison_df = load_optional_csv(MODEL_COMPARISON_PATH)
    test_predictions_df = load_optional_csv(TEST_SET_PREDICTIONS_PATH)
    case_df = load_optional_csv(CASE_LEVEL_RECOMMENDATIONS_PATH)
    optimization_summary_df = load_optional_csv(OPTIMIZATION_SUMMARY_PATH)
    sensitivity_df = load_optional_csv(LAMBDA_SENSITIVITY_PATH)

    defaults = get_dataset_defaults(cleaned_df)
    categorical_options = get_categorical_options(cleaned_df)
    required_features = get_required_model_features(model, preprocessor)
    initialize_session_state(defaults)
    render_shared_sidebar_inputs(defaults, categorical_options)

    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigate",
        options=[
            "Overview",
            "Risk Prediction",
            "Action Recommendation",
            "Model Insights",
            "Optimization Insights",
            "Scenario Explorer",
        ],
    )

    optimization_summary = compute_optimization_summary_from_cases(case_df)

    if page == "Overview":
        render_overview_page(model_comparison_df, optimization_summary)
    elif page == "Risk Prediction":
        render_risk_prediction_page(required_features, defaults, model, preprocessor)
    elif page == "Action Recommendation":
        render_action_recommendation_page(required_features, defaults, model, preprocessor)
    elif page == "Model Insights":
        render_model_insights_page(model_comparison_df, feature_importance_df)
    elif page == "Optimization Insights":
        render_optimization_insights_page(case_df, optimization_summary_df, sensitivity_df)
    elif page == "Scenario Explorer":
        render_scenario_explorer_page(required_features, defaults, model, preprocessor)

    st.markdown("---")
    st.caption(
        "Recommendations are based on patterns learned from historical thermal comfort data. "
        "They support decision-making under observed data patterns, but they do not prove causal effects."
    )

    if cleaned_df is None:
        st.warning("`outputs/cleaned_dataset.csv` was not found. The app is running with fallback defaults.")
    if model is None:
        st.error("`ml_outputs/best_model.joblib` is missing. Prediction and recommendation features will be unavailable.")
    elif test_predictions_df is None:
        st.info("`ml_outputs/test_set_predictions.csv` is unavailable. The dashboard still runs using the saved model directly.")


if __name__ == "__main__":
    main()
