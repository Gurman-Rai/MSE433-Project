"""
03_optimization_recommendation_system.py

Optimization and recommendation stage for the ASHRAE Global Thermal Comfort
Database II project. This script uses the saved best machine learning model
to evaluate feasible binary control-action combinations and recommend action
settings associated with lower predicted discomfort risk.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# Configuration
# =============================================================================

RANDOM_STATE = 42
SAMPLE_SIZE = 1000
DEFAULT_LAMBDA = 0.25
LAMBDA_SENSITIVITY_VALUES = [0.0, 0.25, 0.5]
MAX_CHANGES = 2
TARGET_COLUMN = "target_thermal_unacceptable"

ACTION_VARS = ["fan", "window", "heater", "blind_curtain", "door"]
ACTION_COSTS = {
    "fan": 0.10,
    "window": 0.15,
    "heater": 0.30,
    "blind_curtain": 0.05,
    "door": 0.05,
}
CONFLICT_CONSTRAINTS = [("heater", "window"), ("heater", "fan")]

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_DIR / "outputs"
ML_OUTPUTS_DIR = PROJECT_DIR / "ml_outputs"
OPTIMIZATION_OUTPUTS_DIR = PROJECT_DIR / "optimization_outputs"
FIGURES_DIR = OPTIMIZATION_OUTPUTS_DIR / "figures"

CLEANED_DATA_PATH = OUTPUTS_DIR / "cleaned_dataset.csv"
BEST_MODEL_PATH = ML_OUTPUTS_DIR / "best_model.joblib"
BEST_PREPROCESSOR_PATH = ML_OUTPUTS_DIR / "best_preprocessor.joblib"
TEST_SET_PREDICTIONS_PATH = ML_OUTPUTS_DIR / "test_set_predictions.csv"

PRIMARY_REPORT_PATH = OPTIMIZATION_OUTPUTS_DIR / "optimization_full_report.txt"
CASE_LEVEL_RESULTS_PATH = OPTIMIZATION_OUTPUTS_DIR / "case_level_recommendations.csv"
SENSITIVITY_RESULTS_PATH = OPTIMIZATION_OUTPUTS_DIR / "lambda_sensitivity_results.csv"


# =============================================================================
# Helper Functions
# =============================================================================

def ensure_output_directories() -> None:
    """Create output folders for optimization results."""
    OPTIMIZATION_OUTPUTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def load_inputs() -> tuple[pd.DataFrame, object, object, pd.DataFrame | None]:
    """Load the cleaned dataset, best model, preprocessor, and optional test-set file."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing required dataset file: {CLEANED_DATA_PATH}")
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing required model artifact: {BEST_MODEL_PATH}")
    if not BEST_PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(f"Missing required preprocessor artifact: {BEST_PREPROCESSOR_PATH}")

    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    model = joblib.load(BEST_MODEL_PATH)
    preprocessor = joblib.load(BEST_PREPROCESSOR_PATH)
    test_predictions_df = pd.read_csv(TEST_SET_PREDICTIONS_PATH) if TEST_SET_PREDICTIONS_PATH.exists() else None

    return cleaned_df, model, preprocessor, test_predictions_df


def get_required_model_features(model: object, preprocessor: object) -> list[str]:
    """Extract the input feature names expected by the saved model."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(preprocessor, "feature_names_in_"):
        return list(preprocessor.feature_names_in_)
    raise AttributeError("Unable to determine required input features from the saved model or preprocessor.")


def prepare_modeling_frame(
    cleaned_df: pd.DataFrame,
    required_features: list[str],
) -> tuple[pd.DataFrame, list[str], list[str], list[str], list[str]]:
    """
    Prepare a modelling frame with all required predictor columns available.

    Missing action columns are added as zeros so the model can still score rows,
    but only originally present action variables are used for optimization.
    Missing non-action columns are created with NaN to allow imputation by the
    saved preprocessing pipeline.
    """
    modelling_df = cleaned_df.copy()
    original_columns = set(modelling_df.columns)

    available_action_vars = [col for col in ACTION_VARS if col in original_columns and col in required_features]
    missing_action_vars = [col for col in ACTION_VARS if col not in original_columns and col in required_features]

    for column in missing_action_vars:
        modelling_df[column] = 0

    missing_non_action_features: list[str] = []
    for column in required_features:
        if column not in modelling_df.columns:
            modelling_df[column] = np.nan
            if column not in ACTION_VARS:
                missing_non_action_features.append(column)

    model_action_vars = [col for col in ACTION_VARS if col in required_features]

    return (
        modelling_df,
        available_action_vars,
        missing_action_vars,
        missing_non_action_features,
        model_action_vars,
    )


def build_optimization_sample(
    modelling_df: pd.DataFrame,
    test_predictions_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, str]:
    """Use the saved ML test set when available, otherwise sample from cleaned data."""
    candidate_df = modelling_df.copy()
    if TARGET_COLUMN in candidate_df.columns:
        candidate_df = candidate_df.loc[candidate_df[TARGET_COLUMN].notna()].copy()

    if test_predictions_df is not None and "row_index" in test_predictions_df.columns:
        row_indices = [idx for idx in test_predictions_df["row_index"].tolist() if idx in candidate_df.index]
        if row_indices:
            sample_df = candidate_df.loc[row_indices].copy()
            sample_source = "Saved ML test-set rows from ml_outputs/test_set_predictions.csv"
        else:
            sample_df = candidate_df.copy()
            sample_source = "Fallback random sample because saved test-set indices were unavailable"
    else:
        sample_df = candidate_df.copy()
        sample_source = "Random sample from cleaned dataset because no saved test-set file was available"

    sample_n = min(SAMPLE_SIZE, len(sample_df))
    if sample_n == 0:
        raise ValueError("No observations are available for optimization after filtering.")

    if len(sample_df) > sample_n:
        sample_df = sample_df.sample(n=sample_n, random_state=RANDOM_STATE).copy()

    sample_df = sample_df.sort_index()
    return sample_df, sample_source


def build_feasible_action_space(available_action_vars: list[str]) -> list[dict[str, int]]:
    """Enumerate and filter feasible binary action combinations."""
    if not available_action_vars:
        return [{}]

    feasible_combinations: list[dict[str, int]] = []
    for values in product([0, 1], repeat=len(available_action_vars)):
        combo = dict(zip(available_action_vars, values))

        if any(
            first in combo and second in combo and combo[first] + combo[second] > 1
            for first, second in CONFLICT_CONSTRAINTS
        ):
            continue

        feasible_combinations.append(combo)

    return feasible_combinations


def extract_current_action_state(row: pd.Series, available_action_vars: list[str]) -> dict[str, int]:
    """Read the current action settings from one observation."""
    state: dict[str, int] = {}
    for action in available_action_vars:
        value = row.get(action, 0)
        if pd.isna(value):
            value = 0
        state[action] = int(round(float(value)))
    return state


def apply_action_combination(
    row_features: pd.Series,
    candidate_action_state: dict[str, int],
    required_features: list[str],
) -> pd.DataFrame:
    """Apply a candidate action combination while holding all other features fixed."""
    feature_row = row_features[required_features].copy()
    for action, value in candidate_action_state.items():
        feature_row[action] = value
    return pd.DataFrame([feature_row], columns=required_features)


def compute_action_change_indicators(
    baseline_action_state: dict[str, int],
    candidate_action_state: dict[str, int],
) -> dict[str, int]:
    """Identify which actions change relative to the observed baseline state."""
    return {
        action: int(candidate_action_state.get(action, 0) != baseline_action_state.get(action, 0))
        for action in baseline_action_state
    }


def compute_weighted_action_penalty(change_indicators: dict[str, int], lambda_penalty: float) -> float:
    """Compute the weighted penalty for action changes."""
    weighted_cost = sum(ACTION_COSTS[action] * indicator for action, indicator in change_indicators.items())
    return lambda_penalty * weighted_cost


def predict_discomfort_probability(
    candidate_features: pd.DataFrame,
    model: object,
    preprocessor: object,
) -> float:
    """
    Predict the discomfort probability using the saved ML artifacts.

    If the saved model is a full pipeline, the pipeline is used directly.
    Otherwise, the saved preprocessor is applied before scoring the classifier.
    """
    if hasattr(model, "predict_proba") and hasattr(model, "named_steps"):
        return float(model.predict_proba(candidate_features)[0, 1])

    transformed = preprocessor.transform(candidate_features)
    return float(model.predict_proba(transformed)[0, 1])


def compute_total_objective(probability: float, penalty: float) -> float:
    """Combine predicted discomfort risk and action-change penalty."""
    return probability + penalty


def action_combination_to_label(action_state: dict[str, int]) -> str:
    """Convert an action combination into a readable label."""
    if not action_state:
        return "No controllable actions available"
    active_actions = [action for action, value in action_state.items() if value == 1]
    return "None active" if not active_actions else ", ".join(active_actions)


def optimize_single_observation(
    row: pd.Series,
    model: object,
    preprocessor: object,
    required_features: list[str],
    available_action_vars: list[str],
    feasible_action_space: list[dict[str, int]],
    lambda_penalty: float,
) -> dict[str, object]:
    """Evaluate all feasible action combinations and return the best recommendation."""
    baseline_action_state = extract_current_action_state(row, available_action_vars)
    baseline_features = apply_action_combination(row, baseline_action_state, required_features)
    baseline_probability = predict_discomfort_probability(baseline_features, model, preprocessor)

    best_candidate: dict[str, object] | None = None

    for candidate_action_state in feasible_action_space:
        change_indicators = compute_action_change_indicators(baseline_action_state, candidate_action_state)
        number_of_changes = int(sum(change_indicators.values()))
        if number_of_changes > MAX_CHANGES:
            continue

        candidate_features = apply_action_combination(row, candidate_action_state, required_features)
        optimized_probability = predict_discomfort_probability(candidate_features, model, preprocessor)
        penalty = compute_weighted_action_penalty(change_indicators, lambda_penalty)
        objective_value = compute_total_objective(optimized_probability, penalty)
        changed_actions = [action for action, indicator in change_indicators.items() if indicator == 1]

        candidate_record = {
            "recommended_action_state": candidate_action_state,
            "optimized_probability": optimized_probability,
            "weighted_penalty": penalty,
            "objective_value": objective_value,
            "changed_action_variables": changed_actions,
            "number_of_action_changes": number_of_changes,
            "recommended_action_label": action_combination_to_label(candidate_action_state),
        }

        if best_candidate is None or candidate_record["objective_value"] < best_candidate["objective_value"]:
            best_candidate = candidate_record

    if best_candidate is None:
        raise RuntimeError(f"No feasible action combination was found for row index {row.name}.")

    absolute_reduction = baseline_probability - float(best_candidate["optimized_probability"])
    relative_reduction = (
        absolute_reduction / baseline_probability if baseline_probability > 0 else np.nan
    )

    return {
        "row_index": row.name,
        "baseline_action_state": baseline_action_state,
        "baseline_probability": baseline_probability,
        "recommended_action_state": best_candidate["recommended_action_state"],
        "optimized_probability": float(best_candidate["optimized_probability"]),
        "weighted_penalty": float(best_candidate["weighted_penalty"]),
        "objective_value": float(best_candidate["objective_value"]),
        "absolute_probability_reduction": float(absolute_reduction),
        "relative_probability_reduction": float(relative_reduction) if not pd.isna(relative_reduction) else np.nan,
        "changed_action_variables": best_candidate["changed_action_variables"],
        "number_of_action_changes": int(best_candidate["number_of_action_changes"]),
        "recommended_action_label": best_candidate["recommended_action_label"],
    }


def optimize_dataset(
    sample_df: pd.DataFrame,
    model: object,
    preprocessor: object,
    required_features: list[str],
    available_action_vars: list[str],
    feasible_action_space: list[dict[str, int]],
    lambda_penalty: float,
) -> pd.DataFrame:
    """Run optimization for each observation in the selected sample."""
    results: list[dict[str, object]] = []
    total_rows = len(sample_df)

    print("\n" + "=" * 80)
    print("Optimization Run")
    print("=" * 80)
    print(f"Lambda penalty: {lambda_penalty}")
    print(f"Observations to optimize: {total_rows}")

    for position, (row_index, row) in enumerate(sample_df.iterrows(), start=1):
        result = optimize_single_observation(
            row=row,
            model=model,
            preprocessor=preprocessor,
            required_features=required_features,
            available_action_vars=available_action_vars,
            feasible_action_space=feasible_action_space,
            lambda_penalty=lambda_penalty,
        )
        results.append(result)

        if position % 100 == 0 or position == total_rows:
            print(f"Processed {position:,} of {total_rows:,} observations.")

    results_df = pd.DataFrame(results)
    results_df["baseline_action_label"] = results_df["baseline_action_state"].apply(action_combination_to_label)
    results_df["change_recommended"] = results_df["number_of_action_changes"] > 0
    results_df["changed_action_count_text"] = results_df["changed_action_variables"].apply(
        lambda values: ", ".join(values) if values else "No change"
    )
    return results_df


def summarize_results(results_df: pd.DataFrame, available_action_vars: list[str]) -> dict[str, object]:
    """Aggregate key optimization summary statistics."""
    action_change_counter = Counter()
    for changed_actions in results_df["changed_action_variables"]:
        action_change_counter.update(changed_actions)

    recommendation_counter = Counter(results_df["recommended_action_label"])

    summary = {
        "average_baseline_probability": float(results_df["baseline_probability"].mean()),
        "average_optimized_probability": float(results_df["optimized_probability"].mean()),
        "average_probability_reduction": float(results_df["absolute_probability_reduction"].mean()),
        "median_probability_reduction": float(results_df["absolute_probability_reduction"].median()),
        "average_number_of_action_changes": float(results_df["number_of_action_changes"].mean()),
        "percentage_with_change": float(results_df["change_recommended"].mean() * 100),
        "average_penalty": float(results_df["weighted_penalty"].mean()),
        "average_objective": float(results_df["objective_value"].mean()),
        "action_change_frequency": {action: int(action_change_counter.get(action, 0)) for action in available_action_vars},
        "most_common_recommendations": recommendation_counter.most_common(10),
    }
    return summary


def run_lambda_sensitivity_analysis(
    sample_df: pd.DataFrame,
    model: object,
    preprocessor: object,
    required_features: list[str],
    available_action_vars: list[str],
    feasible_action_space: list[dict[str, int]],
) -> pd.DataFrame:
    """Evaluate optimization outcomes across multiple lambda penalty values."""
    records: list[dict[str, float]] = []

    print("\n" + "=" * 80)
    print("Sensitivity Analysis")
    print("=" * 80)

    for lambda_value in LAMBDA_SENSITIVITY_VALUES:
        lambda_results = optimize_dataset(
            sample_df=sample_df,
            model=model,
            preprocessor=preprocessor,
            required_features=required_features,
            available_action_vars=available_action_vars,
            feasible_action_space=feasible_action_space,
            lambda_penalty=lambda_value,
        )
        records.append(
            {
                "lambda": lambda_value,
                "average_optimized_probability": float(lambda_results["optimized_probability"].mean()),
                "average_probability_reduction": float(lambda_results["absolute_probability_reduction"].mean()),
                "average_number_of_action_changes": float(lambda_results["number_of_action_changes"].mean()),
                "percentage_with_change": float(lambda_results["change_recommended"].mean() * 100),
            }
        )
        print(
            f"Lambda={lambda_value:.2f}: "
            f"avg optimized risk={records[-1]['average_optimized_probability']:.4f}, "
            f"avg reduction={records[-1]['average_probability_reduction']:.4f}, "
            f"avg changes={records[-1]['average_number_of_action_changes']:.4f}, "
            f"% with change={records[-1]['percentage_with_change']:.2f}"
        )

    return pd.DataFrame(records)


def save_optional_outputs(
    results_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    """Save optional CSV files and figures."""
    csv_df = results_df.copy()
    csv_df["baseline_action_state"] = csv_df["baseline_action_state"].apply(str)
    csv_df["recommended_action_state"] = csv_df["recommended_action_state"].apply(str)
    csv_df["changed_action_variables"] = csv_df["changed_action_variables"].apply(
        lambda values: ", ".join(values) if values else "No change"
    )
    csv_df.to_csv(CASE_LEVEL_RESULTS_PATH, index=False)
    sensitivity_df.to_csv(SENSITIVITY_RESULTS_PATH, index=False)

    if summary["action_change_frequency"]:
        action_frequency_df = pd.DataFrame(
            {
                "action": list(summary["action_change_frequency"].keys()),
                "count": list(summary["action_change_frequency"].values()),
            }
        )
        plt.figure(figsize=(8, 5))
        sns.barplot(data=action_frequency_df, x="action", y="count", color="#4C72B0")
        plt.title("Frequency of Recommended Action Changes")
        plt.xlabel("Action Variable")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "action_change_frequency.png", dpi=300)
        plt.close()

    plt.figure(figsize=(8, 5))
    sns.lineplot(data=sensitivity_df, x="lambda", y="average_probability_reduction", marker="o")
    plt.title("Sensitivity of Average Probability Reduction to Lambda")
    plt.xlabel("Lambda Penalty")
    plt.ylabel("Average Probability Reduction")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "lambda_sensitivity_probability_reduction.png", dpi=300)
    plt.close()


def format_summary_table(title: str, rows: list[tuple[str, str]]) -> str:
    """Create a readable text section for the final report."""
    lines = [title, "-" * len(title)]
    lines.extend(f"{label}: {value}" for label, value in rows)
    return "\n".join(lines)


def build_full_report(
    cleaned_df: pd.DataFrame,
    test_predictions_df: pd.DataFrame | None,
    required_features: list[str],
    available_action_vars: list[str],
    missing_action_vars: list[str],
    missing_non_action_features: list[str],
    total_combinations_before_filtering: int,
    feasible_action_space: list[dict[str, int]],
    sample_df: pd.DataFrame,
    sample_source: str,
    summary: dict[str, object],
    sensitivity_df: pd.DataFrame,
) -> str:
    """Build the single consolidated optimization report."""
    most_common_combo_lines = [
        f"- {label}: {count} observations"
        for label, count in summary["most_common_recommendations"]
    ] or ["- None"]

    action_frequency_lines = [
        f"- {action}: {count} recommended changes"
        for action, count in summary["action_change_frequency"].items()
    ] or ["- None"]

    sensitivity_lines = [
        (
            f"- lambda={row['lambda']:.2f}: avg optimized risk={row['average_optimized_probability']:.4f}, "
            f"avg reduction={row['average_probability_reduction']:.4f}, "
            f"avg changes={row['average_number_of_action_changes']:.4f}, "
            f"% with change={row['percentage_with_change']:.2f}"
        )
        for _, row in sensitivity_df.iterrows()
    ]

    interpretation = (
        "Across the optimized sample, the recommendation system reduced the average predicted "
        f"thermal-unacceptability risk from {summary['average_baseline_probability']:.4f} to "
        f"{summary['average_optimized_probability']:.4f}. The average improvement was "
        f"{summary['average_probability_reduction']:.4f}, while the penalty structure kept the "
        f"average number of recommended action changes to {summary['average_number_of_action_changes']:.4f}. "
        "These recommendations should be interpreted as pattern-based prescriptions generated by the "
        "trained Random Forest model under observed data conditions, not as proof of causal effects."
    )

    limitations = (
        "This optimization layer is based on a predictive model rather than a physics-based or causal "
        "control model. The recommended actions are those associated with lower predicted discomfort "
        "risk in the historical data. They do not guarantee that implementing the actions will cause "
        "thermal comfort to improve in every real building context. The analysis also keeps non-action "
        "features fixed, so recommendations depend on observed environmental and contextual conditions."
    )

    report_sections = [
        "=" * 100,
        "Overview",
        "=" * 100,
        (
            "This script implements the optimization and recommendation stage for the ASHRAE Global "
            "Thermal Comfort Database II course project. The optimization layer uses the selected best "
            "machine learning model, a Random Forest trained under Scenario B with control variables, "
            "as a predictive risk function for thermal unacceptability."
        ),
        "",
        format_summary_table(
            "Files Loaded",
            [
                ("Cleaned dataset", str(CLEANED_DATA_PATH)),
                ("Best model artifact", str(BEST_MODEL_PATH)),
                ("Best preprocessor artifact", str(BEST_PREPROCESSOR_PATH)),
                (
                    "Saved ML test-set file",
                    str(TEST_SET_PREDICTIONS_PATH) if test_predictions_df is not None else "Not available",
                ),
                ("Total cleaned rows", f"{len(cleaned_df):,}"),
                ("Required model predictors", str(required_features)),
            ],
        ),
        "",
        format_summary_table(
            "Optimization Objective",
            [
                ("Objective", "minimize p_hat(x) + lambda * sum_j(c_j * z_j)"),
                ("Predictive risk term", "Predicted probability of thermal unacceptability from the saved Random Forest"),
                ("Penalty term", "Weighted action-change penalty"),
                ("Default lambda", f"{DEFAULT_LAMBDA:.2f}"),
            ],
        ),
        "",
        format_summary_table(
            "Decision Variables",
            [
                ("Configured action variables", str(ACTION_VARS)),
                ("Action variables used", str(available_action_vars)),
                ("Action variables missing from loaded data", str(missing_action_vars)),
                ("Other required model features added as missing placeholders", str(missing_non_action_features)),
            ],
        ),
        "",
        format_summary_table(
            "Constraints",
            [
                ("Maximum number of action changes", str(MAX_CHANGES)),
                ("Heater-window conflict", "heater + window <= 1"),
                ("Heater-fan conflict", "heater + fan <= 1"),
                ("Binary action variables", "All action variables remain in {0, 1}"),
            ],
        ),
        "",
        format_summary_table(
            "Action Costs",
            [(action, f"{cost:.2f}") for action, cost in ACTION_COSTS.items()],
        ),
        "",
        format_summary_table(
            "Feasible Action Space",
            [
                ("Total combinations before filtering", str(total_combinations_before_filtering)),
                ("Total feasible combinations after filtering", str(len(feasible_action_space))),
                ("Feasible combinations inspected per observation", str(len(feasible_action_space))),
            ],
        ),
        "",
        format_summary_table(
            "Sample Used for Optimization",
            [
                ("Sample source", sample_source),
                ("Configured sample size", str(SAMPLE_SIZE)),
                ("Actual sample size used", f"{len(sample_df):,}"),
                ("Random state", str(RANDOM_STATE)),
            ],
        ),
        "",
        format_summary_table(
            "Baseline vs Optimized Results",
            [
                ("Average baseline discomfort probability", f"{summary['average_baseline_probability']:.4f}"),
                ("Average optimized discomfort probability", f"{summary['average_optimized_probability']:.4f}"),
                ("Average probability reduction", f"{summary['average_probability_reduction']:.4f}"),
                ("Median probability reduction", f"{summary['median_probability_reduction']:.4f}"),
                ("Average number of action changes", f"{summary['average_number_of_action_changes']:.4f}"),
                ("Average penalty value", f"{summary['average_penalty']:.4f}"),
                ("Average objective value", f"{summary['average_objective']:.4f}"),
                ("Percentage with at least one recommended change", f"{summary['percentage_with_change']:.2f}%"),
            ],
        ),
        "",
        "Action Recommendation Patterns",
        "-" * len("Action Recommendation Patterns"),
        "Frequency of each action being recommended for change:",
        *action_frequency_lines,
        "",
        "Most common recommended action combinations:",
        *most_common_combo_lines,
        "",
        "Sensitivity Analysis",
        "-" * len("Sensitivity Analysis"),
        "The following results show how the optimization outcomes change as the action-change penalty lambda varies:",
        *sensitivity_lines,
        "",
        "Key Interpretation",
        "-" * len("Key Interpretation"),
        interpretation,
        "",
        "Limitations",
        "-" * len("Limitations"),
        limitations,
    ]

    return "\n".join(report_sections) + "\n"


# =============================================================================
# Main Workflow
# =============================================================================

def main() -> None:
    """Run the complete optimization and recommendation workflow."""
    sns.set_theme(style="whitegrid")
    ensure_output_directories()

    # =========================================================================
    # Load inputs
    # =========================================================================
    cleaned_df, model, preprocessor, test_predictions_df = load_inputs()
    required_features = get_required_model_features(model, preprocessor)
    (
        modelling_df,
        available_action_vars,
        missing_action_vars,
        missing_non_action_features,
        model_action_vars,
    ) = prepare_modeling_frame(cleaned_df, required_features)

    if not model_action_vars:
        raise ValueError("The saved model does not use any configured action variables, so optimization cannot proceed.")

    print("\n" + "=" * 80)
    print("Files Loaded")
    print("=" * 80)
    print(f"Cleaned dataset loaded: {CLEANED_DATA_PATH}")
    print(f"Best model loaded: {BEST_MODEL_PATH}")
    print(f"Best preprocessor loaded: {BEST_PREPROCESSOR_PATH}")
    print(
        "Saved ML test-set file: "
        f"{TEST_SET_PREDICTIONS_PATH if test_predictions_df is not None else 'Not available'}"
    )
    print(f"Required model features: {required_features}")
    print(f"Action variables available in data and model: {available_action_vars}")
    print(f"Action variables missing from loaded data: {missing_action_vars}")

    # =========================================================================
    # Feasible action space
    # =========================================================================
    total_combinations_before_filtering = 2 ** len(available_action_vars) if available_action_vars else 1
    feasible_action_space = build_feasible_action_space(available_action_vars)
    print("\n" + "=" * 80)
    print("Feasible Action Space")
    print("=" * 80)
    print(f"Total combinations before filtering: {total_combinations_before_filtering}")
    print(f"Total feasible combinations after filtering: {len(feasible_action_space)}")

    # =========================================================================
    # Optimization sample
    # =========================================================================
    sample_df, sample_source = build_optimization_sample(modelling_df, test_predictions_df)
    print("\n" + "=" * 80)
    print("Optimization Sample")
    print("=" * 80)
    print(f"Sample source: {sample_source}")
    print(f"Observations selected for optimization: {len(sample_df):,}")

    # =========================================================================
    # Main optimization run
    # =========================================================================
    optimization_results_df = optimize_dataset(
        sample_df=sample_df,
        model=model,
        preprocessor=preprocessor,
        required_features=required_features,
        available_action_vars=available_action_vars,
        feasible_action_space=feasible_action_space,
        lambda_penalty=DEFAULT_LAMBDA,
    )
    summary = summarize_results(optimization_results_df, available_action_vars)

    # =========================================================================
    # Sensitivity analysis
    # =========================================================================
    sensitivity_df = run_lambda_sensitivity_analysis(
        sample_df=sample_df,
        model=model,
        preprocessor=preprocessor,
        required_features=required_features,
        available_action_vars=available_action_vars,
        feasible_action_space=feasible_action_space,
    )

    # =========================================================================
    # Save outputs
    # =========================================================================
    save_optional_outputs(optimization_results_df, sensitivity_df, summary)
    full_report = build_full_report(
        cleaned_df=cleaned_df,
        test_predictions_df=test_predictions_df,
        required_features=required_features,
        available_action_vars=available_action_vars,
        missing_action_vars=missing_action_vars,
        missing_non_action_features=missing_non_action_features,
        total_combinations_before_filtering=total_combinations_before_filtering,
        feasible_action_space=feasible_action_space,
        sample_df=sample_df,
        sample_source=sample_source,
        summary=summary,
        sensitivity_df=sensitivity_df,
    )
    PRIMARY_REPORT_PATH.write_text(full_report, encoding="utf-8")

    # =========================================================================
    # Final console summary
    # =========================================================================
    print("\n" + "=" * 80)
    print("Final Summary")
    print("=" * 80)
    print(f"Main report saved to: {PRIMARY_REPORT_PATH}")
    print(f"Observations optimized: {len(sample_df):,}")
    print(f"Action variables used: {available_action_vars}")
    print(f"Average baseline discomfort probability: {summary['average_baseline_probability']:.4f}")
    print(f"Average optimized discomfort probability: {summary['average_optimized_probability']:.4f}")
    print(f"Average probability reduction: {summary['average_probability_reduction']:.4f}")
    print(f"Percentage with recommended change: {summary['percentage_with_change']:.2f}%")

    # -----------------------------------------------------------------------------
    # Methodological note:
    # Recommendations are based on patterns learned by the predictive model under
    # observed data conditions. This optimization stage does not establish causal
    # effects of actions. Its purpose is to support building-management decision-
    # making by identifying feasible action settings associated with lower predicted
    # discomfort risk in the historical data.
    # -----------------------------------------------------------------------------


if __name__ == "__main__":
    main()
