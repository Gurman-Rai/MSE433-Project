"""
02_machine_learning_models.py

Machine learning stage for the ASHRAE Global Thermal Comfort Database II project.
This script trains and compares binary classification models to predict whether
thermal conditions are unacceptable to occupants.
"""

from __future__ import annotations

import sys
from pathlib import Path
import textwrap
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "xgboost is required for this script. Install it with `pip install xgboost` "
        "before running 02_machine_learning_models.py."
    ) from exc


# Use a non-interactive backend so figures can be saved safely in scripts,
# notebooks, and Windows terminals without Tkinter main-loop issues.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_COLUMN = "target_thermal_unacceptable"

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_DIR / "outputs"
ML_OUTPUTS_DIR = PROJECT_DIR / "ml_outputs"
FIGURES_DIR = ML_OUTPUTS_DIR / "figures"
RUN_LOG_PATH = ML_OUTPUTS_DIR / "ml_run_output.txt"
EVALUATION_DETAILS_PATH = ML_OUTPUTS_DIR / "model_evaluation_details.txt"

DATASET_CANDIDATES = [
    OUTPUTS_DIR / "cleaned_dataset.csv",
    OUTPUTS_DIR / "modeling_dataset.csv",
]

REQUESTED_FEATURE_GROUPS = {
    "indoor_environment": ["ta", "top", "tr", "rh", "vel"],
    "personal": ["clo", "met"],
    "outdoor_context": ["t_out", "t_out_isd", "t_mot_isd", "rh_out", "rh_out_isd"],
    "building_context": ["building_type", "cooling_type", "climate", "season", "country"],
    "control_state": ["fan", "window", "heater", "blind_curtain", "door"],
}


class Tee:
    """Write printed output to both the terminal and a log file."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def ensure_output_directories() -> None:
    """Create output folders if they do not already exist."""
    ML_OUTPUTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def load_prepared_dataset() -> tuple[pd.DataFrame, Path]:
    """
    Load the best available prepared dataset while avoiding data leakage.

    Preference is given to the cleaned dataset because the modeling dataset is
    already transformed and may include preprocessing performed before splitting.
    """
    preferred_path = OUTPUTS_DIR / "cleaned_dataset.csv"
    fallback_path = OUTPUTS_DIR / "modeling_dataset.csv"

    if preferred_path.exists():
        selected_path = preferred_path
    elif fallback_path.exists():
        selected_path = fallback_path
        warnings.warn(
            "cleaned_dataset.csv was not found. Falling back to modeling_dataset.csv. "
            "Review preprocessing carefully to confirm no leakage was introduced earlier."
        )
    else:
        expected_files = "\n".join(str(path) for path in DATASET_CANDIDATES)
        raise FileNotFoundError(
            "No prepared dataset was found.\nExpected one of:\n" + expected_files
        )

    df = pd.read_csv(selected_path)
    return df, selected_path


def validate_and_prepare_target(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Confirm target availability and remove rows with missing target labels."""
    if target_column not in df.columns:
        raise KeyError(
            f"Required target column '{target_column}' is missing from the selected dataset."
        )

    initial_rows = len(df)
    df = df.copy()
    df = df.loc[df[target_column].notna()].copy()
    df[target_column] = df[target_column].astype(int)

    dropped_rows = initial_rows - len(df)
    print("\n" + "=" * 80)
    print("Load Data")
    print("=" * 80)
    print(f"Target column: {target_column}")
    print(f"Rows before target filtering: {initial_rows:,}")
    print(f"Rows removed due to missing target: {dropped_rows:,}")
    print(f"Rows retained for modelling: {len(df):,}")

    return df


def print_dataset_overview(df: pd.DataFrame, source_path: Path) -> None:
    """Print dataset shape, preview, and target distribution."""
    print(f"Selected dataset: {source_path}")
    print(f"Dataset shape after filtering: {df.shape}")
    print("\nDataset preview:")
    print(df.head())
    print("\nTarget distribution:")
    target_distribution = df[TARGET_COLUMN].value_counts(normalize=False).sort_index()
    target_percentages = df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100
    distribution_table = pd.DataFrame(
        {"count": target_distribution, "percentage": target_percentages.round(2)}
    )
    print(distribution_table)


def evaluate_class_imbalance(y: pd.Series) -> dict[str, float | bool]:
    """
    Check class balance and derive balancing parameters.

    A dataset is flagged as imbalanced when the minority class represents less
    than 40% of observations.
    """
    class_counts = y.value_counts().sort_index()
    negative_count = int(class_counts.get(0, 0))
    positive_count = int(class_counts.get(1, 0))
    total_count = negative_count + positive_count
    minority_share = min(negative_count, positive_count) / total_count if total_count else 0.0
    imbalance_flag = minority_share < 0.40
    scale_pos_weight = (negative_count / positive_count) if positive_count else 1.0

    print("\n" + "=" * 80)
    print("Class Imbalance Check")
    print("=" * 80)
    print(f"Negative class count (0 = acceptable): {negative_count:,}")
    print(f"Positive class count (1 = unacceptable): {positive_count:,}")
    print(f"Minority class share: {minority_share:.3f}")
    print(f"Imbalanced dataset detected: {imbalance_flag}")
    if imbalance_flag:
        print("Balanced class handling will be used for Logistic Regression and Random Forest.")
        print(f"XGBoost scale_pos_weight: {scale_pos_weight:.3f}")
    else:
        print("Class distribution is reasonably balanced. Default class weights will be used.")

    return {
        "is_imbalanced": imbalance_flag,
        "negative_count": negative_count,
        "positive_count": positive_count,
        "minority_share": minority_share,
        "scale_pos_weight": scale_pos_weight,
    }


def identify_available_features(df: pd.DataFrame) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Identify requested features that are available in the dataset."""
    available_by_group: dict[str, list[str]] = {}
    found_features: list[str] = []
    missing_features: list[str] = []

    print("\n" + "=" * 80)
    print("Feature Selection")
    print("=" * 80)

    for group_name, group_features in REQUESTED_FEATURE_GROUPS.items():
        present = [column for column in group_features if column in df.columns]
        missing = [column for column in group_features if column not in df.columns]
        available_by_group[group_name] = present
        found_features.extend(present)
        missing_features.extend(missing)
        print(f"{group_name}:")
        print(f"  Found   -> {present if present else 'None'}")
        print(f"  Missing -> {missing if missing else 'None'}")

    return available_by_group, found_features, missing_features


def build_feature_scenarios(available_by_group: dict[str, list[str]]) -> dict[str, list[str]]:
    """Create scenario A and B feature lists."""
    scenario_a = (
        available_by_group["indoor_environment"]
        + available_by_group["personal"]
        + available_by_group["outdoor_context"]
        + available_by_group["building_context"]
    )
    scenario_b = scenario_a + available_by_group["control_state"]

    scenarios = {
        "Scenario A - No Control Variables": scenario_a,
        "Scenario B - With Control Variables": scenario_b,
    }

    print("\n" + "=" * 80)
    print("Scenario Construction")
    print("=" * 80)
    for scenario_name, columns in scenarios.items():
        print(f"{scenario_name} ({len(columns)} features):")
        print(columns if columns else "No valid features found.")

    return scenarios


def make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """Create a column transformer for a given feature set."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), numeric_features),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def build_model_pipelines(
    numeric_features: list[str],
    categorical_features: list[str],
    imbalance_info: dict[str, float | bool],
) -> dict[str, Pipeline]:
    """Create leakage-safe modelling pipelines for each algorithm."""
    class_weight = "balanced" if imbalance_info["is_imbalanced"] else None
    scale_pos_weight = imbalance_info["scale_pos_weight"] if imbalance_info["is_imbalanced"] else 1.0

    return {
        "Logistic Regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    make_preprocessor(
                        numeric_features=numeric_features,
                        categorical_features=categorical_features,
                        scale_numeric=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        solver="lbfgs",
                        class_weight=class_weight,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    make_preprocessor(
                        numeric_features=numeric_features,
                        categorical_features=categorical_features,
                        scale_numeric=False,
                    ),
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        class_weight=class_weight,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                (
                    "preprocessor",
                    make_preprocessor(
                        numeric_features=numeric_features,
                        categorical_features=categorical_features,
                        scale_numeric=False,
                    ),
                ),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        scale_pos_weight=scale_pos_weight,
                    ),
                ),
            ]
        ),
    }


def get_feature_type_lists(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into numeric and categorical feature lists."""
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]
    return numeric_features, categorical_features


def run_cross_validation(
    pipelines: dict[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series, scenario_name: str
) -> pd.DataFrame:
    """Run 5-fold cross-validation on the training data."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    records: list[dict[str, object]] = []

    print("\n" + "=" * 80)
    print("Cross-Validation")
    print("=" * 80)
    print(f"Scenario: {scenario_name}")

    for model_name, pipeline in pipelines.items():
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            n_jobs=1,
            return_train_score=False,
        )
        record = {
            "scenario": scenario_name,
            "model": model_name,
            "cv_roc_auc_mean": np.mean(cv_scores["test_roc_auc"]),
            "cv_roc_auc_std": np.std(cv_scores["test_roc_auc"]),
            "cv_f1_mean": np.mean(cv_scores["test_f1"]),
            "cv_f1_std": np.std(cv_scores["test_f1"]),
        }
        records.append(record)
        print(
            f"{model_name}: "
            f"ROC-AUC={record['cv_roc_auc_mean']:.4f} (+/- {record['cv_roc_auc_std']:.4f}), "
            f"F1={record['cv_f1_mean']:.4f} (+/- {record['cv_f1_std']:.4f})"
        )

    return pd.DataFrame(records)


def fit_and_evaluate_models(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scenario_name: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Train pipelines and evaluate them on the held-out test set."""
    results: list[dict[str, object]] = []
    fitted_objects: dict[str, dict[str, object]] = {}

    print("\n" + "=" * 80)
    print("Test Evaluation")
    print("=" * 80)
    print(f"Scenario: {scenario_name}")

    for model_name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        conf_matrix = confusion_matrix(y_test, predictions)
        class_report = classification_report(y_test, predictions, digits=4)

        result = {
            "scenario": scenario_name,
            "model": model_name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }
        results.append(result)

        fitted_objects[model_name] = {
            "pipeline": pipeline,
            "predictions": predictions,
            "probabilities": probabilities,
            "confusion_matrix": conf_matrix,
            "classification_report": class_report,
        }

        print(
            f"{model_name}: "
            f"Accuracy={result['accuracy']:.4f}, "
            f"Precision={result['precision']:.4f}, "
            f"Recall={result['recall']:.4f}, "
            f"F1={result['f1_score']:.4f}, "
            f"ROC-AUC={result['roc_auc']:.4f}"
        )
        print("Confusion matrix:")
        print(pd.DataFrame(
            conf_matrix,
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        ).to_string())
        print("Classification report:")
        print(class_report)

    return pd.DataFrame(results), fitted_objects


def save_confusion_matrix_plots(
    evaluation_objects: dict[str, dict[str, object]], scenario_label_safe: str
) -> None:
    """Save a confusion matrix heatmap for each model."""
    for model_name, model_outputs in evaluation_objects.items():
        matrix = model_outputs["confusion_matrix"]
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Predicted 0", "Predicted 1"],
            yticklabels=["Actual 0", "Actual 1"],
        )
        plt.title(f"Confusion Matrix: {model_name}\n{scenario_label_safe.replace('_', ' ')}")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        filename = f"confusion_matrix_{scenario_label_safe}_{model_name.lower().replace(' ', '_')}.png"
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / filename, dpi=300)
        plt.close()


def create_roc_comparison_plot(
    comparison_records: list[dict[str, object]], y_test: pd.Series
) -> None:
    """Create a combined ROC curve for all models on the test set."""
    plt.figure(figsize=(10, 8))
    for record in comparison_records:
        fpr, tpr, _ = roc_curve(y_test, record["probabilities"])
        label = (
            f"{record['scenario_short']} | {record['model']} "
            f"(AUC={record['roc_auc']:.3f})"
        )
        plt.plot(fpr, tpr, linewidth=2, label=label)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison on the Test Set")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve_comparison.png", dpi=300)
    plt.close()


def create_metric_bar_chart(model_comparison: pd.DataFrame) -> None:
    """Create a grouped bar chart for test-set model performance."""
    plot_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    plot_df = model_comparison.copy()
    plot_df["model_label"] = plot_df["scenario_short"] + " | " + plot_df["model"]
    melted = plot_df.melt(
        id_vars="model_label",
        value_vars=plot_columns,
        var_name="metric",
        value_name="score",
    )

    plt.figure(figsize=(14, 7))
    sns.barplot(data=melted, x="model_label", y="score", hue="metric")
    plt.ylim(0, 1.0)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.title("Model Performance Comparison on the Test Set")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_performance_bar_chart.png", dpi=300)
    plt.close()


def extract_feature_importance(best_pipeline: Pipeline, best_model_name: str) -> pd.DataFrame:
    """Extract a feature importance table for the best-performing model."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if best_model_name == "Logistic Regression":
        coefficients = classifier.coef_[0]
        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": coefficients,
                "absolute_importance": np.abs(coefficients),
                "direction": np.where(coefficients >= 0, "positive", "negative"),
            }
        ).sort_values("absolute_importance", ascending=False)
    else:
        importances = classifier.feature_importances_
        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importances,
                "absolute_importance": np.abs(importances),
                "direction": "positive",
            }
        ).sort_values("importance", ascending=False)

    return importance_df.reset_index(drop=True)


def plot_feature_importance(importance_df: pd.DataFrame, best_model_name: str) -> None:
    """Save a feature importance plot for the selected best model."""
    if best_model_name == "Logistic Regression":
        top_positive = importance_df[importance_df["direction"] == "positive"].head(10)
        top_negative = importance_df[importance_df["direction"] == "negative"].head(10)
        plot_df = pd.concat([top_positive, top_negative], axis=0).copy()
        plot_df = plot_df.sort_values("importance")
        plt.figure(figsize=(12, 8))
        colors = ["#C44E52" if value < 0 else "#4C72B0" for value in plot_df["importance"]]
        plt.barh(plot_df["feature"], plot_df["importance"], color=colors)
        plt.xlabel("Coefficient")
        plt.ylabel("Feature")
        plt.title("Top Positive and Negative Logistic Regression Coefficients")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "feature_importance_best_model.png", dpi=300)
        plt.close()
    else:
        plot_df = importance_df.head(20).sort_values("importance")
        plt.figure(figsize=(12, 8))
        plt.barh(plot_df["feature"], plot_df["importance"], color="#4C72B0")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.title(f"Top 20 Feature Importances: {best_model_name}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "feature_importance_best_model.png", dpi=300)
        plt.close()


def build_feature_summary_text(importance_df: pd.DataFrame, best_model_name: str) -> tuple[str, list[str]]:
    """Create a readable feature interpretation summary."""
    if best_model_name == "Logistic Regression":
        top_positive = importance_df[importance_df["direction"] == "positive"].head(5)
        top_negative = importance_df[importance_df["direction"] == "negative"].head(5)
        influential_features = pd.concat([top_positive, top_negative], axis=0)["feature"].tolist()

        summary = [
            "Feature importance summary:",
            "The best model is Logistic Regression, so coefficient direction matters.",
            "Positive coefficients increase the predicted likelihood of thermal unacceptability.",
            "Negative coefficients decrease the predicted likelihood of thermal unacceptability.",
            "",
            "Top positive predictors:",
        ]
        summary.extend(
            [
                f"- {row.feature}: coefficient={row.importance:.4f}"
                for row in top_positive.itertuples(index=False)
            ]
        )
        summary.append("")
        summary.append("Top negative predictors:")
        summary.extend(
            [
                f"- {row.feature}: coefficient={row.importance:.4f}"
                for row in top_negative.itertuples(index=False)
            ]
        )
    else:
        top_features = importance_df.head(10)
        influential_features = top_features["feature"].tolist()
        summary = [
            "Feature importance summary:",
            f"The best model is {best_model_name}, so feature importance reflects relative predictive contribution.",
            "",
            "Top influential predictors:",
        ]
        summary.extend(
            [
                f"- {row.feature}: importance={row.importance:.4f}"
                for row in top_features.itertuples(index=False)
            ]
        )

    return "\n".join(summary), influential_features


def save_text_report(report_text: str) -> None:
    """Write the summary report to disk."""
    report_path = ML_OUTPUTS_DIR / "ml_summary_report.txt"
    report_path.write_text(report_text, encoding="utf-8")


def save_model_evaluation_details(model_registry: list[dict[str, object]]) -> None:
    """Save confusion matrices and classification reports for all models."""
    lines: list[str] = []
    lines.append("ASHRAE Global Thermal Comfort Database II")
    lines.append("Model Evaluation Details")
    lines.append("")

    for item in model_registry:
        confusion_df = pd.DataFrame(
            item["confusion_matrix"],
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        )
        lines.append("=" * 80)
        lines.append(f"Scenario: {item['scenario_name']}")
        lines.append(f"Model: {item['model_name']}")
        lines.append("Confusion Matrix:")
        lines.append(confusion_df.to_string())
        lines.append("")
        lines.append("Classification Report:")
        lines.append(str(item["classification_report"]).strip())
        lines.append("")

    EVALUATION_DETAILS_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run the complete machine learning workflow."""
    warnings.filterwarnings("ignore", category=UserWarning)
    sns.set_theme(style="whitegrid")
    ensure_output_directories()
    original_stdout = sys.stdout
    log_file = RUN_LOG_PATH.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)

    try:
        # =============================================================================
        # Load Data
        # =============================================================================
        raw_df, source_path = load_prepared_dataset()
        modelling_df = validate_and_prepare_target(raw_df, TARGET_COLUMN)
        print_dataset_overview(modelling_df, source_path)

        # =============================================================================
        # Feature Selection
        # =============================================================================
        available_by_group, found_features, missing_features = identify_available_features(modelling_df)
        if not found_features:
            raise ValueError("No requested modelling features were found in the selected dataset.")

        # =============================================================================
        # Scenario Construction
        # =============================================================================
        scenarios = build_feature_scenarios(available_by_group)

        # =============================================================================
        # Train-Test Split
        # =============================================================================
        y = modelling_df[TARGET_COLUMN]

        train_indices, test_indices = train_test_split(
            modelling_df.index,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=RANDOM_STATE,
        )

        train_df = modelling_df.loc[train_indices].copy()
        test_df = modelling_df.loc[test_indices].copy()
        y_train = train_df[TARGET_COLUMN]
        y_test = test_df[TARGET_COLUMN]
        imbalance_info = evaluate_class_imbalance(y_train)

        print("\n" + "=" * 80)
        print("Train-Test Split")
        print("=" * 80)
        print(f"Train shape (rows, columns): {train_df.shape}")
        print(f"Test shape (rows, columns): {test_df.shape}")
        print("Class balance diagnostics are based on the training split only.")

        all_cv_results: list[pd.DataFrame] = []
        all_test_results: list[pd.DataFrame] = []
        roc_plot_records: list[dict[str, object]] = []
        model_registry: list[dict[str, object]] = []

        for scenario_name, feature_columns in scenarios.items():
            if not feature_columns:
                print(f"\nSkipping {scenario_name} because no valid features were available.")
                continue

            scenario_short = "Scenario A" if "Scenario A" in scenario_name else "Scenario B"
            scenario_label_safe = scenario_short.lower().replace(" ", "_")
            X_train = train_df[feature_columns].copy()
            X_test = test_df[feature_columns].copy()
            numeric_features, categorical_features = get_feature_type_lists(X_train)

            # =============================================================================
            # Preprocessing
            # =============================================================================
            print("\n" + "=" * 80)
            print("Preprocessing")
            print("=" * 80)
            print(f"{scenario_name}")
            print(f"Included columns: {feature_columns}")
            print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
            print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

            # =============================================================================
            # Model Training
            # =============================================================================
            pipelines = build_model_pipelines(
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                imbalance_info=imbalance_info,
            )

            # =============================================================================
            # Cross-Validation
            # =============================================================================
            cv_results = run_cross_validation(
                pipelines=pipelines,
                X_train=X_train,
                y_train=y_train,
                scenario_name=scenario_name,
            )
            cv_results["scenario_short"] = scenario_short
            all_cv_results.append(cv_results)

            # =============================================================================
            # Test Evaluation
            # =============================================================================
            test_results, evaluation_objects = fit_and_evaluate_models(
                pipelines=pipelines,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                scenario_name=scenario_name,
            )
            test_results["scenario_short"] = scenario_short
            all_test_results.append(test_results)
            save_confusion_matrix_plots(evaluation_objects, scenario_label_safe)

            for model_name, model_outputs in evaluation_objects.items():
                test_row = test_results.loc[test_results["model"] == model_name].iloc[0].to_dict()
                roc_plot_records.append(
                    {
                        "scenario_short": scenario_short,
                        "model": model_name,
                        "roc_auc": test_row["roc_auc"],
                        "probabilities": model_outputs["probabilities"],
                    }
                )
                model_registry.append(
                    {
                        "scenario_name": scenario_name,
                        "scenario_short": scenario_short,
                        "model_name": model_name,
                        "feature_columns": feature_columns,
                        "pipeline": model_outputs["pipeline"],
                        "predictions": model_outputs["predictions"],
                        "probabilities": model_outputs["probabilities"],
                        "classification_report": model_outputs["classification_report"],
                        "confusion_matrix": model_outputs["confusion_matrix"],
                    }
                )

        if not all_test_results:
            raise RuntimeError("No models were trained because all scenarios were empty.")

        # =============================================================================
        # Model Comparison
        # =============================================================================
        cv_results_df = pd.concat(all_cv_results, ignore_index=True)
        test_results_df = pd.concat(all_test_results, ignore_index=True)
        model_comparison = test_results_df.merge(
            cv_results_df,
            on=["scenario", "scenario_short", "model"],
            how="left",
        )
        model_comparison = model_comparison.sort_values(
            by=["roc_auc", "f1_score"],
            ascending=[False, False],
        ).reset_index(drop=True)
        model_comparison["rank"] = np.arange(1, len(model_comparison) + 1)

        print("\n" + "=" * 80)
        print("Model Comparison")
        print("=" * 80)
        print(model_comparison)

        best_result = model_comparison.iloc[0]
        print(
            f"\nBest model: {best_result['model']} | {best_result['scenario_short']} "
            f"(ROC-AUC={best_result['roc_auc']:.4f}, F1={best_result['f1_score']:.4f})"
        )

        # =============================================================================
        # Visualizations
        # =============================================================================
        create_roc_comparison_plot(roc_plot_records, y_test)
        create_metric_bar_chart(model_comparison)

        # =============================================================================
        # Feature Importance
        # =============================================================================
        best_artifact = next(
            item
            for item in model_registry
            if item["scenario_short"] == best_result["scenario_short"]
            and item["model_name"] == best_result["model"]
        )
        best_pipeline = best_artifact["pipeline"]
        best_model_name = best_artifact["model_name"]
        best_feature_columns = best_artifact["feature_columns"]

        importance_df = extract_feature_importance(best_pipeline, best_model_name)
        plot_feature_importance(importance_df, best_model_name)
        feature_summary_text, top_influential_features = build_feature_summary_text(
            importance_df, best_model_name
        )

        # =============================================================================
        # Save Outputs
        # =============================================================================
        model_comparison.to_csv(ML_OUTPUTS_DIR / "model_comparison.csv", index=False)
        cv_results_df.to_csv(ML_OUTPUTS_DIR / "cross_validation_results.csv", index=False)
        importance_df.to_csv(ML_OUTPUTS_DIR / "feature_importance.csv", index=False)
        save_model_evaluation_details(model_registry)

        best_predictions_df = pd.DataFrame(
            {
                "row_index": test_df.index,
                "actual_target": y_test.values,
                "predicted_class": best_artifact["predictions"],
                "predicted_probability_unacceptable": best_artifact["probabilities"],
            }
        )
        best_predictions_df.to_csv(ML_OUTPUTS_DIR / "test_set_predictions.csv", index=False)

        joblib.dump(best_pipeline, ML_OUTPUTS_DIR / "best_model.joblib")
        joblib.dump(best_pipeline.named_steps["preprocessor"], ML_OUTPUTS_DIR / "best_preprocessor.joblib")

        report_text = textwrap.dedent(
            f"""
            ASHRAE Global Thermal Comfort Database II
            Machine Learning Summary Report

            Data source:
            - Selected file: {source_path}
            - Total rows retained for modelling: {len(modelling_df):,}
            - Training rows: {len(train_df):,}
            - Test rows: {len(test_df):,}

            Target variable:
            - Name: {TARGET_COLUMN}
            - Training class 0 count (acceptable): {imbalance_info['negative_count']:,}
            - Training class 1 count (unacceptable): {imbalance_info['positive_count']:,}
            - Minority class share: {imbalance_info['minority_share']:.3f}
            - Imbalanced dataset: {imbalance_info['is_imbalanced']}

            Feature availability:
            - Requested features found: {found_features}
            - Requested features missing: {missing_features}

            Best model:
            - Scenario: {best_result['scenario']}
            - Model: {best_model_name}
            - Features used: {best_feature_columns}
            - Test ROC-AUC: {best_result['roc_auc']:.4f}
            - Test F1-score: {best_result['f1_score']:.4f}
            - Test Accuracy: {best_result['accuracy']:.4f}
            - Test Precision: {best_result['precision']:.4f}
            - Test Recall: {best_result['recall']:.4f}
            - Cross-validated ROC-AUC: {best_result['cv_roc_auc_mean']:.4f} (+/- {best_result['cv_roc_auc_std']:.4f})
            - Cross-validated F1-score: {best_result['cv_f1_mean']:.4f} (+/- {best_result['cv_f1_std']:.4f})

            {feature_summary_text}

            Best-model classification report:
            {best_artifact['classification_report']}

            Best-model confusion matrix:
            {pd.DataFrame(
                best_artifact['confusion_matrix'],
                index=['Actual 0', 'Actual 1'],
                columns=['Predicted 0', 'Predicted 1'],
            ).to_string()}

            Project interpretation:
            The selected best model provides a predictive layer for identifying likely
            unacceptable indoor thermal conditions. In the next project stages, this
            model can support optimization by serving as the response function to be
            improved, and it can support dashboard development by offering real-time or
            scenario-based risk estimates for thermal unacceptability.
            """
        ).strip()
        save_text_report(report_text)

        # =============================================================================
        # Final Printed Summary
        # =============================================================================
        print("\n" + "=" * 80)
        print("Final Summary")
        print("=" * 80)
        print(f"Total rows used: {len(modelling_df):,}")
        print(f"Train shape: {train_df.shape}")
        print(f"Test shape: {test_df.shape}")
        print(
            "Training class balance: "
            f"0={imbalance_info['negative_count']:,}, 1={imbalance_info['positive_count']:,} "
            f"(minority share={imbalance_info['minority_share']:.3f})"
        )
        print(f"Best feature scenario: {best_result['scenario']}")
        print(f"Best model: {best_model_name}")
        print(f"Best ROC-AUC: {best_result['roc_auc']:.4f}")
        print(f"Best F1-score: {best_result['f1_score']:.4f}")
        print(f"Top influential features: {top_influential_features}")
        print(f"Run log saved to: {RUN_LOG_PATH}")
        print(f"Detailed evaluation text saved to: {EVALUATION_DETAILS_PATH}")

        # -----------------------------------------------------------------------------
        # Final note:
        # The selected best model forms the predictive engine for later project
        # stages. It can guide optimization by estimating how proposed control or
        # contextual changes affect thermal acceptability, and it can feed the
        # dashboard with interpretable risk scores and key driver information.
        # -----------------------------------------------------------------------------
    finally:
        sys.stdout.flush()
        sys.stdout = original_stdout
        log_file.close()


if __name__ == "__main__":
    main()
