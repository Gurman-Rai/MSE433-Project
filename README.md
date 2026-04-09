# Thermal Comfort Decision Support System

This project uses the ASHRAE Global Thermal Comfort Database II to build a thermal comfort decision support system. The workflow is:

1. Data preparation
2. Exploratory data analysis
3. Machine learning
4. Optimization-based recommendation
5. Dashboard / decision support interface

This README explains:

- what you need installed
- the order to run the files
- the exact commands to use
- which outputs each stage creates


## Project Structure

Main files in this project:

- `01_data_preparation.ipynb`
- `02_exploratory_data_analysis.ipynb`
- `02_machine_learning_models.py`
- `03_optimization_recommendation_system.py`
- `dashboard_app.py`

Main output folders created during the workflow:

- `outputs/`
- `eda_outputs/`
- `ml_outputs/`
- `optimization_outputs/`


## Python Version

Recommended:

- Python `3.11`


## Required Modules

Install these packages before running the project:

- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `xgboost`
- `joblib`
- `notebook`
- `jupyter`
- `streamlit`

You can install them with:

```powershell
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib notebook jupyter streamlit
```

If you are using your specific Python installation, use:

```powershell
& "C:\Program Files\Python311\python.exe" -m pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib notebook jupyter streamlit
```


## Before You Start

Open PowerShell and move into the project folder:

```powershell
cd C:\Users\gurma\Desktop\Coding\MSE433\project
```

All commands below assume you are inside this folder.


## Run Order

Run the project in this order:

1. `01_data_preparation.ipynb`
2. `02_exploratory_data_analysis.ipynb`
3. `02_machine_learning_models.py`
4. `03_optimization_recommendation_system.py`
5. `dashboard_app.py`


## Step 1: Data Preparation

File:

- `01_data_preparation.ipynb`

Purpose:

- load and clean the ASHRAE dataset
- create the prepared modelling dataset
- save cleaned outputs to `outputs/`

How to run:

1. Start Jupyter:

```powershell
jupyter notebook
```

2. Open:

- `01_data_preparation.ipynb`

3. Run all cells from top to bottom.

Expected main outputs:

- `outputs/cleaned_dataset.csv`
- `outputs/modeling_dataset.csv`
- other supporting files in `outputs/`

Important:

- You must run this notebook first.
- The later stages depend on `outputs/cleaned_dataset.csv`.


## Step 2: Exploratory Data Analysis

File:

- `02_exploratory_data_analysis.ipynb`

Purpose:

- describe the cleaned dataset
- visualize the target distribution
- visualize key numeric and contextual variables
- save figures and summary tables for the report

How to run:

1. In Jupyter, open:

- `02_exploratory_data_analysis.ipynb`

2. Run all cells from top to bottom.

Expected main outputs:

- `eda_outputs/figures/`
- `eda_outputs/tables/`
- `eda_outputs/eda_summary_report.txt`

Examples of saved figures:

- `figure_01_target_distribution.png`
- `figure_02_numeric_histograms.png`
- `figure_03_numeric_boxplots.png`
- `figure_10_correlation_heatmap.png`


## Step 3: Machine Learning

File:

- `02_machine_learning_models.py`

Purpose:

- train and compare Logistic Regression, Random Forest, and XGBoost
- evaluate the models using cross-validation and a test set
- select the best model
- save model artifacts, predictions, and evaluation outputs

How to run:

```powershell
python 02_machine_learning_models.py
```

If needed with your Python path:

```powershell
& "C:\Program Files\Python311\python.exe" 02_machine_learning_models.py
```

Expected main outputs:

- `ml_outputs/model_comparison.csv`
- `ml_outputs/cross_validation_results.csv`
- `ml_outputs/test_set_predictions.csv`
- `ml_outputs/best_model.joblib`
- `ml_outputs/best_preprocessor.joblib`
- `ml_outputs/feature_importance.csv`
- `ml_outputs/ml_summary_report.txt`
- `ml_outputs/ml_run_output.txt`
- `ml_outputs/model_evaluation_details.txt`
- `ml_outputs/figures/`

Important notes:

- This script uses `outputs/cleaned_dataset.csv`
- `xgboost` must be installed before running it
- confusion matrices are saved in `ml_outputs/figures/`

Best-model confusion matrix file:

- `ml_outputs/figures/confusion_matrix_scenario_b_random_forest.png`


## Step 4: Optimization-Based Recommendation

File:

- `03_optimization_recommendation_system.py`

Purpose:

- load the saved best model from the machine learning stage
- enumerate feasible control-action combinations
- score each combination using the trained Random Forest model
- recommend low-risk adaptive control settings
- run lambda sensitivity analysis

How to run:

```powershell
python 03_optimization_recommendation_system.py
```

If needed with your Python path:

```powershell
& "C:\Program Files\Python311\python.exe" 03_optimization_recommendation_system.py
```

Expected main outputs:

- `optimization_outputs/optimization_full_report.txt`
- `optimization_outputs/case_level_recommendations.csv`
- `optimization_outputs/lambda_sensitivity_results.csv`
- `optimization_outputs/figures/`

Important:

- Run the machine learning script first.
- This script depends on:
  - `ml_outputs/best_model.joblib`
  - `ml_outputs/best_preprocessor.joblib`
  - `outputs/cleaned_dataset.csv`


## Step 5: Dashboard

File:

- `dashboard_app.py`

Purpose:

- provide the final decision support interface
- predict thermal discomfort risk for a user-defined scenario
- recommend adaptive controls
- show model and optimization insights
- support what-if exploration

How to run:

Do **not** run it with plain `python dashboard_app.py`.

Run it with Streamlit:

```powershell
streamlit run dashboard_app.py
```

Or:

```powershell
python -m streamlit run dashboard_app.py
```

With your Python path:

```powershell
& "C:\Program Files\Python311\python.exe" -m streamlit run dashboard_app.py
```

What will happen:

- Streamlit starts a local web app
- your browser opens automatically, or it gives you a local URL
- you use the dashboard in the browser, not in the terminal

Important:

- If you run the dashboard with plain `python`, Streamlit will show many warnings like:
  - `missing ScriptRunContext`
  - `Session state does not function when running a script without streamlit run`
- That is not a code bug. It just means the app was started the wrong way.


## Recommended Full Workflow

If you want the full project pipeline from scratch:

1. Run `01_data_preparation.ipynb`
2. Run `02_exploratory_data_analysis.ipynb`
3. Run `02_machine_learning_models.py`
4. Run `03_optimization_recommendation_system.py`
5. Run `dashboard_app.py` with Streamlit


## Quick Command Summary

From the project folder:

```powershell
jupyter notebook
python 02_machine_learning_models.py
python 03_optimization_recommendation_system.py
python -m streamlit run dashboard_app.py
```


## Output Dependency Summary

`01_data_preparation.ipynb` creates:

- `outputs/cleaned_dataset.csv`
- `outputs/modeling_dataset.csv`

`02_exploratory_data_analysis.ipynb` uses:

- `outputs/cleaned_dataset.csv`

`02_machine_learning_models.py` uses:

- `outputs/cleaned_dataset.csv`

`03_optimization_recommendation_system.py` uses:

- `outputs/cleaned_dataset.csv`
- `ml_outputs/best_model.joblib`
- `ml_outputs/best_preprocessor.joblib`

`dashboard_app.py` uses:

- `outputs/cleaned_dataset.csv`
- `ml_outputs/best_model.joblib`
- `ml_outputs/best_preprocessor.joblib`
- `ml_outputs/feature_importance.csv`
- `ml_outputs/model_comparison.csv`
- `ml_outputs/test_set_predictions.csv`
- `optimization_outputs/case_level_recommendations.csv`
- `optimization_outputs/lambda_sensitivity_results.csv`


## Troubleshooting

### 1. `xgboost` not found

Error example:

- `ModuleNotFoundError: No module named 'xgboost'`

Fix:

```powershell
pip install xgboost
```


### 2. Streamlit warnings about `ScriptRunContext`

Cause:

- the dashboard was run with `python dashboard_app.py`

Fix:

```powershell
python -m streamlit run dashboard_app.py
```


### 3. File not found errors

Cause:

- files are being run out of order
- or you are not in the project folder

Fix:

1. `cd` into the project folder
2. run the files in the required order


### 4. Notebook not opening

Fix:

```powershell
jupyter notebook
```

Then open the `.ipynb` files in the browser interface.


## Final Notes

- The machine learning and optimization stages depend on outputs from earlier stages.
- The dashboard is the final user-facing layer and should be run last.
- Recommendations in the project are based on patterns learned from historical data and do not prove causal effects.
