# MLOps Databricks Project

This repository is an example machine learning operations (MLOps) project structured for use on Databricks.  It includes utilities for ingesting and processing raw data, feature engineering, training and evaluating models, and basic monitoring.  All components are designed to run natively on Databricks using PySpark and MLflow without relying on Docker, Kubernetes or any custom API layer.

## Structure

```
mlops_databricks_project/
├── data/                 # Local data placeholders (raw/processed/external)
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/            # Example Databricks notebooks for each pipeline stage
│   ├── 01_data_exploration.py
│   ├── 02_data_cleaning.py
│   ├── 03_feature_engineering.py
│   ├── 04_model_training.py
│   └── 05_model_evaluation.py
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   ├── data_preprocessor.py
│   │   └── feature_engineer.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_model.py
│   │   ├── predict_model.py
│   │   └── evaluate_model.py
│   └── utils/
│       ├── __init__.py
│       ├── config.py
│       └── logger.py
├── tests/
│   ├── test_data/
│   │   ├── __init__.py
│   │   ├── test_data_preprocessor.py
│   │   └── test_feature_engineer.py
│   └── test_models/
│       ├── __init__.py
│       ├── test_train_model.py
│       └── test_evaluate_model.py
├── monitoring/
│   ├── model_monitoring.py
│   └── data_drift_detection.py
├── .github/workflows/
│   └── ci.yml
├── requirements.txt
└── Makefile
```

## Development Workflow

1. **Development** takes place locally using VS Code.  Code is pushed to GitHub as a normal Python repository; the notebooks are plain `.py` files that Databricks can import directly.
2. **Continuous integration** is provided by GitHub Actions (`.github/workflows/ci.yml`) which installs dependencies and runs unit tests on each push and pull request.
3. **Deployment to Databricks** is achieved using [Databricks Repos](https://docs.databricks.com/repos/index.html).  After reviewing a pull request, merge your changes to `main`, then pull them into a Databricks Repo in your workspace.  The notebooks and Python modules can then be run in a Databricks environment without containerisation.

## Getting Started

1. Create a Python virtual environment and install the requirements:

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Open the repository in VS Code and develop your notebooks and modules.  The notebooks in `notebooks/` can be run locally or uploaded into Databricks.

3. To run the tests locally:

   ```sh
   pytest -q
   ```

4. Commit and push your changes to GitHub.  The CI workflow will run automatically.

5. In Databricks, create a Repo connected to your GitHub repository and pull the latest changes.  Execute the notebooks to process data, train models and evaluate results.
