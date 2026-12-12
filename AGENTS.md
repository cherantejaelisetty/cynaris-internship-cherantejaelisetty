# Project Rules for Logistify AI
- Git Workflow: Never commit directly to `main`. All changes happen on `feat/cynaris-*` branches.
- Paths: Always use `pathlib.Path` relative to the project root. Never hardcode local drive paths.
- ML Engineering: Wrap all preprocessing and feature engineering inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects to prevent data leakage.
- Acceptance Targets: Hold-out accuracy >= 78%, confusion matrix chart, feature importance chart, and batch scorer processing 1,000 rows in < 30s.
