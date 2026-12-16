from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numerical and categorical shipment features."""
    numeric_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    return preprocessor


if __name__ == "__main__":
    from src.data_loader import load_and_merge_data, get_features_and_target

    df = load_and_merge_data()
    X, y = get_features_and_target(df)

    preprocessor = build_preprocessor(X)
    X_transformed = preprocessor.fit_transform(X)

    feature_names = preprocessor.get_feature_names_out()
    print(f"Input feature count: {X.shape[1]}")
    print(f"Transformed feature matrix shape: {X_transformed.shape}")
    print(f"Null values after transformation: {pd.isna(X_transformed).sum()}")
    print(f"Sample transformed feature names (first 10):\n{list(feature_names[:10])}")
