from pathlib import Path
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Retail_Customer_Insights.csv"
SENTINEL = -9223372036854775808


def clean_data(df):
    df = df.copy()

    for column in [
        "Age",
        "Number_of_Children",
        "Credit_Score",
        "Internet_Usage_Hours_per_Week",
    ]:
        df.loc[df[column] == SENTINEL, column] = None

    df.loc[df["Age"] < 0, "Age"] = None
    df.loc[df["Annual_Income"] <= 0, "Annual_Income"] = None
    df.loc[df["Monthly_Expenditure"] <= 0, "Monthly_Expenditure"] = None
    return df


df = pd.read_csv(DATA_PATH)
df = clean_data(df)

target = "Purchase_History"
X = df.drop(columns=[target, "Customer_ID"])
y = df[target]

numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_preprocessor, numeric_columns),
        ("categorical", categorical_preprocessor, categorical_columns),
    ]
)

models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    ),
}

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

results = {}
test_predictions = {}

for name, model in models.items():
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    results[name] = {
        "accuracy": accuracy_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    test_predictions[name] = predictions


prediction_output = X_test.copy()
prediction_output["actual_Purchase_History"] = y_test
for name, predictions in test_predictions.items():
    prediction_output[f"predicted_Purchase_History_{name}"] = predictions

prediction_output.to_csv(
    BASE_DIR / "purchase_predictions.csv",
    index=False,
)

with open(
    BASE_DIR / "purchase_prediction_results.json",
    "w",
    encoding="utf-8",
) as output:
    json.dump(results, output, indent=2)

for name, metrics in results.items():
    print(f"\n{name}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")
