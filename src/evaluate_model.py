
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "movies.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

def evaluate_model():

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["budget", "revenue"])

    df = df[
        (df["budget"] > 0) &
        (df["revenue"] >= 0)
    ]

    df["success"] = (df["revenue"] > df["budget"]).astype(int)

    features = joblib.load(FEATURE_PATH)

    X = df[features]
    y = df["success"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("\nMovieIQ Model Evaluation")
    print("=" * 40)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]

        if y_test.nunique() == 2:
            auc = roc_auc_score(y_test, probabilities)
            print("ROC-AUC:", auc)

            RocCurveDisplay.from_predictions(
                y_test, probabilities
            )

            plt.savefig(
                REPORT_DIR / "roc_curve.png",
                bbox_inches="tight"
            )

            plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions
    )

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.close()

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nEvaluation completed successfully!")

if __name__ == "__main__":
    evaluate_model()
