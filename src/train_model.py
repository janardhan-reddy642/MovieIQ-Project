
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "movies.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

def train_model():

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["budget", "revenue"])

    df = df[
        (df["budget"] > 0) &
        (df["revenue"] >= 0)
    ]

    df["success"] = (df["revenue"] > df["budget"]).astype(int)

    features = [
        "budget",
        "runtime",
        "vote_average",
        "vote_count",
        "popularity"
    ]

    available_features = [
        col for col in features if col in df.columns
    ]

    X = df[available_features]
    y = df["success"]

    if y.nunique() < 2:
        raise ValueError("Dataset must contain both success classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", GradientBoostingClassifier(
                random_state=42
            ))
        ])
    }

    results = []

    best_model = None
    best_score = -1
    best_name = None

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, zero_division=0)

        print("Accuracy:", accuracy)
        print("F1 Score:", f1)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "F1 Score": f1
        })

        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name

    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.pkl"
    )

    joblib.dump(
        available_features,
        MODEL_DIR / "feature_columns.pkl"
    )

    pd.DataFrame(results).to_csv(
        BASE_DIR / "reports" / "model_comparison.csv",
        index=False
    )

    print("\nBest Model:", best_name)
    print("Best F1 Score:", best_score)
    print("Model saved successfully!")

if __name__ == "__main__":
    train_model()
