import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

os.makedirs("artifacts", exist_ok=True)

def load_uci_heart_data() -> pd.DataFrame:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
    ]
    df = pd.read_csv(url, names=columns, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)
    return df

def perform_eda(df: pd.DataFrame) -> None:
    print(f"Dataset Shape: {df.shape}")
    print("\nMissing Values per Column:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nTarget Class Distribution:\n", df["target"].value_counts(normalize=True).round(3))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    sns.countplot(data=df, x="target", palette="Set2", ax=axes[0, 0])
    axes[0, 0].set_title("Heart Disease Distribution (0 = Healthy, 1 = Disease)")
    
    sns.scatterplot(data=df, x="age", y="thalach", hue="target", palette="coolwarm", ax=axes[0, 1])
    axes[0, 1].set_title("Age vs. Max Heart Rate Achieved")
    
    sns.countplot(data=df, x="cp", hue="target", palette="Set1", ax=axes[1, 0])
    axes[1, 0].set_title("Heart Disease Frequency by Chest Pain Type")
    
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", cbar=False, ax=axes[1, 1], annot_kws={"size": 7})
    axes[1, 1].set_title("Feature Correlation Matrix")

    plt.tight_layout()
    plt.savefig("artifacts/eda_plots.png", dpi=300)
    plt.close()
    print("Saved EDA plots to artifacts/eda_plots.png")

def build_preprocessor():
    num_features = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
    cat_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first"))
    ])

    return ColumnTransformer([
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features)
    ])

def main():
    df = load_uci_heart_data()
    perform_eda(df)

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("\n--- 5-Fold Cross-Validation ROC-AUC ---")
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        print(f"{name:25s}: {scores.mean():.4f} (+/- {scores.std():.4f})")

    print("\n--- Running GridSearchCV for Hyperparameter Tuning ---")
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [4, 6, 8, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__class_weight": [None, "balanced"]
    }

    grid_search = GridSearchCV(
        rf_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="recall",
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    print("\n--- Hold-Out Test Set Performance ---")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
    axes[0].set_title("Confusion Matrix (Test Set)")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=axes[1])
    axes[1].set_title("ROC Curve (Test Set)")

    plt.tight_layout()
    plt.savefig("artifacts/model_evaluation.png", dpi=300)
    plt.close()

    model_path = "artifacts/heart_disease_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"\nSerialized production pipeline saved to {model_path}")

if __name__ == "__main__":
    main()