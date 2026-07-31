from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

matplotlib.use("Agg")

base_dir = Path(__file__).resolve().parent
data_path = base_dir / "startup_success_5000.csv"


df = pd.read_csv(data_path)


#data understanding
print("First 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

#data cleaning
df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

print(df.isnull().sum())

numeric_columns = df.select_dtypes(include=np.number).columns
categorical_columns = df.select_dtypes(include="object").columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

#removing unnecessary columns
df = df.drop("startup_name", axis=1)

print(df.head())

#Exploratory Data Analysis
#1. Startup Success Count
plt.figure(figsize=(6,4))

sns.countplot(x="startup_status", data=df)

plt.title("Startup Success Distribution")
plt.xlabel("Startup Status")
plt.ylabel("Number of Startups")

plt.show()


#2. Industry Distribution
plt.figure(figsize=(10,5))

sns.countplot(
    y="industry",
    data=df,
    order=df["industry"].value_counts().index
)

plt.title("Startup Distribution by Industry")
plt.show()

#3. Funding Distribution
plt.figure(figsize=(8,5))

sns.histplot(
    df["funding_amount_lakh_inr"],
    kde=True
)

plt.title("Funding Amount Distribution")
plt.xlabel("Funding Amount (Lakh INR)")

plt.show()

#4. Team Size Distribution
plt.figure(figsize=(8,5))

sns.histplot(
    df["team_size"],
    kde=True
)

plt.title("Team Size Distribution")

plt.show()

#5. Founder Experience vs Success
plt.figure(figsize=(8,5))

sns.boxplot(
    x="startup_status",
    y="founder_experience_years",
    data=df
)

plt.title("Founder Experience vs Startup Success")

plt.show()

#6. Funding Amount vs Success
plt.figure(figsize=(8,5))

sns.boxplot(
    x="startup_status",
    y="funding_amount_lakh_inr",
    data=df
)

plt.title("Funding Amount vs Startup Success")

plt.show()

#7. Competition Level vs Success
plt.figure(figsize=(8,5))

sns.countplot(
    x="competition_level",
    hue="startup_status",
    data=df
)

plt.title("Competition Level vs Startup Success")

plt.show()

#8. Correlation Heatmap
plt.figure(figsize=(12,8))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()


# Feature Engineering
#1. Funding Per Employee
df["funding_per_employee"] = (
    df["funding_amount_lakh_inr"] /
    (df["team_size"] + 1)
)
#2. Burn Ratio
df["burn_ratio"] = (
    df["burn_rate_lakh_inr"] /
    (df["funding_amount_lakh_inr"] + 1)
)
#3. Founder Experience Score
df["founder_experience_score"] = (
    df["founder_experience_years"] *
    df["number_of_founders"]
)
#4. Customer Strength
df["customer_strength"] = (
    df["active_customers"] *
    df["customer_retention_percent"] / 100
)
#Check new columns:
print(df.head())


# Separate Features and Target
X = df.drop("startup_status", axis=1)

y = df["startup_status"]

print(X.shape)
print(y.shape)


# Encoding and Scaling
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

categorical_features = X.select_dtypes(
    include=["object"]
).columns

numerical_features = X.select_dtypes(
    exclude=["object"]
).columns

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# Create and train multiple models
models = {
    "Logistic Regression": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    ),
    "Decision Tree": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", DecisionTreeClassifier(random_state=42)),
        ]
    ),
    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(random_state=42, n_estimators=200)),
        ]
    ),
    "XGBoost": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", XGBClassifier(random_state=42, n_estimators=200, eval_metric="logloss")),
        ]
    ),
}


def evaluate_model(model, model_name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"\n{model_name}")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    return [model_name, accuracy, precision, recall, f1, roc_auc]


results = [evaluate_model(model, name) for name, model in models.items()]

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
)
print(results_df)

plt.figure(figsize=(10, 6))
sns.barplot(x="Model", y="Accuracy", data=results_df)
plt.xticks(rotation=20)
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(base_dir / "model_accuracy_comparison.png")
plt.close()

best_model_name = results_df.sort_values("Accuracy", ascending=False).iloc[0]["Model"]
best_model = models[best_model_name]

# Confusion Matrix for the best model
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(base_dir / "confusion_matrix.png")
plt.close()

# Feature importance for the best model if it is a tree-based pipeline
if best_model_name in {"Random Forest", "Decision Tree", "XGBoost"}:
    model_step = best_model.named_steps["model"]
    preprocessor_step = best_model.named_steps["preprocessor"]
    feature_names = preprocessor_step.get_feature_names_out()

    if hasattr(model_step, "feature_importances_"):
        importance = model_step.feature_importances_
        feature_importance = pd.DataFrame({"Feature": feature_names, "Importance": importance})
        feature_importance = feature_importance.sort_values("Importance", ascending=False)

        plt.figure(figsize=(12, 8))
        sns.barplot(x="Importance", y="Feature", data=feature_importance.head(15))
        plt.title("Top 15 Important Features")
        plt.tight_layout()
        plt.savefig(base_dir / "feature_importance.png")
        plt.close()

# Save the best model
joblib.dump(best_model, base_dir / "startup_success_model.pkl")
print("Saved best model to startup_success_model.pkl")
