# ---------------------------------------------------------
# NUTRICLASS: FOOD CLASSIFICATION USING NUTRITIONAL DATA
# ---------------------------------------------------------
# This script:
# - Fixes your weird CSV format
# - Cleans data (NaN, duplicates, wrong types)
# - Does EDA (summary, class distribution, plots)
# - Preprocesses (encoding, scaling)
# - Applies PCA (2D visualization)
# - Trains 7 models:
#     Logistic Regression, Decision Tree,
#     Random Forest, KNN, SVM, XGBoost, Gradient Boosting
# - Prints Accuracy, Precision, Recall, F1
# - Compares models with bar chart
# - Shows Confusion Matrix heatmap
# ---------------------------------------------------------

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import xgboost as xgb

# ---------------------------------------------------------
# STEP 1: LOAD AND FIX THE DATASET
# ---------------------------------------------------------
print("📌 Loading raw dataset...")

# Your file has one big text column with '\t' inside, so we read then split manually
raw = pd.read_csv("nutri.csv", header=None, names=["raw"])

# Split on literal "\t"
split_df = raw["raw"].str.split("\\t", expand=True)

# First row contains header names
split_df.columns = split_df.iloc[0]
df = split_df.drop(index=0).reset_index(drop=True)

# Drop columns whose name is None or "None"
df = df.loc[:, df.columns.notna()]
df.columns = df.columns.astype(str).str.strip()
none_cols = [c for c in df.columns if c.lower() == "none"]
df = df.drop(columns=none_cols)

print("✅ Dataset fixed and loaded!\n")

print("🔹 First 5 rows:")
print(df.head())

print("\n🔹 Dataset Info:")
print(df.info())

# ---------------------------------------------------------
# STEP 2: BASIC CLEANING & TYPE CONVERSION
# ---------------------------------------------------------
print("\n🧹 Cleaning & converting data types...")

numeric_cols = [
    "Calories", "Protein", "Fat", "Carbs", "Sugar", "Fiber",
    "Sodium", "Cholesterol", "Glycemic_Index", "Water_Content",
    "Serving_Size"
]

# Convert numeric columns from string to float
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert TRUE/FALSE strings to boolean
df["Is_Vegan"] = df["Is_Vegan"].map({"TRUE": True, "FALSE": False})
df["Is_Gluten_Free"] = df["Is_Gluten_Free"].map({"TRUE": True, "FALSE": False})

# Drop rows with missing important values
df = df.dropna(subset=numeric_cols + [
    "Meal_Type", "Preparation_Method", "Is_Vegan", "Is_Gluten_Free", "Food_Name"
])

# Remove duplicates
df = df.drop_duplicates()

print("After cleaning, shape:", df.shape)

print("\n🔹 Summary Statistics (numeric features):")
print(df[numeric_cols].describe())

# ---------------------------------------------------------
# STEP 3: EDA
# ---------------------------------------------------------
print("\n📊 Checking Missing Values:")
print(df.isnull().sum())

print("\n📊 Class Distribution (Food_Name):")
print(df["Food_Name"].value_counts().head(10))

plt.figure(figsize=(10, 5))
top_classes = df["Food_Name"].value_counts().head(10)
sns.barplot(x=top_classes.index, y=top_classes.values)
plt.xticks(rotation=45)
plt.title("Top 10 Food Classes (Food_Name)")
plt.xlabel("Food Name")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# STEP 4: PREPROCESSING & FEATURE ENGINEERING
# ---------------------------------------------------------
print("\n⚙️ Preprocessing & Feature Engineering...")

target_column = "Food_Name"
cat_cols = ["Meal_Type", "Preparation_Method", "Is_Vegan", "Is_Gluten_Free"]

# One-hot encode categorical variables
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Features and target
X = df_encoded.drop(columns=[target_column])
y = df[target_column]

# Encode target labels (Food_Name -> 0,1,2,...)
base_label_encoder = LabelEncoder()
y_encoded = base_label_encoder.fit_transform(y)
print("Number of original classes:", len(base_label_encoder.classes_))

# Ensure X is numeric and handle any leftover NaN
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------
# STEP 5: PCA (2D VISUALIZATION)
# ---------------------------------------------------------
print("\n🧪 Applying PCA for visualization (2 components)...")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["Food_Name"] = y.values

plt.figure(figsize=(8, 6))
top5 = y.value_counts().head(5).index
pca_sample = pca_df[pca_df["Food_Name"].isin(top5)]
sns.scatterplot(data=pca_sample, x="PC1", y="PC2", hue="Food_Name")
plt.title("PCA (Top 5 Food Classes)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# STEP 6: TRAIN-TEST SPLIT WITH CLASS BALANCING
# ---------------------------------------------------------
print("\n✂ Splitting into Train & Test with rare-class removal...")

y_series = pd.Series(y_encoded)
class_counts = y_series.value_counts()

# Keep only classes with at least 2 samples (required for stratify)
valid_classes = class_counts[class_counts >= 2].index
mask = y_series.isin(valid_classes)

X_scaled_filtered = X_scaled[mask.values]
y_filtered = y_series[mask].values

print("Total samples after removing rare classes:", X_scaled_filtered.shape[0])

# Re-encode filtered labels to 0..K-1 (continuous)
filtered_label_encoder = LabelEncoder()
y_encoded_filtered = filtered_label_encoder.fit_transform(y_filtered)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled_filtered,
    y_encoded_filtered,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded_filtered
)

print("Train shape:", X_train.shape)
print("Test  shape:", X_test.shape)
print("Unique classes after re-encoding:", np.unique(y_train))

# ---------------------------------------------------------
# STEP 7: TRAIN MULTIPLE MODELS
# ---------------------------------------------------------
print("\n🤖 Training models...\n")

results = {}

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "SVM": SVC(kernel="rbf", probability=True),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=120,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softmax",
        num_class=len(np.unique(y_train)),
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

for name, model in models.items():
    print(f"🔹 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f"   Accuracy: {acc:.4f}")
    print("   Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("-" * 60)

# ---------------------------------------------------------
# STEP 8: MODEL COMPARISON
# ---------------------------------------------------------
print("\n📊 Model Accuracy Comparison:")

for name, acc in results.items():
    print(f"{name:20s} : {acc:.4f}")

plt.figure(figsize=(10, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()))
plt.xticks(rotation=45)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.tight_layout()
plt.show()

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(f"\n🏆 Best Model: {best_model_name} with Accuracy = {results[best_model_name]:.4f}")

# ---------------------------------------------------------
# STEP 9: CONFUSION MATRIX FOR BEST MODEL
# ---------------------------------------------------------
print("\n🧩 Confusion Matrix of Best Model")

y_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_best)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, cmap="Blues", cbar=True)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print("\n🎉 PROJECT COMPLETED SUCCESSFULLY!")
