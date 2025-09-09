import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import SMOTE
import xgboost as xgb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("IBM-HR-Analytics-Employee-Attrition-and-Performance.csv")   # IBM HR Analytics Dataset
print("Columns:", df.columns)

target_col = "Attrition"
if df[target_col].dtype == "object":
    df[target_col] = df[target_col].map({"Yes": 1, "No": 0})

# Drop Employee ID if present
id_cols = [col for col in df.columns if "id" in col.lower()]
if id_cols:
    df = df.drop(columns=id_cols)

# Encode categoricals
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

X = df.drop(columns=[target_col])
y = df[target_col]

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_scaled, y)
print("After SMOTE:", np.bincount(y_res))

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# -----------------------------
# 2. Data Visualizations
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x=target_col, data=df, palette="Set2")
plt.title("Attrition Distribution")
plt.show()

plt.figure(figsize=(5, 5))
df[target_col].value_counts().plot.pie(
    autopct="%1.1f%%", labels=["No Attrition", "Attrition"], colors=["#66c2a5", "#fc8d62"]
)
plt.ylabel("")
plt.title("Attrition Pie Chart")
plt.show()

numeric_cols = df.select_dtypes(include=np.number).columns.drop(target_col)
for col in numeric_cols[:5]:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=target_col, y=col, data=df, palette="Set3")
    plt.title(f"Boxplot of {col} by Attrition")
    plt.show()

plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# 3. Define Models + GridSearch
# -----------------------------
param_grids = {
    "KNN": {"n_neighbors": [5, 7, 9]},
    "Logistic Regression": {"C": [0.1, 1, 10]},
    "Random Forest": {"n_estimators": [300, 600], "max_depth": [5, 10, None]},
    "Gradient Boosting": {"n_estimators": [200, 500], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
    "XGBoost": {"n_estimators": [200, 500], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
}

base_models = {
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=300, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": xgb.XGBClassifier(eval_metric="logloss", use_label_encoder=False, random_state=42),
}

results = {}
tuned_models = {}

for name, model in base_models.items():
    grid = GridSearchCV(model, param_grids[name], scoring="accuracy", cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    tuned_models[name] = grid.best_estimator_

    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, grid.predict_proba(X_test)[:, 1])

    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC-AUC": roc}
    print(f"\n🔹 {name} (Best Params: {grid.best_params_})")
    print(results[name])

    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.show()

# -----------------------------
# 4. Neural Network
# -----------------------------
nn = Sequential([
    Dense(128, input_dim=X_train.shape[1], activation="relu"),
    Dropout(0.4),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])
nn.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

history = nn.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32, verbose=1)

loss, acc = nn.evaluate(X_test, y_test, verbose=0)
print("\n🔹 Neural Network Accuracy:", acc)

results["Neural Network"] = {"Accuracy": acc}

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("NN Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("NN Loss")
plt.legend()
plt.show()

# -----------------------------
# 5. Best Model Selection
# -----------------------------
best_model_name = max(results, key=lambda k: results[k]["Accuracy"])
print(f"\n✅ Best model: {best_model_name} with Accuracy = {results[best_model_name]['Accuracy']:.2f}")

best_model = tuned_models.get(best_model_name, nn)

metrics_df = pd.DataFrame(results).T
plt.figure(figsize=(8, 5))
sns.barplot(x=metrics_df.index, y="Accuracy", data=metrics_df, palette="mako")
plt.xticks(rotation=45)
plt.ylim(0, 1)
plt.title("Model Comparison - Accuracy")
plt.ylabel("Accuracy")
plt.show()

# -----------------------------
# 6. Gradio Interface
# -----------------------------
feature_names = X.columns.tolist()

def predict_attrition(*inputs):
    input_array = np.array(inputs).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    if best_model_name == "Neural Network":
        prob = nn.predict(input_scaled, verbose=0)[0][0]
    else:
        prob = best_model.predict_proba(input_scaled)[0][1]

    pred = "ATTRITION" if prob >= 0.5 else "NO ATTRITION"
    return f"{pred} (Probability: {prob:.2%})"

gr_inputs = [gr.Number(label=col) for col in feature_names]
gr_output = gr.Textbox(label="Prediction Result")

interface = gr.Interface(
    fn=predict_attrition,
    inputs=gr_inputs,
    outputs=gr_output,
    title="Employee Attrition Prediction App",
    description=f"Final prediction using the best model ({best_model_name})."
)

interface.launch(share=True)
