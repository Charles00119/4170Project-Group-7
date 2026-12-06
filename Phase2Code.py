import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Shape", df.shape)
print(df.dtypes)
print("Churn counts")
print(df["Churn"].value_counts())
print("Churn percentage", round((df["Churn"] == "Yes").mean() * 100, 2))
print("Blank TotalCharges", (df["TotalCharges"] == " ").sum())
print("Duplicate rows", df.duplicated().sum())

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df = df.drop(columns=["customerID"])
df = df.replace({"No internet service": "No", "No phone service": "No"})
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

yes_no_columns = ["Partner", "Dependents", "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                  "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling"]
for c in yes_no_columns:
    df[c] = df[c].map({"Yes": 1, "No": 0})
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
df = pd.get_dummies(df, columns=["InternetService", "Contract", "PaymentMethod"], dtype=int)

X = df.drop(columns=["Churn"])
y = df["Churn"]
print("Feature columns", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Train", X_train.shape, "Test", X_test.shape)

numeric_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler().fit(X_train[numeric_columns])        # learn mean and std from training data only
X_train[numeric_columns] = scaler.transform(X_train[numeric_columns])
X_test[numeric_columns] = scaler.transform(X_test[numeric_columns])

feature_names = list(X_train.columns)
categorical_index = [i for i, c in enumerate(feature_names) if c not in numeric_columns]
X_train = X_train.to_numpy()
X_test = X_test.to_numpy()

ratio = (y_train == 0).sum() / (y_train == 1).sum()
print("Non-churn to churn ratio in training set", round(ratio, 2))

# ---------- Stage 3: tuning and evaluation helper ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
best_models = {}

def run(model_name, method, pipe, grid):
    start = time.time()
    search = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    train_time = time.time() - start

    start = time.time()
    pred = search.predict(X_test)
    predict_time = time.time() - start
    prob = search.predict_proba(X_test)[:, 1]

    name = model_name + " / " + method
    print(name)
    print("  best params", search.best_params_)
    print("  CV F1", round(search.best_score_, 4))
    print("  confusion matrix", confusion_matrix(y_test, pred).tolist())
    results.append({"Model": model_name, "Method": method,
                    "CV F1": search.best_score_,
                    "Accuracy": accuracy_score(y_test, pred),
                    "Precision": precision_score(y_test, pred),
                    "Recall": recall_score(y_test, pred),
                    "F1": f1_score(y_test, pred),
                    "ROC-AUC": roc_auc_score(y_test, prob),
                    "Train time (s)": train_time,
                    "Predict time (s)": predict_time})
    best_models[name] = search.best_estimator_

smote = SMOTENC(categorical_features=categorical_index, random_state=42)   # inside a pipeline: training folds only

grid = {"logisticregression__C": [0.01, 0.1, 1, 10]}
run("Logistic Regression", "No adjustment", make_pipeline(LogisticRegression(max_iter=1000, random_state=42)), grid)
run("Logistic Regression", "Class weights", make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)), grid)
run("Logistic Regression", "SMOTE-NC", make_pipeline(smote, LogisticRegression(max_iter=1000, random_state=42)), grid)

grid = {"decisiontreeclassifier__max_depth": [3, 5, 10],
        "decisiontreeclassifier__min_samples_leaf": [1, 10, 50]}
run("Decision Tree", "No adjustment", make_pipeline(DecisionTreeClassifier(random_state=42)), grid)
run("Decision Tree", "Class weights", make_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=42)), grid)
run("Decision Tree", "SMOTE-NC", make_pipeline(smote, DecisionTreeClassifier(random_state=42)), grid)

grid = {"randomforestclassifier__n_estimators": [100, 200],
        "randomforestclassifier__max_depth": [5, 10, None],
        "randomforestclassifier__min_samples_leaf": [1, 10]}
run("Random Forest", "No adjustment", make_pipeline(RandomForestClassifier(random_state=42)), grid)
run("Random Forest", "Class weights", make_pipeline(RandomForestClassifier(class_weight="balanced", random_state=42)), grid)
run("Random Forest", "SMOTE-NC", make_pipeline(smote, RandomForestClassifier(random_state=42)), grid)

grid = {"xgbclassifier__n_estimators": [100, 200],
        "xgbclassifier__max_depth": [3, 5],
        "xgbclassifier__learning_rate": [0.05, 0.1]}
run("XGBoost", "No adjustment", make_pipeline(XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42)), grid)
run("XGBoost", "Class weights", make_pipeline(XGBClassifier(objective="binary:logistic", eval_metric="logloss", scale_pos_weight=ratio, random_state=42)), grid)
run("XGBoost", "SMOTE-NC", make_pipeline(smote, XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42)), grid)

results = pd.DataFrame(results)
print(results.round(4).to_string())
results.to_csv("results.csv", index=False)

table = results.pivot(index="Model", columns="Method", values="F1")[["No adjustment", "Class weights", "SMOTE-NC"]]
table.plot(kind="bar", figsize=(9, 5))
plt.ylabel("Test F1 (churn class)")
plt.title("Test F1 by model and imbalance method")
plt.xticks(rotation=0)
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
plt.tight_layout()
plt.savefig("f1_comparison.png")
plt.close()

best_row = results.loc[results["CV F1"].idxmax()]
best_name = best_row["Model"] + " / " + best_row["Method"]
best = best_models[best_name]
print("Selected model (highest CV F1):", best_name)
print(best_row)

pred = best.predict(X_test)
print(classification_report(y_test, pred))
cm = confusion_matrix(y_test, pred)
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xticks([0, 1], ["Predicted No", "Predicted Yes"])
plt.yticks([0, 1], ["Actual No", "Actual Yes"])
plt.title("Confusion matrix: " + best_name)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

final_model = best.steps[-1][1]
if hasattr(final_model, "feature_importances_"):
    importance = final_model.feature_importances_
else:
    importance = final_model.coef_[0]
importance = pd.Series(importance, index=feature_names).sort_values()
print(importance.round(4))
importance.plot(kind="barh", figsize=(8, 8))
plt.title("Feature importance: " + best_name)
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

joblib.dump({"scaler": scaler, "model": best, "feature_names": feature_names}, "churn_model.joblib")

new_customer = X_test[0].reshape(1, -1)
print("New customer churn probability", round(best.predict_proba(new_customer)[0, 1], 3))
print("New customer prediction", "Yes" if best.predict(new_customer)[0] == 1 else "No")
