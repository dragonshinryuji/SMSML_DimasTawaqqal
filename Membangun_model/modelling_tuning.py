import os, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import mlflow, mlflow.sklearn, dagshub

dagshub.init(repo_owner='dragonshinryuji', repo_name='DagsHub_ML_Project', mlflow=True)


df = pd.read_csv("/home/thragg/Pictures/SMSML_DimasTawaqqal/Membangun_model/namadataset_preprocessing/bank-marketing_preprocessed.csv")
X = df.drop("y", axis=1)
y = df["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

param_grid = {"n_estimators": [50, 100], "max_depth": [5, 10, None]}
search = RandomizedSearchCV(RandomForestClassifier(random_state=42), param_grid, n_iter=4, cv=3, random_state=42, scoring="roc_auc")
search.fit(X_train, y_train)
model = search.best_estimator_

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

with mlflow.start_run(run_name="Advanced_Tuning"):
    mlflow.log_params(search.best_params_)
    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    })
    mlflow.sklearn.log_model(model, "model")
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4,3)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix"); plt.tight_layout()
    cm_path = "confusion_matrix.png"; plt.savefig(cm_path); plt.close()
    mlflow.log_artifact(cm_path)
    
    
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:10]
    plt.figure(figsize=(5,4)); plt.barh(range(10), imp[idx][::-1], color="teal")
    plt.yticks(range(10), [X.columns[i] for i in idx][::-1], fontsize=8)
    plt.title("Top 10 Features"); plt.tight_layout()
    fi_path = "feature_importance.png"; plt.savefig(fi_path); plt.close()
    mlflow.log_artifact(fi_path)
    
    print("Selesai! Cek: https://dagshub.com/dragonshinryuji/DagsHub_ML_Project.mlflow")