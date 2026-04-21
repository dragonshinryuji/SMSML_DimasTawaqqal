import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import os

model = RandomForestClassifier(n_estimators=10, random_state=42)

X_dummy = pd.DataFrame({"age": [30, 40, 50], "balance": [1000, 2000, 3000], "duration": [100, 200, 300]})
y_dummy = pd.Series([0, 1, 0])
model.fit(X_dummy, y_dummy)

output_path = os.path.abspath("model_dummy")
mlflow.sklearn.save_model(model, output_path)
print(f"✅ Model dummy tersimpan di: {output_path}")
print(f"✅ Isi folder: {os.listdir(output_path)}")