import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

np.random.seed(42)
n = 3000

data = pd.DataFrame({
    "temp": np.random.uniform(20,40,n),
    "humidity": np.random.uniform(40,100,n),
    "cloud": np.random.uniform(0,100,n),
    "annual": np.random.uniform(500,3000,n),
    "janfeb": np.random.uniform(0,500,n),
    "marmay": np.random.uniform(0,800,n),
    "junsep": np.random.uniform(100,1500,n),
    "octdec": np.random.uniform(0,700,n),
    "avgjune": np.random.uniform(50,400,n),
    "sub": np.random.uniform(0,100,n)
})

# Flood logic (semi-realistic)
data["flood"] = (
    (data["junsep"] > 900) &
    (data["humidity"] > 75) &
    (data["cloud"] > 60)
).astype(int)

X = data.drop("flood", axis=1)
y = data["flood"]

# ✅ Create scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ✅ Train model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

model.fit(X_scaled, y)

# ✅ Save BOTH
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/flood_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("✅ Model + Scaler saved successfully!")
