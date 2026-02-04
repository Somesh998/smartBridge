import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# -----------------------------
# Create Synthetic Flood Dataset
# -----------------------------

np.random.seed(42)
n_samples = 2000

rainfall = np.random.uniform(0, 500, n_samples)       # mm
river_level = np.random.uniform(0, 25, n_samples)     # meters
soil_moisture = np.random.uniform(0, 100, n_samples)  # %
temperature = np.random.uniform(10, 40, n_samples)    # °C

# Flood logic (realistic pattern)
flood = (
    (rainfall > 250) &
    (river_level > 12) &
    (soil_moisture > 60)
).astype(int)

# Create dataframe
data = pd.DataFrame({
    "rainfall": rainfall,
    "river_level": river_level,
    "soil_moisture": soil_moisture,
    "temperature": temperature,
    "flood": flood
})

X = data.drop("flood", axis=1)
y = data["flood"]

# -----------------------------
# Train Model (Industry Favorite)
# -----------------------------

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X, y)

# -----------------------------
# Save Model
# -----------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/flood_model.pkl")

print("✅ flood_model.pkl created successfully!")
