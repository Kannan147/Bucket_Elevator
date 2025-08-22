import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

# === PATH SETUP ===
base_path = r'C:\Project\New Data set'
input_file = os.path.join(base_path, 'cleaned_data.csv')
scaler_path = os.path.join(base_path, 'belt_failure_scaler.pkl')
model_path = os.path.join(base_path, 'belt_failure_model.pkl')
output_file = os.path.join(base_path, 'belt_failure_prediction_output.csv')

# === 1. Load Dataset ===
df = pd.read_csv(input_file)
df['@timestamp'] = pd.to_datetime(df['@timestamp'])

# === 2. Filter ultrasonic sensor (UGT594) ===
df_ultra = df[df['description'].str.lower().str.contains('ultrasonic')].copy()
if df_ultra.empty:
    print("❌ No ultrasonic sensor data found in 'description' column.")
    exit()

# === 3. Feature Engineering ===
df_ultra['hour'] = df_ultra['@timestamp'].dt.hour
df_ultra['minute'] = df_ultra['@timestamp'].dt.minute
df_ultra['second'] = df_ultra['@timestamp'].dt.second

# === 4. Create Failure Label (value > 113) ===
df_ultra['failure_flag'] = (df_ultra['value'] > 113).astype(int)

# === 5. Define Features and Labels ===
features = ['value', 'hour', 'minute', 'second']
X = df_ultra[features]
y = df_ultra['failure_flag']

# === 6. Scale and Split ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# === 7. Train Random Forest ===
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# === 8. Evaluate ===
y_pred = model.predict(X_test)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))

# === 9. Save Model and Scaler ===
joblib.dump(scaler, scaler_path)
joblib.dump(model, model_path)
print(f"✅ Model saved to: {model_path}")
print(f"✅ Scaler saved to: {scaler_path}")

# === 10. Simulate Failure (set all ultrasonic values to 120) ===
df_sim = df_ultra.copy()
df_sim['value'] = 120  # Simulate failure condition

# Recompute time features
df_sim['hour'] = df_sim['@timestamp'].dt.hour
df_sim['minute'] = df_sim['@timestamp'].dt.minute
df_sim['second'] = df_sim['@timestamp'].dt.second

X_new = df_sim[features]
X_scaled_new = scaler.transform(X_new)

# === 11. Predict on Simulated Data ===
df_sim['belt_failure_predicted'] = model.predict(X_scaled_new)

# === 12. Save Prediction Output ===
df_sim.to_csv(output_file, index=False)
print(f"📁 Predictions saved to: {output_file}")
