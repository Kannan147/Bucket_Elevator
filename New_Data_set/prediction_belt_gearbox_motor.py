# === ENHANCED VERSION WITH PROPER MERGE ON '@timestamp' ===

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib
import os
from datetime import datetime
import json

# === PATH SETUP ===
base_path = r'C:\Project\New_Data_set'
input_file = os.path.join(base_path, 'cleaned_data.csv')
output_json = os.path.join(base_path, 'belt_failure_prediction_output1.json')
bulk_output = os.path.join(base_path, 'belt_failure_bulk_upload.json')
scaler_file = os.path.join(base_path, 'failure_scaler.pkl')
model_file = os.path.join(base_path, 'failure_model.pkl')

# === LOAD DATA ===
df = pd.read_csv(input_file)
df['@timestamp'] = pd.to_datetime(df['@timestamp'])

# === SENSOR FILTERING ===
df_belt = df[df['sensorid'].str.lower().str.contains('ugt594')].rename(columns={"value": "value_elongation"})
df_gearbox = df[df['sensorid'].str.lower().str.contains('gearbox_v-rms')].rename(columns={"value": "value_vibration"})
df_motor = df[df['sensorid'].str.lower().str.contains('motor_temp')].rename(columns={"value": "value_temp"})

print(f"Belt rows: {len(df_belt)}")
print(f"Gearbox rows: {len(df_gearbox)}")
print(f"Motor rows: {len(df_motor)}")

# === PREPROCESSING FUNCTION ===
def preprocess(df_sensor, value_col, failure_threshold):
    df_sensor = df_sensor.copy()
    df_sensor['hour'] = df_sensor['@timestamp'].dt.hour
    df_sensor['minute'] = df_sensor['@timestamp'].dt.minute
    df_sensor['second'] = df_sensor['@timestamp'].dt.second
    df_sensor['time_since_start'] = (df_sensor['@timestamp'] - df_sensor['@timestamp'].min()).dt.total_seconds() / 3600.0
    df_sensor['failure_flag'] = (df_sensor[value_col] > failure_threshold).astype(int)

    failure_time = df_sensor[df_sensor['failure_flag'] == 1]['time_since_start']
    failure_time = failure_time.min() if not failure_time.empty else df_sensor['time_since_start'].max() + 0.1

    df_sensor['estimated_lifetime_hours'] = failure_time - df_sensor['time_since_start']
    return df_sensor

# === PREPROCESS EACH SENSOR ===
df_belt = preprocess(df_belt, 'value_elongation', 113)
df_gearbox = preprocess(df_gearbox, 'value_vibration', 50)
df_motor = preprocess(df_motor, 'value_temp', 90)

# === RENAME before merging to avoid name conflicts ===
df_belt = df_belt.rename(columns={'value': 'value_elongation', 'failure_flag': 'failure_flag_elongation'})
df_gearbox = df_gearbox.rename(columns={'value': 'value_vibration', 'failure_flag': 'failure_flag_vibration'})
df_motor = df_motor.rename(columns={'value': 'value_temp', 'failure_flag': 'failure_flag_temp'})

# === ALIGN ON TIMESTAMP USING merge_asof ===
df_belt = df_belt.sort_values('@timestamp')
df_gearbox = df_gearbox.sort_values('@timestamp')
df_motor = df_motor.sort_values('@timestamp')

# Merge gearbox with belt
df_merged = pd.merge_asof(df_belt, df_gearbox, on='@timestamp', direction='nearest', tolerance=pd.Timedelta(seconds=5))

# Merge motor with the result
df_merged = pd.merge_asof(df_merged, df_motor, on='@timestamp', direction='nearest', tolerance=pd.Timedelta(seconds=5))

# Drop rows where any merge failed (NaNs due to no nearby match)
df_combined = df_merged.dropna()
print(f"✅ Combined rows after merge: {len(df_combined)}")

# Drop rows where any merge failed (NaNs due to no nearby match)
df_combined = df_merged.dropna()
print(f"✅ Combined rows after merge: {len(df_combined)}")


# === TRAINING ===
features = ['value_elongation', 'value_vibration', 'value_temp', 'hour', 'minute', 'second', 'time_since_start']
X = df_combined[features]
y = df_combined['estimated_lifetime_hours']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train, y_train)

# === EVALUATION ===
y_pred = regressor.predict(X_test)
print(f"✅ MSE: {mean_squared_error(y_test, y_pred):.4f}")

# === SAVE ARTIFACTS ===
joblib.dump(scaler, scaler_file)
joblib.dump(regressor, model_file)
print(f"✅ Model saved to: {model_file}")
print(f"✅ Scaler saved to: {scaler_file}")

# === PREDICT FULL DATA ===
df_combined['failure_prob'] = regressor.predict(X_scaled)

# === JSON EXPORT FOR ELASTICSEARCH ===
records = []
for _, row in df_combined.iterrows():
    records.append({"index": {}})
    records.append({
        "@timestamp": row['@timestamp'].isoformat(),
        "value_elongation": row['value_elongation'],
        "failure_flag_elongation": row['failure_flag_elongation'],
        "value_temp": row['value_temp'],
        "failure_flag_temp": row['failure_flag_temp'],
        "value_vibration": row['value_vibration'],
        "failure_flag_vibration": row['failure_flag_vibration'],
        "hour": int(row['hour']),
        "minute": int(row['minute']),
        "second": int(row['second']),
        "time_since_start": round(row['time_since_start'], 4),
        "estimated_lifetime_hours": round(row['failure_prob'], 6)
    })

with open(output_json, 'w') as f:
    json.dump(records, f, indent=2)

with open(bulk_output, 'w') as f:
    for line in records:
        f.write(json.dumps(line) + '\n')

print(f"📄 JSON predictions saved to: {output_json}")
print(f"✅ ES bulk file created: {bulk_output}")
