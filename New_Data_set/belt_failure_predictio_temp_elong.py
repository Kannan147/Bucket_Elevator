import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import json
import os
from datetime import timedelta

# === PATH SETUP ===
base_path = r'C:\Project\New_Data_set'
input_file = os.path.join(base_path, 'cleaned_data.csv')
scaler_path = os.path.join(base_path, 'belt_failure_scaler.pkl')
model_path = os.path.join(base_path, 'belt_failure_model.pkl')
json_output_file = os.path.join(base_path, 'belt_failure_prediction_output1.json')  # Changed to JSON

# === 1. Load Dataset ===
try:
    chunks = pd.read_csv(input_file, chunksize=100000)
    df_list = []
    for chunk in chunks:
        chunk['@timestamp'] = pd.to_datetime(chunk['@timestamp'], errors='coerce')
        if chunk['@timestamp'].isnull().all():
            print("❌ No valid timestamps found in chunk.")
            continue
        df_list.append(chunk)
    df = pd.concat(df_list, ignore_index=True)
    if df.empty:
        print("❌ No data loaded from CSV.")
        exit()
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit()

# === 2. Filter Relevant Sensors ===
try:
    df_ultra = df[df['description'].str.lower().str.contains('ultrasonic_sensor')].copy()
    df_temp = df[df['description'].str.lower().str.contains('rtd')].copy()
    if df_ultra.empty or df_temp.empty:
        print("❌ No ultrasonic or temperature sensor data found in 'description' column.")
        exit()
except Exception as e:
    print(f"❌ Error filtering sensors: {e}")
    exit()

# === 3. Feature Engineering ===
# Sort by timestamp for time-based analysis
df_ultra = df_ultra.sort_values('@timestamp')
df_temp = df_temp.sort_values('@timestamp')

# Belt Elongation: Check <310 for 5 minutes continuously
window_5min = 5 * 60  # 5 minutes in seconds
df_ultra['time_diff'] = df_ultra['@timestamp'].diff().dt.total_seconds().fillna(0)
df_ultra['cum_time_below_310'] = (df_ultra['value'] < 310).astype(int) * df_ultra['time_diff']
df_ultra['cum_time_below_310'] = df_ultra['cum_time_below_310'].cumsum()
df_ultra['failure_flag_elongation'] = (df_ultra['cum_time_below_310'] >= window_5min).astype(int)

# Temperature: Check >100°C for 60 seconds continuously
window_60sec = 60  # 60 seconds
df_temp['time_diff'] = df_temp['@timestamp'].diff().dt.total_seconds().fillna(0)
df_temp['cum_time_above_100'] = (df_temp['value'] > 100).astype(int) * df_temp['time_diff']
df_temp['cum_time_above_100'] = df_temp['cum_time_above_100'].cumsum()
df_temp['failure_flag_temp'] = (df_temp['cum_time_above_100'] >= window_60sec).astype(int)

# Merge data on timestamp
df_merged = pd.merge_asof(df_ultra[['@timestamp', 'value', 'failure_flag_elongation', 'cum_time_below_310']],
                         df_temp[['@timestamp', 'value', 'failure_flag_temp', 'cum_time_above_100']],
                         on='@timestamp', direction='nearest', tolerance=timedelta(seconds=5))

# Handle missing values and add time features
df_merged = df_merged.dropna().sort_values('@timestamp')
df_merged['hour'] = df_merged['@timestamp'].dt.hour
df_merged['minute'] = df_merged['@timestamp'].dt.minute
df_merged['second'] = df_merged['@timestamp'].dt.second
df_merged.drop_duplicates(subset=['@timestamp'], inplace=True)

# Combined failure flag
df_merged['failure_flag'] = (df_merged['failure_flag_elongation'] | df_merged['failure_flag_temp']).astype(int)

# Rename columns for clarity (value_x, value_y for merge compatibility)
df_merged.rename(columns={'value_x': 'value_elongation', 'value_y': 'value_temp'}, inplace=True)

# === 4. Define Features and Labels ===
features = ['value_elongation', 'cum_time_below_310', 'value_temp', 'cum_time_above_100', 'hour', 'minute', 'second']
X = df_merged[features]
y = df_merged['failure_flag']

# === 5. Scale and Split ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# === 6. Train Random Forest ===
model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42)
model.fit(X_train, y_train)

# === 7. Evaluate ===
y_pred = model.predict(X_test)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))

# === 8. Save Model and Scaler ===
joblib.dump(scaler, scaler_path)
joblib.dump(model, model_path)
print(f"✅ Model saved to: {model_path}")
print(f"✅ Scaler saved to: {scaler_path}")

# === 9. Predict Lifetime Estimation ===

# Define domain-based expected lifetimes in hours
EXPECTED_LIFESPAN_BELT = 35000  # e.g., 4 years of use ≈ 35,000 hours
EXPECTED_LIFESPAN_MOTOR = 50000  # e.g., 5.7 years
EXPECTED_LIFESPAN_GEARBOX = 45000  # e.g., 5 years

# Calculate failure probability
df_merged['failure_prob'] = model.predict_proba(X_scaled)[:, 1]  # Probability of failure
df_merged['time_since_start'] = (df_merged['@timestamp'] - df_merged['@timestamp'].min()).dt.total_seconds() / 3600  # Hours

# Estimate remaining lifetime based on actual usage
df_merged['estimated_lifetime_hours_belt'] = EXPECTED_LIFESPAN_BELT - df_merged['time_since_start']
df_merged['estimated_lifetime_hours_motor'] = EXPECTED_LIFESPAN_MOTOR - df_merged['time_since_start']
df_merged['estimated_lifetime_hours_gearbox'] = EXPECTED_LIFESPAN_GEARBOX - df_merged['time_since_start']

# Clip to avoid negative values
df_merged['estimated_lifetime_hours_belt'] = df_merged['estimated_lifetime_hours_belt'].clip(lower=0)
df_merged['estimated_lifetime_hours_motor'] = df_merged['estimated_lifetime_hours_motor'].clip(lower=0)
df_merged['estimated_lifetime_hours_gearbox'] = df_merged['estimated_lifetime_hours_gearbox'].clip(lower=0)

# === 10. Save Prediction Output as JSON ===
try:
    df_merged.to_json(json_output_file, orient='records', date_format='iso')
    print(f"📄 JSON predictions saved to: {json_output_file}")
except Exception as e:
    print(f"❌ Error saving JSON output: {e}")
    exit()

# === 11. Optional: Logstash Integration Note ===
print("# Next: Configure Logstash to ingest 'belt_failure_prediction_output1.json' into 'belt_failure_predictions' index")

#import json
import os

# Define file paths (update this if your directory is different)
json_output_path = r"C:\Project\New_Data_set\belt_failure_prediction_output1.json"
bulk_output_path = r"C:\Project\New_Data_set\belt_failure_bulk_upload.json"

# Load JSON prediction output
with open(json_output_path, "r") as f:
    data = json.load(f)

# Convert to Elasticsearch bulk format
with open(bulk_output_path, "w") as f:
    for doc in data:
        f.write('{"index":{}}\n')
        f.write(json.dumps(doc) + '\n')

print(f"✅ ES bulk file created: {bulk_output_path}")
