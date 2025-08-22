# clean_json_file.py

import json

# Input and output file paths
input_path = "C:/Project/New_Data_set/belt_failure_prediction_output1.json"
output_path = "C:/Project/New_Data_set/clean_belt_predictions_fixed.json"

# Read the original file with bulk format
with open(input_path, "r") as infile:
    raw_data = json.load(infile)

# Filter only the actual data (skip index metadata)
valid_docs = [entry for entry in raw_data if "@timestamp" in entry]

# Write each JSON object on a new line (NDJSON)
with open(output_path, "w") as outfile:
    for doc in valid_docs:
        json.dump(doc, outfile)
        outfile.write("\n")

print(f"✅ Cleaned {len(valid_docs)} documents saved to {output_path}")
