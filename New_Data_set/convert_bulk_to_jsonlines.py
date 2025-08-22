# convert_bulk_to_jsonlines.py
import json

# Load the bulk-formatted JSON file
bulk_file_path = "C:/Project/New_Data_set/belt_failure_bulk_upload.json"
clean_json_path =  "C:/Project/New_Data_set/clean_belt_predictions_from_bulk1.json"

cleaned_docs = []

with open(bulk_file_path, 'r', encoding='utf-8') as infile:
    lines = infile.readlines()
    # Extract every second line which contains the actual document
    cleaned_docs = [json.loads(lines[i]) for i in range(1, len(lines), 2)]

# Save the cleaned documents as a standard JSON array
with open(clean_json_path, 'w', encoding='utf-8') as outfile:
    json.dump(cleaned_docs, outfile, indent=2)

clean_json_path
print(f"✅ Cleaned JSON saved to: {clean_json_path}")
print(f"Total documents cleaned: {len(cleaned_docs)}")  
