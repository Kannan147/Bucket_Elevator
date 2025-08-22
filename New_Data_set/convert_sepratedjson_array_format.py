import json

# Use raw strings or forward slashes to avoid unicode errors
input_file = r"C:\Project\New_Data_set\clean_belt_predictions_from_bulk.json"
output_file = r"C:\Project\New_Data_set\clean_belt_predictions_array.json"

json_objects = []

with open(input_file, "r") as infile:
    lines = infile.readlines()

for i in range(0, len(lines), 2):  # every 2nd line is the data
    if i+1 < len(lines):
        json_line = lines[i+1].strip()
        if json_line:  # skip blank lines
            try:
                obj = json.loads(json_line)
                json_objects.append(obj)
            except json.JSONDecodeError as e:
                print(f"❌ Skipping invalid JSON on line {i+2}: {e}")

# Write the cleaned list as a valid JSON array
with open(output_file, "w") as outfile:
    json.dump(json_objects, outfile, indent=2)

print(f"✅ Converted JSON array saved to: {output_file}")
print(f"Total JSON objects converted: {len(json_objects)}")
print("Conversion complete.")   