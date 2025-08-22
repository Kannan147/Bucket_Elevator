import pandas as pd

df = pd.read_csv(r'C:\Project\New_Data_set\cleaned_data.csv')
print("Unique Sensor IDs:")
print(df['sensorid'].dropna().unique())
