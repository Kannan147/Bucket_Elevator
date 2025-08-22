import pandas as pd
import numpy as np
from datetime import datetime

def clean_sensor_data(input_file=r'C:\Project\New Data set\all_combined.csv',
                      output_file=r'C:\Project\New Data set\cleaned_data.csv'):
    """
    Simple data cleaning for sensor data
    """
    print("Loading data...")
    df = pd.read_csv(input_file)
    print(f"Original data shape: {df.shape}")
    
    # 1. Fix column names
    df.columns = df.columns.str.replace('descritpion', 'description')
    df.columns = df.columns.str.strip()
    
    # 2. Parse timestamps and convert to ISO 8601
    print("Converting timestamps to ISO 8601 format...")
    df['@timestamp'] = pd.to_datetime(df['@timestamp'], utc=True, errors='coerce')
    # Optional: Convert to string format (if needed for saving or display)
    df['@timestamp'] = df['@timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    
    # 3. Remove duplicates
    print("Removing duplicates...")
    initial_count = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_count - len(df)
    print(f"Removed {duplicates_removed} duplicate records")
    
    # 4. Remove missing values
    print("Removing missing values...")
    initial_count = len(df)
    df = df.dropna()
    missing_removed = initial_count - len(df)
    print(f"Removed {missing_removed} records with missing values")
    
    # 5. Ensure value column is numeric
    print("Validating numeric values...")
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    df = df.dropna(subset=['value'])
    
    # 6. Remove outliers (simple method using IQR)
    print("Removing outliers...")
    initial_count = len(df)
    Q1 = df['value'].quantile(0.25)
    Q3 = df['value'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    df = df[(df['value'] >= lower_bound) & (df['value'] <= upper_bound)]
    outliers_removed = initial_count - len(df)
    print(f"Removed {outliers_removed} outlier records")
    
    # 7. Sort by timestamp
    df = df.sort_values('@timestamp').reset_index(drop=True)
    
    # 8. Save cleaned data
    df.to_csv(output_file, index=False)
    print(f"Cleaned data saved to: {output_file}")
    print(f"Final data shape: {df.shape}")
    
    return df

# Run the cleaning
if __name__ == "__main__":
    cleaned_data = clean_sensor_data()
    
    # Show sample of cleaned data
    print("\nSample of cleaned data:")
    print(cleaned_data.head())
    
    # Show basic stats
    print("\nBasic statistics:")
    print(cleaned_data['value'].describe())
