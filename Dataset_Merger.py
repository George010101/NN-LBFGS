import pandas as pd
import numpy as np
import os
from google.colab import files
import matplotlib.pyplot as plt
import seaborn as sns

# Upload the data files
print("Please upload your data files...")
uploaded = files.upload()

file_list = list(uploaded.keys())
print(f"Uploaded files: {file_list}")

dfs = []

# Read each file by extension and tag its rows with the source file name
for filename in file_list:
    file_extension = filename.split('.')[-1].lower()

    try:
        if file_extension == 'csv':
            df = pd.read_csv(filename)
        elif file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(filename)
        elif file_extension == 'json':
            df = pd.read_json(filename)
        else:
            print(f"File type {file_extension} not supported for {filename}")
            continue

        df['source_file'] = filename

        print(f"Added {filename}, shape: {df.shape}")

        dfs.append(df)
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")

# Merge all loaded files and save the result
if dfs:
    combined_dataset = pd.concat(dfs, ignore_index=True)
    print(f"\nCombined dataset shape: {combined_dataset.shape}")

    combined_dataset.to_csv('CICIDS2017_ALL_Combined_With_Normal_Data.csv', index=False)
    print("Combined dataset saved as 'CICIDS2017_ALL_Combined_With_Normal_Data.csv'")
else:
    print("No datasets were successfully loaded. Please check your files.")