# -*- coding: utf-8 -*-
"""
Created on Mon Jul 21 12:46:00 2025

@author: joseph.stpeter
"""
import pandas as pd
import os 
import shutil

table = r'C:\Users\joseph.stpeter\Documents\Data\4FRI\Coconino\Output\NAIP_files_Dry_conifer2.csv'

# Load the CSV file
df = pd.read_csv(table)

name_column = "Name"  
output_folder = r"D:\Coconino_NAIP_dry_conifer" 
source_folder = r"D:\Coconino_NAIP"

# Loop through base names and copy .tif files
for idx, row in df.iterrows():
    base_name = str(row[name_column]).strip()

    # Construct the full path to the .tif
    tif_filename = base_name + ".tif"
    src_path = os.path.join(source_folder, tif_filename)

    # Skip if the file doesn't exist
    if not os.path.isfile(src_path):
        print(f"File not found: {src_path}")
        continue

    # Create destination path and avoid overwriting
    dst_path = os.path.join(output_folder, tif_filename)
    counter = 1
    while os.path.exists(dst_path):
        dst_path = os.path.join(output_folder, f"{base_name}_{counter}.tif")
        counter += 1

    # Copy the file
    try:
        shutil.copy2(src_path, dst_path)
        print(f"Copied: {src_path} → {dst_path}")
    except Exception as e:
        print(f"Failed to copy {src_path}: {e}")