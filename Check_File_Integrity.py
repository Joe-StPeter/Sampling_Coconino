# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 12:36:03 2025

@author: joseph.stpeter
"""

import rasterio
from rasterio.errors import RasterioIOError

def check_file_integrity(file_path):
    try:
        with rasterio.open(file_path) as src:
            # Try to read the problematic area
            print(f"File: {file_path}")
            print(f"Shape: {src.shape}")
            print(f"Blocks: {src.block_shapes}")
            
            # Try reading the entire file
            data = src.read()
            print("✓ File reads successfully")
            return True
            
    except RasterioIOError as e:
        print(f"✗ File corrupted: {e}")
        return False
    except Exception as e:
        print(f"✗ Other error: {e}")
        return False