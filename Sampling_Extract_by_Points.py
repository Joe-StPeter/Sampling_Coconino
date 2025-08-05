# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 16:27:58 2025

@author: joseph.stpeter
"""

import os
import geopandas as gpd
import numpy as np
import numba as nb
import rioxarray as rxr
from pathlib import Path
import raster_tools
from raster_tools import raster,Raster,general,focal
from shapely.geometry import Point,box
import random
import math

#%%# Spatial stats
@nb.jit(nopython=True, nogil=True)
def _get_l_morani(img,wm):
    '''
    calculates local Moran's I metric for a given array of values and weighted values. wm and img arrays must be the same size. 
    img=(2d numpy.array) of values e.g. [[1,2,3][4,5,6],[7,8,9]]
    wm=(2d numpy.array) of spatial weights e.g. queen [[1,1,1][1,0,1],[1,1,1]] or rook [[0,1,0][1,0,1],[0,1,0]]
    '''
    rws,clms=img.shape
    hr=int(rws/2)
    hc=int(clms/2)
    n=(rws*clms)
    s=0
    s2=0
    for r in range(rws):
        for c in range(clms):
            vl=img[r,c]
            s+=vl
            s2+=vl**2
    m=s/n
    v=(s2-((s**2)/n))/n
    i=img[hr,hc]
    s3=0
    for r in range(rws):
        for c in range(clms):
            vl=img[r,c]
            w=wm[r,c]
            s3+=w*(vl-m)
    
    # Add small epsilon to prevent division by zero
    if v == 0:
        v = 1e-10
        
    return (((i-m)/v)*s3)/wm.sum()

@nb.jit(nopython=True, nogil=True)
def _get_l_gearyc(img,wm):
    '''
    calculates local Geary C metric for a given array of values and weighted values. wm and img arrays must be the same size. 
    img=(2d numpy.array) of values e.g. [[1,2,3][4,5,6],[7,8,9]]
    wm=(2d numpy.array) of spatial weights e.g. queen [[1,1,1][1,0,1],[1,1,1]] or rook [[0,1,0][1,0,1],[0,1,0]]

    '''
    rws,clms=img.shape
    hr=int(rws/2)
    hc=int(clms/2)
    n=(rws*clms)
    s=0
    s2=0
    s3=0
    i=img[hr,hc]
    for r in range(rws):
        for c in range(clms):
            vl=img[r,c]
            w=wm[r,c]
            s+=vl
            s2+=vl**2
            s3+=w*((vl-i)**2)

    v=(s2-((s**2)/(n)))/(n-1)         
    return (1/v)*s3

@nb.jit(nopython=True, nogil=True)
def _get_lisa(X,moran,wm):
    ''' 
    Creates local spatial statistic metrics
    
    X = (numpy.array) 3d array of numeric values
    moran = (boolean) if True (default), will return local Moran's I statistic. If False will return local Geary's C statistic
    wm = (numpy.array) 2d array of weights e.g. queen [[1,1,1][1,0,1],[1,1,1]] or rook [[0,1,0][1,0,1],[0,1,0]]
    
    returns ndarray of values
    '''
    bnds,rws,clms=X.shape
    wrws,wclms=wm.shape
    hwrws=int(wrws/2)
    hwclms=int(wclms/2)
    out_arr=np.zeros((bnds,rws,clms))
    for b in range(bnds):
        for r in range(rws-hwrws):
            nr=r+hwrws
            for c in range(clms-hwclms):
                nc=c+hwclms
                img=X[b,r:r+wrws,c:c+wclms]
                if(moran): vl = _get_l_morani(img,wm)
                else: vl= _get_l_gearyc(img,wm)
                out_arr[b,nr,nc]=vl
    return out_arr
#%% local indicators of spatial association (LISA)
def get_lisa(rs,moran=True,wm=np.array([[1,1,1],[1,0,1],[1,1,1]])):
    ''' 
    Creates local spatial statistic raster surface
    
    rs = (Raster) raster object of values
    moran = (boolean) if True (default), will return local Moran's I statistic. If False will return local Geary's C statistic
    wm = (numpy.array) 2d array of weights e.g. queen [[1,1,1][1,0,1],[1,1,1]] or rook [[0,1,0][1,0,1],[0,1,0]]
    
    returns raster
    '''
    #use map overlap function to retrieve kernel cell values
    r,c=wm.shape
    hr=int(r/2)
    hc=int(c/2)
    darr = rs.data.map_overlap(
        _get_lisa,
        depth={0: 0, 1: hr, 2: hc},
        trim=True,
        boundary=0,
        dtype='f8',
        meta=np.array((),dtype='f8'),
        moran=moran,
        wm=wm,
    )
    out_rs=raster.data_to_raster(darr,mask=rs.mask,x=rs.x,y=rs.y,affine=rs.affine,crs=rs.crs)
    return out_rs 
#%% Regional Spatial Statistics
def get_risa(rs,moran=True,reg_ext=5,wm=np.array([[1,1,1],[1,0,1],[1,1,1]])):
    ''' 
    Creates Regional spatial statistic metrics for subregions within the raster based on the region extent of the analysis.
    Global spatial statistics are calculated for each subregion and applied to focal cell.
    
    rs = (Raster) raster object of values
    moran = (boolean) if True (default), will return Global Moran's I statistic. If False will return Global Geary's C statistic
    reg_ext= width of the region in pixels. A value of 1 will give the same result as LISA.
    wm = (numpy.array) 2d array of weights e.g. queen [[1,1,1][1,0,1],[1,1,1]] or rook [[0,1,0][1,0,1],[0,1,0]]
    
    returns a raster surface of Regional metrics for each cell within the defined region of the raster
    '''
    lrs=get_lisa(rs,moran,wm)
    if(moran):
        rrs= focal.focal(lrs,'mean',int(reg_ext/2))# circle with radius
    else:
        rrs= focal.focal(lrs,'sum',reg_ext,reg_ext)/(2*(reg_ext**2)*wm.sum())
    
    return rrs



#%% funtion to apply focal analysis
def apply_focal(data, window_size=38):
    # Apply focal analysis
    mean_rs = focal.focal(data.astype('f4'),'mean',window_size)
    std_rs = focal.focal(data.astype('f4'),'std', window_size)
    morani_rs = get_risa(data,reg_ext=(window_size*2), wm=np.array([[1,1,1],[1,0,1],[1,1,1]]))
    result = general.band_concat([mean_rs,std_rs,morani_rs])

    return result
#%% Basic Raster filepath list
def list_tif_files(folder_path):
    """Recursively find all .tif files in folder and subfolders"""
    tif_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.tif'):
                tif_files.append(os.path.join(root, file))
    return tif_files
#%% Systematic random sampling function
def systematic_random_sampling(shapefile_path, n_points=80000, random_seed=42):
    """
    Generate systematic random sampling points within shapefile boundary
    
    Parameters:
    -----------
    shapefile_path : str
        Path to the shapefile
    n_points : int
        Target number of points (default: 80000)
    random_seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    geopandas.GeoDataFrame
        GeoDataFrame containing the sample points
    """
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Read the shapefile
    print("Reading shapefile...")
    gdf = gpd.read_file(shapefile_path)
    
    # Get the total bounds of all polygons
    total_bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]
    
    # Calculate bounding box dimensions
    width = total_bounds[2] - total_bounds[0]
    height = total_bounds[3] - total_bounds[1]
    total_area = width * height
    
    print(f"Bounding box: {width:.2f} x {height:.2f} units")
    
    # Calculate grid spacing for systematic sampling
    # For n points in a rectangle: spacing = sqrt(area / n_points)
    base_spacing = math.sqrt(total_area / n_points)
    
    # Calculate number of points along each axis
    n_x = int(width / base_spacing) + 1
    n_y = int(height / base_spacing) + 1
    
    print(f"Grid dimensions: {n_x} x {n_y} = {n_x * n_y} potential points")
    
    # Add random offset to starting position (this makes it "systematic random")
    random_offset_x = random.uniform(0, base_spacing)
    random_offset_y = random.uniform(0, base_spacing)
    
    # Generate systematic grid with random start
    x_coords = np.linspace(
        total_bounds[0] + random_offset_x, 
        total_bounds[2], 
        n_x
    )
    y_coords = np.linspace(
        total_bounds[1] + random_offset_y, 
        total_bounds[3], 
        n_y
    )
    
    # Create all combinations of x,y coordinates
    xx, yy = np.meshgrid(x_coords, y_coords)
    points_x = xx.flatten()
    points_y = yy.flatten()
    
    print(f"Generated {len(points_x)} grid points")
    
    # Create Point geometries
    print("Creating point geometries...")
    points = [Point(x, y) for x, y in zip(points_x, points_y)]
    
    # Create GeoDataFrame with same CRS as input shapefile
    points_gdf = gpd.GeoDataFrame(
        {'point_id': range(len(points))}, 
        geometry=points, 
        crs=gdf.crs
    )
    
    # Filter points to only those within the shapefile polygons
    print("Filtering points within shapefile boundary...")
    
    # Use spatial join to find points within polygons
    points_within = gpd.sjoin(
        points_gdf, 
        gdf, 
        how='inner', 
        predicate='within'
    )
    
    # Remove duplicate columns from join
    points_within = points_within[['point_id', 'geometry']]
    
    print(f"Points within boundary: {len(points_within)}")
    
    # If we have more points than requested, randomly sample
    if len(points_within) > n_points:
        print(f"Randomly selecting {n_points} from {len(points_within)} points...")
        points_within = points_within.sample(n=n_points, random_state=random_seed)
        points_within = points_within.reset_index(drop=True)
        points_within['point_id'] = range(len(points_within))
    
    print(f"Final sample: {len(points_within)} points")
    
    return points_within

#%% Extent of study area, systematic random sample of ~80K points into dataframe
shapefile_path = r"N:\NCLFA_ActiveData\St. Peter\4FRI\Coconino_boundary\Coconino_dry_mixed_conifer_NAIP_boundary.shp"

# Systematic random sampling
sample_points = systematic_random_sampling(
    shapefile_path, 
    n_points=180000, 
    random_seed=42
)

#%% Extraction function
def extract_raster_values_at_points(points_gdf, raster_or_path, preserve_point_id=True):
    """
    Extract raster values at point locations for all bands
    
    Parameters:
    -----------
    points_gdf : geopandas.GeoDataFrame
        Points where to extract values
    raster_or_path : str or Raster object
        Path to raster file or Raster object
    preserve_point_id : bool
        Whether to preserve the point_id column from input
    
    Returns:
    --------
    geopandas.GeoDataFrame
        Points with extracted values for each band
    """
    
    if len(points_gdf) == 0:
        return points_gdf.copy()
    
    try:
        # Handle both file paths and Raster objects
        if isinstance(raster_or_path, str):
            # Load as rioxarray for easier value extraction
            raster = rxr.open_rasterio(raster_or_path, chunks={'x': 2048, 'y': 2048})
        elif hasattr(raster_or_path, '__class__') and 'Raster' in str(type(raster_or_path)):
            # It's a raster_tools Raster object
            print("    Working with raster_tools Raster object")
            
            # Try different ways to get the underlying data
            if hasattr(raster_or_path, 'xrs'):
                raster = raster_or_path.xrs
            elif hasattr(raster_or_path, '_rs'):
                raster = raster_or_path._rs
            elif hasattr(raster_or_path, 'data'):
                raster = raster_or_path.data
            else:
                # Convert to xarray using raster_tools methods
                print("    Converting Raster to xarray...")
                # Try to get the file path and load with rioxarray instead
                if hasattr(raster_or_path, 'filename') and raster_or_path.filename:
                    raster = rxr.open_rasterio(raster_or_path.filename, chunks={'x': 2048, 'y': 2048})
                else:
                    raise ValueError("Cannot access underlying xarray data from Raster object")
        else:
            # Assume it's already an xarray
            raster = raster_or_path
        
        print(f"    Raster type: {type(raster)}")
        print(f"    Raster shape: {raster.shape}")
        print(f"    Raster bands: {raster.sizes.get('band', 1) if hasattr(raster, 'sizes') else 'Unknown'}")
        print(f"    Raster CRS: {raster.rio.crs if hasattr(raster, 'rio') else 'Unknown'}")
        
        # Make a copy of points to avoid modifying original
        result_points = points_gdf.copy()
        
        # Ensure same CRS
        if result_points.crs != raster.rio.crs:
            print(f"    Reprojecting points from {result_points.crs} to {raster.rio.crs}")
            result_points = result_points.to_crs(raster.rio.crs)
        
        # Extract point coordinates
        x_coords = result_points.geometry.x.values
        y_coords = result_points.geometry.y.values
        
        print(f"    Extracting values for {len(x_coords)} points...")
        
        # Extract values for each band
        n_bands = raster.sizes.get('band', 1)
        print(f"    Processing {n_bands} bands...")
        
        for band_idx in range(n_bands):
            try:
                # Select the band (0-indexed)
                if n_bands > 1:
                    band_data = raster.isel(band=band_idx)
                else:
                    band_data = raster
                
                print(f"    Band {band_idx + 1} shape: {band_data.shape}")
                
                # Try different sampling approaches
                try:
                    # Method 1: Direct indexing with nearest neighbor
                    sampled_values = band_data.sel(
                        x=x_coords,
                        y=y_coords,
                        method='nearest'
                    ).values
                    
                except Exception:
                    # Method 2: Loop through points individually
                    print(f"    Falling back to individual point sampling for band {band_idx + 1}")
                    sampled_values = []
                    for x, y in zip(x_coords, y_coords):
                        try:
                            val = band_data.sel(x=x, y=y, method='nearest').values
                            # Ensure we get a scalar value
                            if hasattr(val, 'item'):
                                val = val.item()
                            elif isinstance(val, (list, tuple, np.ndarray)):
                                val = float(val[0]) if len(val) > 0 else np.nan
                            sampled_values.append(val)
                        except:
                            sampled_values.append(np.nan)
                    
                    sampled_values = np.array(sampled_values)
                
                # Ensure we have a 1D array of scalars
                if sampled_values.ndim > 1:
                    sampled_values = sampled_values.flatten()
                
                # Convert any remaining sequences to scalars
                clean_values = []
                for val in sampled_values:
                    if isinstance(val, (list, tuple, np.ndarray)) and len(val) > 0:
                        clean_values.append(float(val[0]))
                    elif hasattr(val, 'item'):
                        clean_values.append(val.item())
                    else:
                        clean_values.append(float(val) if not np.isnan(val) else np.nan)
                
                sampled_values = np.array(clean_values)
                
                # Ensure correct length
                if len(sampled_values) != len(result_points):
                    print(f"    ⚠️ Length mismatch for band {band_idx + 1}: got {len(sampled_values)}, expected {len(result_points)}")
                    sampled_values = np.full(len(result_points), np.nan)
                
                # Add to results with band suffix
                column_name = f'band_{band_idx + 1}' if n_bands > 1 else 'value'
                result_points[column_name] = sampled_values
                
                valid_count = np.sum(~np.isnan(sampled_values))
                print(f"    ✓ Extracted band {band_idx + 1}: {valid_count} valid values")
                
            except Exception as e:
                print(f"    ⚠️ Error extracting band {band_idx + 1}: {e}")
                import traceback
                print(f"    Full error: {traceback.format_exc()}")
                # Add NaN column if extraction fails
                column_name = f'band_{band_idx + 1}' if n_bands > 1 else 'value'
                result_points[column_name] = np.full(len(result_points), np.nan)
        
        # Clean up - remove any temporary columns that might have been added
        # Keep original columns plus the new band columns
        original_columns = list(points_gdf.columns)
        band_columns = [col for col in result_points.columns 
                       if (isinstance(col, str) and (col.startswith('band_') or col == 'value'))]
        
        final_columns = original_columns + band_columns
        result_points = result_points[final_columns]
        
        print(f"    Successfully extracted {len(band_columns)} bands")
        
        return result_points
        
    except Exception as e:
        print(f"    ❌ Extraction failed: {e}")
        return points_gdf.copy()

#%% Other Extraction Function
def extract_from_raster_tools_object(points_gdf, raster_tools_obj, preserve_point_id=True):
    """
    Extract values from a raster_tools Raster object (like your pred_vars)
    
    Parameters:
    -----------
    points_gdf : geopandas.GeoDataFrame
        Points where to extract values
    raster_tools_obj : raster_tools.Raster
        Your pred_vars object from apply_focal()
    preserve_point_id : bool
        Whether to preserve the point_id column from input
    
    Returns:
    --------
    geopandas.GeoDataFrame
        Points with extracted values for each band
    """
    
    if len(points_gdf) == 0:
        return points_gdf.copy()
    
    try:
        result_points = points_gdf.copy()
        
        print("    Working with raster_tools Raster object")
        print(f"    Raster object type: {type(raster_tools_obj)}")
        
        # Try to access the underlying xarray dataset
        xr_data = None
        
        # Try different attributes to get the xarray data
        for attr in ['xrs', '_xrs', 'data', '_data', 'ds', '_ds']:
            if hasattr(raster_tools_obj, attr):
                xr_data = getattr(raster_tools_obj, attr)
                print(f"    Found xarray data via .{attr}")
                break
        
        if xr_data is None:
            # Try to compute/load the data
            if hasattr(raster_tools_obj, 'compute'):
                print("    Computing raster data...")
                xr_data = raster_tools_obj.compute()
            else:
                raise ValueError("Cannot access underlying xarray data from Raster object")
        
        print(f"    XArray data type: {type(xr_data)}")
        print(f"    XArray shape: {xr_data.shape}")
        print(f"    XArray dims: {xr_data.dims}")
        
        # Get CRS information
        if hasattr(raster_tools_obj, 'crs'):
            raster_crs = raster_tools_obj.crs
        elif hasattr(xr_data, 'rio') and hasattr(xr_data.rio, 'crs'):
            raster_crs = xr_data.rio.crs
        else:
            print("    Warning: Could not determine CRS")
            raster_crs = result_points.crs
        
        print(f"    Raster CRS: {raster_crs}")
        
        # Reproject points if needed
        if result_points.crs != raster_crs:
            print(f"    Reprojecting points from {result_points.crs} to {raster_crs}")
            result_points = result_points.to_crs(raster_crs)
        
        # Extract coordinates
        x_coords = result_points.geometry.x.values
        y_coords = result_points.geometry.y.values
        
        print(f"    Extracting values for {len(x_coords)} points...")
        
        # Determine number of bands
        if 'band' in xr_data.dims:
            n_bands = xr_data.sizes['band']
        elif len(xr_data.shape) > 2:
            n_bands = xr_data.shape[0]  # Assume first dimension is bands
        else:
            n_bands = 1
        
        print(f"    Processing {n_bands} bands...")
        
        # Extract values for each band
        for band_idx in range(n_bands):
            try:
                # Select the band
                if n_bands > 1:
                    if 'band' in xr_data.dims:
                        band_data = xr_data.isel(band=band_idx)
                    else:
                        band_data = xr_data[band_idx]  # First dimension is bands
                else:
                    band_data = xr_data
                
                print(f"    Processing band {band_idx + 1}, shape: {band_data.shape}")
                
                # Sample at point locations - try different methods
                sampled_values = []
                
                for i, (x, y) in enumerate(zip(x_coords, y_coords)):
                    try:
                        # Method 1: Try sel with nearest
                        if hasattr(band_data, 'sel'):
                            val = band_data.sel(x=x, y=y, method='nearest')
                        else:
                            # Method 2: Try direct indexing
                            # This is more complex and depends on the coordinate system
                            raise NotImplementedError("Direct indexing not implemented")
                        
                        # Extract scalar value
                        if hasattr(val, 'values'):
                            val = val.values
                        if hasattr(val, 'item'):
                            val = val.item()
                        elif isinstance(val, (np.ndarray, list)) and len(val) > 0:
                            val = float(val.flat[0])
                        else:
                            val = float(val)
                        
                        sampled_values.append(val)
                        
                    except Exception as e:
                        print(f"    Warning: Failed to sample point {i}: {e}")
                        sampled_values.append(np.nan)
                
                sampled_values = np.array(sampled_values)
                
                # Add to results
                column_name = f'band_{band_idx + 1}' if n_bands > 1 else 'value'
                result_points[column_name] = sampled_values
                
                valid_count = np.sum(~np.isnan(sampled_values))
                print(f"    ✓ Band {band_idx + 1}: {valid_count}/{len(sampled_values)} valid values")
                
            except Exception as e:
                print(f"    ⚠️ Error extracting band {band_idx + 1}: {e}")
                # Add NaN column if extraction fails
                column_name = f'band_{band_idx + 1}' if n_bands > 1 else 'value'
                result_points[column_name] = np.full(len(result_points), np.nan)
        
        # Clean up columns
        original_columns = list(points_gdf.columns)
        band_columns = [col for col in result_points.columns 
                       if isinstance(col, str) and (col.startswith('band_') or col == 'value')]
        
        final_columns = original_columns + band_columns
        result_points = result_points[final_columns]
        
        print(f"    Successfully extracted {len(band_columns)} bands")
        return result_points
        
    except Exception as e:
        print(f"    ❌ Extraction from raster_tools object failed: {e}")
        import traceback
        print(f"    Full error: {traceback.format_exc()}")
        return points_gdf.copy()
#%% Save points to shapefile
outdir = r"N:\NCLFA_ActiveData\St. Peter\4FRI\Outputs"
filename = "sys_rand_smpl_96k.shp"
output_path = os.path.join(outdir,filename)
sample_points.to_file(output_path)
    
#%% Create list of NAIP images
input_dir = Path('D:\Coconino_NAIP_dry_conifer')
raster_files = list_tif_files(input_dir)

#%% For raster in raster list find all points that fall tile's extent
"""
Process all rasters and extract values at points

Returns:
--------
geopandas.GeoDataFrame
    Points with values from all overlapping rasters
"""
result_gdf = sample_points.copy()

# Track which points already have values
points_with_values = set()
processed_rasters = []
   
for i, raster_path in enumerate(raster_files):
        raster_name = os.path.basename(raster_path)
        print(f"\nProcessing {i+1}/{len(raster_files)}: {raster_name}")
               
        try:          
            # Make raster into predictor variable surface
            print("  Loading raster...")
            rs = Raster(raster_path).chunk((1, 2048, 2048))
            pred_vars = apply_focal(rs)
            print(f"  Predictor variables created for raster {raster_name}")
            
            # Find points in this raster's extent
            # Get raster bounds for finding intersecting points
            raster_bounds = rs.bounds  # Should return (left, bottom, right, top)
            # Create bounding box to find points
            bbox = box(raster_bounds[0], raster_bounds[1], raster_bounds[2], raster_bounds[3])
            bbox_gdf = gpd.GeoDataFrame([1], geometry=[bbox], crs=rs.crs)
        
            # Find points in raster extent
            if sample_points.crs != rs.crs:
                print(f"  Reprojecting points from {sample_points.crs} to {rs.crs}")
                points_reprojected = sample_points.to_crs(rs.crs)
            else:
                points_reprojected = sample_points
            
            points_in_raster = gpd.sjoin(points_reprojected, bbox_gdf, predicate='within')
            points_in_raster = points_in_raster.drop(columns=['index_right'], errors='ignore')
        
            print(f"  Found {len(points_in_raster)} points in raster extent")
            
            if len(points_in_raster) > 0:
                # Skip points that already have values
                if len(points_with_values) > 0:
                    # Filter out points that already have values
                    points_to_process = points_in_raster[
                        ~points_in_raster['point_id'].isin(points_with_values)
                    ]
                    skipped_count = len(points_in_raster) - len(points_to_process)
                    if skipped_count > 0:
                        print(f"  Skipping {skipped_count} points that already have values")
                else:
                    points_to_process = points_in_raster
                
                if len(points_to_process) > 0:
                    print(f"  Extracting values for {len(points_to_process)} points...")
                    
                    # Extract values at these points
                    points_with_extracted_values=raster_tools.zonal.extract_points_eager(points_to_process,pred_vars,'Metrics',axis=1).compute()
                    points_with_extracted_values=points_to_process.join(points_with_extracted_values)
                    print(f"  Extraction completed, got {len(points_with_extracted_values)} results")
                                        
                    # Check if point_id exists in either dataframe
                    if 'point_id' not in points_to_process.columns:
                        print("  ⚠️ Warning: 'point_id' not found in points_to_process")
                        # Try to use index as point_id
                        if points_to_process.index.name == 'point_id':
                            points_to_process = points_to_process.reset_index()
                        else:
                            print("  ❌ Cannot identify point IDs, skipping this raster")
                            continue
                    
                    if 'point_id' not in points_with_extracted_values.columns:
                        print("  ⚠️ Warning: 'point_id' not found in extracted results")
                        # The extraction might have lost the point_id column
                        # Try to match by index or add it back
                        if len(points_with_extracted_values) == len(points_to_process):
                            points_with_extracted_values['point_id'] = points_to_process['point_id'].values
                            print("  ✓ Added point_id column back to extracted results")
                        else:
                            print("  ❌ Cannot match extracted results to original points, skipping")
                            continue
                    
                    # Create column name for this raster
                    value_column_base = f'value_{raster_name.replace(".tif", "")}'
                    
                    # Find the actual column names from extraction (might have multiple bands/variables)
                    extracted_columns = [col for col in points_with_extracted_values.columns 
                                       if col not in points_to_process.columns]
                    
                    print(f"  Extracted columns: {extracted_columns}")
                                       
                    # Merge extracted values back to main dataframe
                    if len(extracted_columns) > 0:
                        # Create mapping based on point_id
                        for col in extracted_columns:
                            # Create mapping of point_id to extracted value
                            if 'point_id' in points_with_extracted_values.columns:
                                value_mapping = points_with_extracted_values.set_index('point_id')[col]
                                
                                # Add values to result dataframe
                                new_col_name = f"{value_column_base}_{col}" if len(extracted_columns) > 1 else value_column_base
                                result_gdf[new_col_name] = result_gdf['point_id'].map(value_mapping)
                                                                
                        # Update set of points that now have values
                        new_points_with_values = points_with_extracted_values['point_id'].values
                        points_with_values.update(new_points_with_values)
                        
                        print(f"  Added values for {len(new_points_with_values)} points")
                        print(f"  Total points with values so far: {len(points_with_values)}")
                        
                        processed_rasters.append(raster_name)
                    else:
                        print(f"  ⚠️ No values extracted from {raster_name}")
                    
                else:
                    print("  No new points to process (all already have values)")
            else:
                print("  No points found in raster extent")
            rs.close()
            pred_vars.close()
            del rs  # Explicitly delete
            del pred_vars        
        except Exception as e:
            print(f"  ❌ Error processing {raster_name}: {e}")
            # Print more detailed error info
            import traceback
            print(f"  Full error: {traceback.format_exc()}")

# Save results
print("\n=== PROCESSING SUMMARY ===")
print(f"Successfully processed rasters: {len(processed_rasters)}")
print(f"Failed rasters: {len(raster_files) - len(processed_rasters)}")
print(f"Points with extracted values: {len(points_with_values)}")

if len(processed_rasters) > 0:
    filename_extract = "extracted_pred_vals_96k.shp"
    out_path = os.path.join(outdir, filename_extract)
    result_gdf.to_file(out_path)
    print(f"Results saved to: {out_path}")
else:
    print("No rasters were successfully processed!")

print(f"Final summary: {len(points_with_values)} points have extracted values")



