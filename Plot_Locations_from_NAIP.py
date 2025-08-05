# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 13:29:27 2025

@author: joseph.stpeter
"""
#%% Import packages
import os
import numpy as np
import geopandas as gpd
import pandas as pd
import raster_tools
from raster_tools import raster,Raster,general,clipping,focal
import shapely
from shapely import geometry
import stackstac
import numba as nb
import rasterio
from rasterio.merge import merge
from pathlib import Path
import xarray as xr

from dask.diagnostics import ProgressBar
ProgressBar().register()
#%% get rasters function
def get_rasters(directory,chunk_size=(1,512,512)):
    """Finds all tif files in a directory using os.walk."""
    rs_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(".tif"):
                rs=Raster(os.path.join(root, file)).chunk(chunk_size)
                rs_files.append(rs.xdata)
    return rs_files

#%% Basic Raster filepath list
def list_tif_files(folder_path):
    """Recursively find all .tif files in folder and subfolders"""
    tif_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.tif'):
                tif_files.append(os.path.join(root, file))
    return tif_files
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



#%% Create list of NAIP images
input_dir = Path('D:\Coconino_NAIP_dry_conifer')
#raster_files = get_rasters(input_dir)
raster_files = list_tif_files(input_dir)

#single tile to use for testing
path = Raster(raster_files[0])
rs=Raster(path).chunk((1,1024,1024))

#%% Mosaic or merge NAIP images
#x_lst=get_rasters(input_dir)
#ds=xr.combine_by_coords(data_objects=raster_files,combine_attrs='drop_conflicts') # doesn't handle overlapping tiffs
#ds = rioxarray.merge.merge_arrays(raster_files, method='first') # Didn't resolve in over two days
#ras_ds=Raster(ds.raster)
#ras_ds.xdata


#%% Create predictor surfaces from NAIP Imagery
# 38x38 window of mean, standard deviation, GLCM of each band
#mean_rs = focal.focal(ras_ds.astype('f4'),'mean',38)
#std_rs = focal.focal(ras_ds.astype('f4'),'std', 38)
#morani_rs = get_risa(ras_ds,reg_ext=76, wm=np.array([[1,1,1],[1,0,1],[1,1,1]]))

#%% funtion to apply focal analysis
def apply_focal(data, window_size=38):
    # Apply focal analysis
    mean_rs = focal.focal(data.astype('f4'),'mean',window_size)
    std_rs = focal.focal(data.astype('f4'),'std', window_size)
    morani_rs = get_risa(data,reg_ext=(window_size*2), wm=np.array([[1,1,1],[1,0,1],[1,1,1]]))
    result = general.band_concat([mean_rs,std_rs,morani_rs])

    return result



#%% funtion to cut edges to avoid edge effects
def apply_focal_with_edge_masking(data, window_size=38):
    # Apply focal analysis
    result = apply_focal(data, window_size)  
    
    # Mask edge pixels that didn't have complete neighborhoods
    edge_width = window_size // 2
    mask = np.ones_like(result, dtype=bool)
    print("Finished creating mask")
    # Set edges to False (invalid)
    mask[:edge_width, :] = False  # top
    mask[-edge_width:, :] = False  # bottom
    mask[:, :edge_width] = False  # left
    mask[:, -edge_width:] = False  # right
    
    # Apply mask
    result = np.where(mask, result, np.nan)
    print("Finished applying mask")
    return result


#%% Iterate through raster list, process, concatenate, and save 
count=102
length=len(raster_files)
outdir = r"C:\Users\joseph.stpeter\Documents\Data\4FRI\Coconino\Output\Predictors"
for rs in raster_files[100:]:
    rs=Raster(rs).chunk((1,2048,2048))
    print(f"Working on file {count} of {length}")
    pred_vars = apply_focal(rs)
    pred_vars = (pred_vars*100).astype(np.int16)# or 'int16'
    print(f"Saving out file {count} of {length}")
    filename = f"NAIP_preds_{count}.tif"
    out_path = os.path.join(outdir,filename)
    with ProgressBar():
        pred_vars.save(out_path,tiled=True)
    print(f"Saved file as {out_path}")
    count += 1
    
    