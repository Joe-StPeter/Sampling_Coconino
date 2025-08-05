#!/usr/bin/env python
# coding: utf-8

# # KNN: Sample Design
# ## In this notebook we will create a well spread and balanced sample to estimate cubic feet (CF) of timber for Custer Gallatin Forest using [Raster Tools](https://github.com/UM-RMRS/raster_tools) and remotely sensed imagery
# ### Objectives
# - Learn about sample designs
# - Learn how to access remotely sensed data (OSM, STAC & REST)
# - Learn how to create a well spread and balanced sample that will be used to estimate volume
# 
# ### Datasets
# - Forest Boundary (OSM)
# - Landsat Imagery (STAC, plantary computer)
# - CF/acre [USFS Treemap REST](https://apps.fs.usda.gov/fsgisx01/rest/services/RDW_ForestEcology/TreeMap_2016_Volume_Live/ImageServer)

# ### Steps
# 1. Create a large random sample for a study area
# 2. Extract remotely sensed data for each location
# 3. Create a systematic random sample from the sorted list
# 4. Look at the distributions of the sample
# 
# by John Hogland 3/26/2024

# ## Install software

# In[1]:


# !pip install mapclassify
# !pip install osmnx
# !pip install raster_tools
# !pip install planetary-computer
# !pip install pystac-client
# !pip install stackstac
# !pip install hilbertcurve


# ## Import packages

#%% In[2]:


#get packages
import osmnx as ox, planetary_computer, pystac_client, stackstac
import geopandas as gpd, pandas as pd, os, numpy as np, requests, urllib

from hilbertcurve.hilbertcurve import HilbertCurve
from raster_tools import Raster,zonal
from shapely import geometry
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier


# ## Step 1: Create a large random sample
# - Get the CWI boundary
# - Allocate 15,000 random locations

#%% In[ ]:
# load in overall study area
# this is the entire study area (for example: CWI or ALS acquisition boundary)
tsa = 'D:/BIL PODS CWI/PostMasters/Data/Shapefiles/study_area/ss_tieton_studyArea.shp'

gdf = gpd.read_file(tsa)

# In[4]:
#Create a random sample definition
def get_random_sample(geom_p, n=1000):
    """
    produces a random sample given a geometry

    parameters:
    geom_p = (polygon) project polygon
    n = number of observations

    returns: geodataframe of point locations

    """
    xmin, ymin, xmax, ymax = geom_p.total_bounds
    xdif = xmax - xmin
    ydif = ymax - ymin
    pnts_lst = []
    while len(pnts_lst) < n:
        x = (np.random.random() * xdif) + xmin
        y = (np.random.random() * ydif) + ymin
        pnt = geometry.Point([x, y])
        if pnt.intersects(geom_p.unary_union):
            pnts_lst.append(pnt)

    dic = {"geometry": pnts_lst}
    gdf = gpd.GeoDataFrame(dic, crs=geom_p.crs)

    return gdf


# In[ ]: create large random sample (number of plots wanted*1000)
bn=80*1000

gdfe=gdf.explode()

pnts=get_random_sample(gdfe,bn)

#%% Step 2: Extract remotely sensed data for each location

#Extract point data
# this is raster stack containing ALS metrics and any other layers you want to spread and balance plots across
metrics = Raster('D:/BIL PODS CWI/PostMasters/Data/Rasters/PlotDetermination/tieton_plots.tif')

metrics_tbl=zonal.extract_points_eager(pnts,metrics,'Metrics',axis=1).compute()
pred=metrics_tbl.columns

# convert all 0's to NaN
metrics_tbl = metrics_tbl.replace(np.nan, 0)

#Join values to pnts geodataframe
bsmp=pnts.join(metrics_tbl)
bsmp = bsmp.replace(np.nan, 0)
bsmp = bsmp.replace([np.inf, -np.inf], 0)

# In[13]:Step 3 Create systematic random sample using a sorted list and Euclidean distance (n=150)
# ### Create definitions

def _create_knn(df,pred,neighbors=1):
    '''
    Creates a knn given a dataframe and a list of predictors
    df = dataframe
    pred = list of predictors
    neighbors = (int) number of neighbors to return

    return a knn model
    '''
    X = df[pred]
    y = df['plotid']
    neigh = KNeighborsClassifier(n_neighbors=neighbors)
    neigh.fit(X,y)
    return neigh

def _impute_plots(rsmp,nn_rws,clm_nms):
    '''
    imputes plot ids from accessible areas to inaccessible areas
    rsmp = random sample dataframe
    nn_rws = candidate plot dataframe. Locations in accessible areas that were not part of the original random sample
    clm_nms = list of column names used as predictor variables

    returns a new dataframe of imputed plots. Plot ids that were duplicated are set to NA
    '''
    acc_ch = rsmp['Accessible']==True
    acc_sel=rsmp[acc_ch]
    if(acc_sel.shape[0]>0):
        acc_sel['imp_plotid']=acc_sel['plotid']
        acc_sel['nn_dist']=0

    #get points outside accessible area that where chosen
    acc_ch2=rsmp['Accessible']==False
    acc_smp_nsel=rsmp[acc_ch2]
    #imput plot ids
    nn = _create_knn(nn_rws,clm_nms)
    nw_lbl=nn.predict(acc_smp_nsel[clm_nms])
    nw_dist=nn.kneighbors(acc_smp_nsel[clm_nms])
    #remove duplicated plot ids
    vls,ind=np.unique(nw_lbl,return_index=True)
    nw_lbl2=np.full_like(nw_lbl,np.nan)
    nw_lbl2[ind]=vls
    #add imputed field and plot ids
    acc_smp_nsel['imp_plotid']=nw_lbl2
    acc_smp_nsel['nn_dist']=nw_dist[0]
    if(acc_ch.shape[0]>0):
        return pd.concat([acc_sel,acc_smp_nsel])
    else:
        return acc_smp_nsel

def impute_accessible_plots(bsmp,clm_nms,subarea=None,n=250,sys=False,euclidean=True,ordinate=True):
    '''
    bsmp (dataframe) =  population dataframe
    subarea (polygon geodataframe) = geodataframe of accessible areas
    clm_nms (list of strings) = list of column names used as predictor variables
    n (int) = sample size
    sys (bool) = used to determine if we are using a systematic random sample from a sorted list of distances or a simple random sample
    euclidean (bool) = used to determine how distance is calculated
    ordinate (bool) = specifies if Standard Scaler and PCA (True) or MinMaxScaler procedure is used (False) when using Hilbert distance


    returns a geodataframe of selected observations
    '''

    if(not ('plotid' in list(bsmp.columns))): bsmp['plotid']=bsmp.index

    #Normalize and center variable values
    X=bsmp[clm_nms]
    if(ordinate):
        ss=StandardScaler()
        ss.fit(X)
        X2=ss.transform(X)

        #Perform PCA, transform scaled values, and perform K-means classification
        pca=PCA()
        pca.fit(X2)
        X3=pca.transform(X2)*1000
        clm_nms2=[]
        for c in range(X3.shape[1]):
            clm_nms2.append('comp_' + str(c+1))
    else:
        mss=MinMaxScaler()
        mss.fit(X)
        X3=mss.transform(X)*1000
        clm_nms2=[]
        for c in range(X3.shape[1]):
            clm_nms2.append('s_' + str(c+1))

    bsmp=bsmp.join(pd.DataFrame(X3,columns=clm_nms2))

    if(sys):
        #calc distance, sort, and create random start to get ids
        X = bsmp[clm_nms2]
        if(euclidean):
          dist=((X-X.min(axis=0)).pow(2)).sum(axis=1)
        else:
          if(ordinate):
            X2=((X-X.min())).dropna().astype('int32')
          else:
            X2=X.astype('int32')

          p=int(np.log2(np.max(X2)))+1 #axes length
          n2=X2.shape[1]
          hilbert_curve = HilbertCurve(p, n2)
          dist = pd.Series(hilbert_curve.distances_from_points(X2.values),dtype='object')

        id_sort=dist.sort_values()
        N=X.shape[0]
        skp=N/n
        st=np.random.randint(0,int(skp))
        idlst=np.arange(st,N,skp).astype('int32')
        ids2=id_sort.iloc[idlst].index

    else:
        #create a random sample from all locations
        ids2=np.random.choice(bsmp.index,n,replace=False)

    #get accessible area
    if(subarea is None):
        rsmp=bsmp[bsmp.index.isin(ids2)]
    else:
        subarea_p=subarea.to_crs(bsmp.crs)
        acc_ch = bsmp.intersects(subarea_p.unary_union)

        bsmp['Accessible']= acc_ch
        rsmp=bsmp[bsmp.index.isin(ids2)]
        acc=bsmp[acc_ch]

        #subset all locations within the accessible areas that were not chosen in the random sample these will be used to impute nn
        nn_rws=acc[~acc.index.isin(ids2)]
        
        #impute plotids to nn using nn_rws
        rsmp =_impute_plots(rsmp,nn_rws,clm_nms)

        #check to see how many plots were duplicated
        chk = ((rsmp['imp_plotid'].isna()) | (rsmp['imp_plotid']<0)).sum()
        #print('Check =',chk)


        #perform a loop to fill in duplicated plot ids
        while chk > 0:
            #find the duplicated records (NA)
            impchk=(rsmp['imp_plotid'].isna()) | (rsmp['imp_plotid']<0)
            #split the data into two groups imputed records and duplicated
            irsmp=rsmp[~impchk]
            nrsmp=rsmp[impchk]
            #remove all plots that previously were imputed
            vls = irsmp['imp_plotid']
            nn_rws=nn_rws[~nn_rws['plotid'].isin(vls)]
            #impute plots
            trsmp=_impute_plots(nrsmp,nn_rws,clm_nms)
            #compbine results and recheck for NAs
            rsmp=pd.concat([irsmp,trsmp])
            chk = ((rsmp['imp_plotid'].isna()) | (rsmp['imp_plotid']<0)).sum()

    return rsmp

# ### Create sample

# In[ ]: load in subarea polygon
# this is the smaller shapefile where plots can be located (for example: the 300 m buffer around POD boundaries of interest)
ssa = 'D:/BIL PODS CWI/PostMasters/Data/Shapefiles/sample_area/ss_tieton_sampleArea.shp'
ssa = gpd.read_file(ssa)


# In[ ]: change 'n = ' to the number of plots you want
smp_t = impute_accessible_plots(bsmp=bsmp,clm_nms=pred,subarea=ssa,n=80,sys=True,euclidean=False,ordinate=True)
smp_t2=bsmp[bsmp['plotid'].isin(smp_t['imp_plotid'])]

# change both file paths to where you want plot information to be saved
smp_t2[list(pred)+['geometry']].to_file('D:/BIL PODS CWI/PostMasters/Field Season/Plots/Tieton/tieton_fieldPlots_sb_sample.shp.zip')
bsmp[~bsmp['plotid'].isin(smp_t2['plotid'])].to_file('D:/BIL PODS CWI/PostMasters/Field Season/Plots/Tieton/tieton_fieldplots_validation.shp.zip')


# In[ ]:

# this file path should match the filepath from cell 15, line 6
smp = gpd.read_file('D:/BIL PODS CWI/PostMasters/Field Season/Plots/Tieton/tieton_fieldPlots_sb_sample.shp.zip')

# In[18]: # ## Get 5 alternative plotids

#get accessible points
acc_pnts=bsmp[bsmp.intersects(ssa.to_crs(bsmp.crs).unary_union)].reset_index()


# In[19]:


#create nearest neighbor routine 
nn=_create_knn(acc_pnts,pred,neighbors=1)
#get 6 nearest neighbors the first neighbor equals the original observation
dist,ind = nn.kneighbors(smp[pred],6,return_distance=True)


# In[20]:

#add the alternative plotids to the dataframe
for v in range(1,6):
    nm='alt_plotid_'+str(v)
    smp[nm]=acc_pnts.iloc[ind[:,v]]['plotid'].values


# In[ ]:

#save out the file
# update file path for first choice plots
smp.to_file('D:/BIL PODS CWI/PostMasters/Field Season/Plots/Tieton/tieton_fieldPlots.shp')

#save out all accessible locations (used to select plotid geometry and lidar values)
# update file path for back up plots
acc_pnts.to_file('D:/BIL PODS CWI/PostMasters/Field Season/Plots/Tieton/tieton_fieldPlots_acc.shp')

