
import platform
import os
import numpy as np
import skimage 
import scipy 
import cv2

if platform.system() == 'Windows' and platform.node()=='CL-5CD328DCY7' :  #MaxHP-Laptop
    GPU =False
    workdir = 'N:/JUVENTIN_Maxime/histology/Analysis/CoreShell_frontal_mapps/'
    ROI_dir =  'N:/JUVENTIN_Maxime/histology/selected_mask/'


elif platform.system() == 'Windows' and  platform.node()=='DESKTOP-SJ5DKJF' :  #GamingComputer
    GPU =False
    workdir = 'G:/JUVENTIN_Maxime/histology/Analysis/CoreShell_frontal_mapps/'
    ROI_dir =  'G:/JUVENTIN_Maxime/histology/selected_mask/'


elif platform.system() == 'Windows' and platform.node()=='CD-79T5SN3' :  
    # GPU =True
    GPU =False
    work_locally = True
    # work_locally = False
    if work_locally:
        workdir ='E:/Maxime/CoreShell_infection_mapps/'
    else : 
        workdir = 'N:/JUVENTIN_Maxime/histology/Analysis/CoreShell_infection_mapps/'
    # ROI_dir =  'N:/JUVENTIN_Maxime/histology/selected_mask/'
    ROI_dir =  'E:/Maxime/CoreShell_frontal_mapps/selected_mask/'

figure_dir = workdir + 'figure/'
precompute_dir = workdir + 'precompute/'
data_dir = workdir + 'data_yfp/'



