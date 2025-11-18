from configuration import *
import pandas as pd
from scipy import ndimage, stats, signal
from PIL import Image
import cv2

from scipy.interpolate import RBFInterpolator
from scipy.stats import mannwhitneyu
from tools import *
import matplotlib as mpl

Image.MAX_IMAGE_PIXELS = None

if GPU:
    import cupy as cp
    from cupyx.scipy.ndimage import median_filter as cp_median_filter
    from cupyx.scipy.ndimage import gaussian_filter as cp_gaussian_filter
    from cupyx.scipy.interpolate import RBFInterpolator as cp_RBFInterpolator



def  get_local_median(image, size=50):
    if GPU :
        image_gpu = cp.asarray(image)
        return  cp.asnumpy(cp_median_filter(image_gpu, size=size))
    else :
        return ndimage.median_filter(image, size=size)


def  get_local_gaussian(image, sigma=50):
    if GPU :
        image_gpu = cp.asarray(image)
        return  cp.asnumpy(cp_gaussian_filter(image_gpu, sigma=sigma))
    else :
        return  ndimage.gaussian_filter(image, sigma=sigma)





def get_tps_warped_images(source_images, source_points, destination_points, output_shape, kernel='thin_plate_spline'):
    # Separate the control points into x and y coordinates
    src_x, src_y = source_points[:, 0], source_points[:, 1]
    dst_x, dst_y = destination_points[:, 0], destination_points[:, 1]
    
    # Combine the coordinates to pass to the RBFInterpolator
    dst_points = np.stack((dst_x, dst_y), axis=-1)

    if GPU :
        print('apply TPS transform -- GPU')

        return  tps_warp_image_gpu(source_images, dst_points, src_x, src_y, output_shape, kernel = kernel)
    else :
        print('apply TPS transform -- CPU')

        return  tps_warp_image_cpu(source_images, dst_points, src_x, src_y, output_shape, kernel = kernel)

def tps_warp_image_cpu(source_images, dst_points, src_x, src_y, output_shape, kernel='thin_plate_spline'):


    # Create RBFInterpolator for the x and y coordinates
    rbf_x = RBFInterpolator(dst_points, src_x, kernel=kernel)
    rbf_y = RBFInterpolator(dst_points, src_y, kernel=kernel)
    dest_x, dest_y = np.meshgrid(np.arange(output_shape[1]), np.arange(output_shape[0]))
    dest_points_flat = np.stack([dest_x.flatten(), dest_y.flatten()], axis=-1)

    # Use the RBF interpolators to find the corresponding source points      #########this is the longest #########
    map_x = rbf_x(dest_points_flat).reshape(output_shape)
    map_y = rbf_y(dest_points_flat).reshape(output_shape)
    ############################################################################################################

    map_x = map_x.astype(np.float32)
    map_y = map_y.astype(np.float32)
    if not isinstance(source_images,list):
        source_images = [source_images]
    N_images = len(source_images)
    warped_images = np.zeros((N_images, output_shape[0], output_shape[1]), dtype='float32') 
    for i in range(N_images):
        warped_images[i,:,:] = cv2.remap(source_images[i].astype('int8'), map_x, map_y, interpolation=cv2.INTER_LINEAR).astype('float32')  
    return warped_images


def tps_warp_image_gpu(source_images, dst_points, src_x, src_y, output_shape, kernel='thin_plate_spline'):
    ####### ON GPU #########
    rbf_x = cp_RBFInterpolator(cp.asarray(dst_points), cp.asarray(src_x), kernel=kernel)
    rbf_y = cp_RBFInterpolator(cp.asarray(dst_points), cp.asarray(src_y), kernel=kernel)
    if not isinstance(source_images,list):
        source_images = [source_images]
    N_images = len(source_images)
    warped_images =np.zeros((N_images, output_shape[0], output_shape[1]), dtype='float32') 
    if 0:
        mid_y = int(output_shape[1]/2)
        mid_x = int(output_shape[0]/2)
        quarters = [ ((0,mid_x), (0, mid_y)),  
                     ((mid_x, output_shape[0]), (0, mid_y)),
                      ((0,mid_x), (mid_y, output_shape[1])),  
                      ((mid_x, output_shape[0]), (mid_y, output_shape[1])),  
                    ]
        for q, quarter in enumerate(quarters) :
            # print(quarter)
            print( f'gpu TPS for quarter {q}')
            x0, x1 = quarter[0]
            y0, y1 = quarter[1]
            sub_output_shape = (x1-x0, y1-y0)

            dest_x, dest_y = cp.meshgrid(cp.arange(y0,y1), cp.arange(x0,x1))
            dest_points_flat = cp.stack([dest_x.flatten(), dest_y.flatten()], axis=-1)
            
            map_x = rbf_x(dest_points_flat).reshape(sub_output_shape)
            map_y = rbf_y(dest_points_flat).reshape(sub_output_shape)

            ####### BACK TO CPU #########
            map_x = cp.asnumpy(map_x).astype(np.float32)
            map_y = cp.asnumpy(map_y).astype(np.float32)


            for i in range(N_images):
                warped_images[i,x0:x1,y0:y1] = cv2.remap(source_images[i] , map_x, map_y, interpolation=cv2.INTER_LINEAR).astype('float32')

    if 1:
        dest_x, dest_y = cp.meshgrid(cp.arange(output_shape[1]), cp.arange(output_shape[0]))
        dest_points_flat = cp.stack([dest_x.flatten(), dest_y.flatten()], axis=-1)
        del dest_x, dest_y 


        # Use the RBF interpolators to find the corresponding source points      #########this is the longest #########
        map_x = rbf_x(dest_points_flat).reshape(output_shape)
        map_y = rbf_y(dest_points_flat).reshape(output_shape)
        del dest_points_flat

        ####### BACK TO CPU #########
        map_x = cp.asnumpy(map_x).astype(np.float32)
        map_y = cp.asnumpy(map_y).astype(np.float32)
        # map_x = cp.asnumpy(map_x).astype(np.int16)
        # map_y = cp.asnumpy(map_y).astype(np.int16)

        for i in range(N_images):
            warped_images[i,:,:] = cv2.remap(source_images[i] , map_x, map_y, interpolation=cv2.INTER_LINEAR).astype('float32')  

    return warped_images



if  __name__ == "__main__":
    print('a')




