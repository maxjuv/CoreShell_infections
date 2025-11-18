
from configuration import *
from tools import *
from deformation_tools import *

import matplotlib.pyplot as plt
import tifffile as tiff

import matplotlib as mpl
mpl.use('qtagg')


channel_index_dict = { 
                    'syt17' :{'dapi':0, 'yfp' : 2, 'nr4a2': 1},
                    'vglut2' :{'dapi':0, 'yfp' : 1, 'nr4a2': 2},
                    'smim32' :{'dapi':0, 'yfp' : 1, 'nr4a2': 2},
                    'tg61' :{'dapi':0, 'yfp' : 1, 'nr4a2': 2},
                    'oxtr' :{'dapi':0, 'yfp' : 1, 'nr4a2': 2},
}




channel_min_object_dict = {'dapi':20,
                        'yfp' : 30,
                        'nr4a2': 20}


channel_max_object_dict = {'dapi':50,
                        'yfp' : 200,
                        'nr4a2': 50}



def process_nr4a2_onestack(image_filename, plotting=False):



    animal_name = (image_filename.split('/')[-1]).split('-')[-1]
    genotype = get_genotype(animal_name)
    
    channel = channel_index_dict[genotype]['nr4a2']

    revert_channel_index_dict = {v: k for k, v in channel_index_dict[genotype].items()}
    min_area_threshold = channel_min_object_dict[revert_channel_index_dict[channel]]
    max_area_threshold = channel_max_object_dict[revert_channel_index_dict[channel]]



  # === Step 1: Load and extract channel ===
    image = tiff.imread(image_filename) 
    img_of_interest = image[:, channel,:,:]
    img_of_interest = np.sum(img_of_interest, axis =0)
    original = img_of_interest.copy()

    del image
    


    eccentricity_thresh = 1.  # near 1.0 = very elongated
    solidity_thresh = 0.85       # low = thin or hollow
    aspect_ratio_thresh = 3
    max_length = 30





    img_of_interest = img_of_interest.astype('float32')
    img_of_interest = skimage.filters.gaussian(img_of_interest, sigma=1)

    mask = img_of_interest > 50
    mask = mask.astype(float)
    # apply Gaussian to both image*mask and mask
    blurred_img = skimage.filters.gaussian(img_of_interest * mask, sigma=5)
    blurred_mask = skimage.filters.gaussian(mask.astype(float), sigma=5)
    # normalize to avoid zero-padding bias
    background = blurred_img / (blurred_mask + 1e-8)  # small epsilon to avoid divide by 0
    # subtract background only inside mask
    denoise = (img_of_interest - background) * mask



    denoise = -scipy.ndimage.gaussian_laplace(denoise, sigma=2)
    data_for_trehsold = denoise[denoise!=0]

    thresh_val = np.mean(denoise)+6*np.std(denoise)
    print(thresh_val)


    binary = denoise > thresh_val


    # === Step 4: Fill holes and remove edge artifacts ===
    filled = scipy.ndimage.binary_fill_holes(binary)
    clean = skimage.segmentation.clear_border(filled)
    clean = skimage.morphology.remove_small_objects(clean, min_size=min_area_threshold)
    # large_object_mask = skimage.morphology.remove_small_objects(clean, min_size=max_area_threshold)  ###do not remove large object before segmentation
    

    # print('segmentation')
    distance = scipy.ndimage.distance_transform_edt(clean)


    h_value = 2  # controls how much separation is needed to be counted as a distinct peak. high h_value (>10) given under segmentation, lower values (<1), gives over segmention
    local_maxi = skimage.morphology.h_maxima(distance, h=h_value)
    markers = skimage.measure.label(local_maxi)
    labels_ws = skimage.segmentation.watershed(-distance, markers, mask=clean)





    # === Step 6: Measure regions ===
    props = skimage.measure.regionprops(labels_ws)



    mask = np.zeros_like(labels_ws, dtype=bool)

    coords = np.zeros((2,len(props)))
    filtered_regions = []
    for r, region in enumerate(props):
        if region.minor_axis_length == 0:
            continue  # degenerate

        aspect_ratio = region.major_axis_length / region.minor_axis_length
        if region.eccentricity < eccentricity_thresh and \
                    region.area < max_area_threshold and \
                    region.area > min_area_threshold :

            filtered_regions.append(region)

    coords = np.zeros((len(filtered_regions),2))
    for r, region in enumerate(filtered_regions):
        y, x = region.centroid  # Centroid in cropped coordinates
        coords[r,0] = x 
        coords[r,1] = y 
        mask[labels_ws == region.label] = True


    if plotting:
    # Display segmentation
        # fig2, ax2 = plt.subplots(ncols=4, figsize=(12, 5), sharex=True, sharey=True)

        # ax2[0].imshow(denoise, cmap='gray')
        # ax2[0].set_title('denoise')

        # ax2[1].imshow(binary, cmap='gray')
        # ax2[1].set_title('binary')

        # ax2[2].imshow(clean, cmap='gray')
        # ax2[2].set_title('clean')


        fig, ax = plt.subplots(ncols=3, nrows=2, figsize=(12, 5), sharex=True, sharey=True)
        ax = ax.flatten()
        ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 2000)
        # ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 1000)
        ax[0].set_title('Original')

        ax[1].imshow(denoise, cmap='gray')
        ax[1].set_title('denoise')



        ax[2].imshow(binary, cmap='gray')
        ax[2].set_title('Thresholded')


        ax[3].imshow(clean, cmap='gray')
        ax[3].set_title('Thresholded & Cleaned')

        # ax[4].imshow(distance, cmap='viridis')
        # ax[4].set_title('Watershed distance')

        ax[3].imshow(labels_ws, cmap='nipy_spectral')
        ax[3].set_title('Watershed Segmentationnn')



        ax[4].imshow(original, cmap='gray', vmin=0, vmax = 2000)
        ax[4].set_title('True original')


        # ax[4].imshow(labels_ws_cleaned, cmap='nipy_spectral')
        # ax[4].set_title('Watershed Segmentation cleaned')

        ax[5].imshow(mask, cmap='nipy_spectral')
        ax[5].set_title('Final Result')

        plt.axis('off')
        plt.tight_layout()
        # plt.show()

    return coords

def process_eYFP_onestack_old(image_filename, stack_index, plotting=False):

    animal_name = (image_filename.split('/')[-1]).split('-')[-1]
    genotype = get_genotype(animal_name)
    
    channel = channel_index_dict[genotype]['yfp']

    revert_channel_index_dict = {v: k for k, v in channel_index_dict[genotype].items()}
    min_area_threshold = channel_min_object_dict[revert_channel_index_dict[channel]]
    max_area_threshold = channel_max_object_dict[revert_channel_index_dict[channel]]

    image = tiff.imread(image_filename) 
    if stack_index is None: 
        img_of_interest = image[:, channel,:,:]
        img_of_interest = np.sum(img_of_interest, axis =0)
    else :
        img_of_interest = image[stack_index, channel,:,:]

    del image

    eccentricity_thresh = 1.  # near 1.0 = very elongated
    solidity_thresh = 0.85       # low = thin or hollow
    aspect_ratio_thresh = 3
    max_length = 30




    img_of_interest = img_of_interest.astype('float32')

    mask = img_of_interest > 50
    mask = mask.astype(float)
    # apply Gaussian to both image*mask and mask
    blurred_img = skimage.filters.gaussian(img_of_interest * mask, sigma=5)
    blurred_mask = skimage.filters.gaussian(mask.astype(float), sigma=5)
    # normalize to avoid zero-padding bias
    background = blurred_img / (blurred_mask + 1e-8)  # small epsilon to avoid divide by 0
    # subtract background only inside mask
    denoise = (img_of_interest - background) * mask
    # denoise = ((img_of_interest - background) / background) * mask
    # denoise = (img_of_interest / background) * mask



    # denoise = -scipy.ndimage.gaussian_laplace(denoise, sigma=1)
    log = -scipy.ndimage.gaussian_laplace(denoise, sigma=2)
    thresh_val = np.nanmean(log)+9*np.nanstd(log)
    log[log<thresh_val] = 0

    from skimage import io, filters, morphology, feature, measure, segmentation
    from scipy import ndimage as ndi
    coords = feature.peak_local_max(log, min_distance=4, threshold_abs=thresh_val)
    fig2, ax2 = plt.subplots()
    ax2.imshow(log,  cmap="gray")
    ax2.scatter(coords[:,1], coords[:,0], c="red", s=20, marker="x", label="markers")

    thresh_val = np.nanmean(denoise)+9*np.nanstd(denoise)
    print(thresh_val)
    binary = denoise > thresh_val



    # === Step 4: Fill holes and remove edge artifacts ===
    filled = scipy.ndimage.binary_fill_holes(binary)
    clean = skimage.segmentation.clear_border(filled)
    clean = skimage.morphology.remove_small_objects(clean, min_size=min_area_threshold)
    # large_object_mask = skimage.morphology.remove_small_objects(clean, min_size=max_area_threshold)  ###do not remove large object before segmentation
    

    # print('segmentation')
    distance = scipy.ndimage.distance_transform_edt(clean)


    h_value = 2  # controls how much separation is needed to be counted as a distinct peak. high h_value (>10) given under segmentation, lower values (<1), gives over segmention
    local_maxi = skimage.morphology.h_maxima(distance, h=h_value)
    markers = skimage.measure.label(local_maxi)
    labels_ws = skimage.segmentation.watershed(-distance, markers, mask=clean)




    # labels_ws_cleaned = np.zeros_like(labels_ws)

    # === Step 6: Measure regions ===
    props = skimage.measure.regionprops(labels_ws)

    # label_id = 1
    # for region in props:
    #     if min_area_threshold < region.area < max_area_threshold:
    #         labels_ws_cleaned[labels_ws == region.label] = label_id
    #         label_id += 1
    # # print('done')


    mask = np.zeros_like(labels_ws, dtype=bool)

    coords = np.zeros((2,len(props)))
    filtered_regions = []
    for r, region in enumerate(props):
        if region.minor_axis_length == 0:
            continue  # degenerate

        aspect_ratio = region.major_axis_length / region.minor_axis_length
        if region.eccentricity < eccentricity_thresh and \
                    region.area < max_area_threshold and \
                    region.area > min_area_threshold :
                    # region.solidity > solidity_thresh and \
                    # aspect_ratio < aspect_ratio_thresh and \
                    # region.major_axis_length < max_length 

            filtered_regions.append(region)

    coords = np.zeros((len(filtered_regions),2))
    for r, region in enumerate(filtered_regions):
        y, x = region.centroid  # Centroid in cropped coordinates
        coords[r,0] = x 
        coords[r,1] = y 
        mask[labels_ws == region.label] = True


    if plotting:
    # Display segmentation
        # fig2, ax2 = plt.subplots(ncols=4, figsize=(12, 5), sharex=True, sharey=True)

        # ax2[0].imshow(denoise, cmap='gray')
        # ax2[0].set_title('denoise')

        # ax2[1].imshow(binary, cmap='gray')
        # ax2[1].set_title('binary')

        # ax2[2].imshow(clean, cmap='gray')
        # ax2[2].set_title('clean')


        fig, ax = plt.subplots(ncols=3, nrows=2, figsize=(12, 5), sharex=True, sharey=True)
        ax = ax.flatten()
        ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 40000)
        # ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 1000)
        ax[0].set_title('Original')

        ax[1].imshow(denoise, cmap='gray')
        ax[1].set_title('denoise')



        ax[2].imshow(binary, cmap='gray')
        ax[2].set_title('Thresholded')


        ax[3].imshow(clean, cmap='gray')
        ax[3].set_title('Thresholded & Cleaned')

        # ax[4].imshow(thresh_val, cmap='viridis')
        # ax[4].set_title('thresh values')

        ax[3].imshow(labels_ws, cmap='nipy_spectral')
        ax[3].set_title('Watershed Segmentationnn')




        # ax[4].imshow(labels_ws_cleaned, cmap='nipy_spectral')
        # ax[4].set_title('Watershed Segmentation cleaned')

        ax[5].imshow(mask, cmap='nipy_spectral')
        ax[5].set_title('Final Result')

        plt.axis('off')
        plt.tight_layout()
        # plt.show()

    return coords

def process_eYFP_onestack(image_filename, stack_index, plotting=False):

    animal_name = (image_filename.split('/')[-1]).split('-')[-1]
    genotype = get_genotype(animal_name)
    
    channel = channel_index_dict[genotype]['yfp']

    revert_channel_index_dict = {v: k for k, v in channel_index_dict[genotype].items()}
    min_area_threshold = channel_min_object_dict[revert_channel_index_dict[channel]]
    max_area_threshold = channel_max_object_dict[revert_channel_index_dict[channel]]

    image = tiff.imread(image_filename) 
    if stack_index is None: 
        img_of_interest = image[:, channel,:,:]
        img_of_interest = np.sum(img_of_interest, axis =0)
    else :
        img_of_interest = image[stack_index, channel,:,:]

    del image

    eccentricity_thresh = 1.  # near 1.0 = very elongated
    solidity_thresh = 0.85       # low = thin or hollow
    aspect_ratio_thresh = 3
    max_length = 30




    img_of_interest = img_of_interest.astype('float32')
    img_of_interest = skimage.filters.gaussian(img_of_interest, sigma=1)

    mask = img_of_interest > 50
    mask = mask.astype(float)
    # apply Gaussian to both image*mask and mask
    blurring_radius_pxl = 5
    blurred_img = skimage.filters.gaussian(img_of_interest * mask, sigma=blurring_radius_pxl)
    blurred_mask = skimage.filters.gaussian(mask.astype(float), sigma=blurring_radius_pxl)
    # normalize to avoid zero-padding bias
    background = blurred_img / (blurred_mask + 1e-8)  # small epsilon to avoid divide by 0
    # subtract background only inside mask
    denoise = (img_of_interest - background) * mask
    # denoise = ((img_of_interest - background) / background) * mask
    # denoise = (img_of_interest / background) * mask



    # denoise = -scipy.ndimage.gaussian_laplace(denoise, sigma=1)
    # denoise = -scipy.ndimage.gaussian_laplace(denoise, sigma=3)
    thresh_val = np.nanmean(denoise)+6*np.nanstd(denoise)
    denoise[denoise<thresh_val] = 0

    from skimage import io, filters, morphology, feature, measure, segmentation
    from scipy import ndimage as ndi
    peak_coords = feature.peak_local_max(denoise, min_distance=4, threshold_abs=thresh_val)


    # thresh_val = np.nanmean(denoise)+3*np.nanstd(denoise)
    print(thresh_val)
    binary = denoise > thresh_val



    # === Step 4: Fill holes and remove edge artifacts ===
    filled = scipy.ndimage.binary_fill_holes(binary)
    clean = skimage.segmentation.clear_border(filled)
    clean = skimage.morphology.remove_small_objects(clean, min_size=min_area_threshold)
    # large_object_mask = skimage.morphology.remove_small_objects(clean, min_size=max_area_threshold)  ###do not remove large object before segmentation
    

    # print('segmentation')
    distance = scipy.ndimage.distance_transform_edt(clean)


    h_value = 2  # controls how much separation is needed to be counted as a distinct peak. high h_value (>10) given under segmentation, lower values (<1), gives over segmention
    local_maxi = skimage.morphology.h_maxima(distance, h=h_value)
    markers = skimage.measure.label(local_maxi)
    labels_ws = skimage.segmentation.watershed(-distance, markers, mask=clean)




    # labels_ws_cleaned = np.zeros_like(labels_ws)

    # === Step 6: Measure regions ===
    props = skimage.measure.regionprops(labels_ws)
        
    roi_peaks = {region.label: [] for region in props}
    for y, x in peak_coords:
        lbl = labels_ws[int(y), int(x)]
        if lbl > 0:  # inside an ROI
            roi_peaks[lbl].append((y, x))

    split_labels = np.zeros_like(labels_ws)

    for region in props:
        lbl = region.label
        if len(roi_peaks[lbl]) == 0:
            continue  # skip regions without peaks
        mask = labels_ws == lbl

        # marker image for watershed
        markers = np.zeros_like(mask, dtype=int)
        for i, (y, x) in enumerate(roi_peaks[lbl], start=1):
            markers[int(y), int(x)] = i

        distance = ndi.distance_transform_edt(mask)
        ws = segmentation.watershed(-distance, markers, mask=mask)
        split_labels[mask] = ws[mask] + split_labels.max()
    
    labels_ws = split_labels
    props = skimage.measure.regionprops(labels_ws)


    mask = np.zeros_like(labels_ws, dtype=bool)

    coords = np.zeros((2,len(props)))
    filtered_regions = []
    for r, region in enumerate(props):
        if region.minor_axis_length == 0:
            continue  # degenerate

        aspect_ratio = region.major_axis_length / region.minor_axis_length
        if region.eccentricity < eccentricity_thresh and \
                    region.area < max_area_threshold and \
                    region.area > min_area_threshold :
                    # region.solidity > solidity_thresh and \
                    # aspect_ratio < aspect_ratio_thresh and \
                    # region.major_axis_length < max_length 

            filtered_regions.append(region)

    coords = np.zeros((len(filtered_regions),2))
    for r, region in enumerate(filtered_regions):
        y, x = region.centroid  # Centroid in cropped coordinates
        coords[r,0] = x 
        coords[r,1] = y 
        mask[labels_ws == region.label] = True


    if plotting:
    # Display segmentation
        # fig2, ax2 = plt.subplots(ncols=4, figsize=(12, 5), sharex=True, sharey=True)

        # ax2[0].imshow(denoise, cmap='gray')
        # ax2[0].set_title('denoise')

        # ax2[1].imshow(binary, cmap='gray')
        # ax2[1].set_title('binary')

        # ax2[2].imshow(clean, cmap='gray')
        # ax2[2].set_title('clean')


        fig, ax = plt.subplots(ncols=3, nrows=2, figsize=(12, 5), sharex=True, sharey=True)
        ax = ax.flatten()
        ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 40000)
        # ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 1000)
        ax[0].set_title('Original')

        ax[1].imshow(denoise, cmap='gray')
        ax[1].set_title('denoise')
        ax[1].scatter(peak_coords[:,1], peak_coords[:,0], c="red", s=20, marker="x", label="markers")



        ax[2].imshow(binary, cmap='gray')
        ax[2].set_title('Thresholded')


        ax[3].imshow(clean, cmap='gray')
        ax[3].set_title('Thresholded & Cleaned')

        # ax[4].imshow(thresh_val, cmap='viridis')
        # ax[4].set_title('thresh values')

        ax[3].imshow(labels_ws, cmap='nipy_spectral')
        ax[3].set_title('Watershed Segmentationnn')




        # ax[4].imshow(labels_ws_cleaned, cmap='nipy_spectral')
        # ax[4].set_title('Watershed Segmentation cleaned')

        ax[5].imshow(mask, cmap='nipy_spectral')
        ax[5].set_title('Final Result')

        plt.axis('off')
        plt.tight_layout()
        # plt.show()

    return coords

def process_onechannel_onestack_OLD(image_filename, channel, stack_index, plotting=False): 


    # === Step 1: Load and extract channel ===
    image = tiff.imread(image_filename) 
    print(image.shape)
    if isinstance(stack_index, np.ndarray):
        img_of_interest = image[stack_index, channel,:,:]
        img_of_interest = np.sum(img_of_interest, axis =0)
        # img_of_interest = np.mean(img_of_interest, axis =0)
        # img_of_interest = np.median(img_of_interest, axis =0)

    elif isinstance(stack_index, int):
        img_of_interest = image[stack_index, channel,:,:]
    print(img_of_interest.dtype)
    del image
    


    eccentricity_thresh = 1.  # near 1.0 = very elongated
    solidity_thresh = 0.85       # low = thin or hollow
    aspect_ratio_thresh = 3
    max_length = 30

    animal_name = (image_filename.split('/')[-1]).split('-')[-1]
    genotype = get_genotype(animal_name)
    
    revert_channel_index_dict = {v: k for k, v in channel_index_dict[genotype].items()}
    min_area_threshold = channel_min_object_dict[revert_channel_index_dict[channel]]
    max_area_threshold = channel_max_object_dict[revert_channel_index_dict[channel]]

    print(min_area_threshold, max_area_threshold)


    # print('denoising')
    if 0:   #### Lot of variability, sometimes great, sometime enhance noise
        clipping_max = np.percentile(img_of_interest, q = [99])
        background = skimage.filters.gaussian(img_of_interest, sigma=50, preserve_range=True)
        predenoise = np.clip(img_of_interest - background, 0, clipping_max).astype(img_of_interest.dtype)
        # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        denoise = clahe.apply(predenoise)


    if 0:  #### remove background - Maybe the better, 
        img_of_interest = img_of_interest.astype('float32')
        img_of_interest = skimage.filters.gaussian(img_of_interest, sigma=1)

        mask = img_of_interest > 15
        mask = mask.astype(float)
        # apply Gaussian to both image*mask and mask
        blurred_img = skimage.filters.gaussian(img_of_interest * mask, sigma=5)
        blurred_mask = skimage.filters.gaussian(mask.astype(float), sigma=5)
        # normalize to avoid zero-padding bias
        background = blurred_img / (blurred_mask + 1e-8)  # small epsilon to avoid divide by 0
        # subtract background only inside mask
        denoise = (img_of_interest - background) * mask

        data_for_trehsold = denoise[denoise!=0]
        # thresh_val = np.mean(data_for_trehsold)+3*np.std(data_for_trehsold)
        thresh_val = np.mean(data_for_trehsold)+6*np.std(data_for_trehsold)
        # thresh_val = np.mean(data_for_trehsold)+9*np.std(data_for_trehsold)

        del background


    # if 1:
    #     img_of_interest = img_of_interest.astype('float32')
    #     denoise = -scipy.ndimage.gaussian_laplace(img_of_interest, sigma=2)
    #     thresh_val = np.mean(denoise)+6*np.std(denoise)


    if 1:
        img_of_interest = img_of_interest.astype('float32')
        img_of_interest = skimage.filters.gaussian(img_of_interest, sigma=1)

        mask = img_of_interest > 15
        mask = mask.astype(float)
        # apply Gaussian to both image*mask and mask
        blurred_img = skimage.filters.gaussian(img_of_interest * mask, sigma=5)
        blurred_mask = skimage.filters.gaussian(mask.astype(float), sigma=5)
        # normalize to avoid zero-padding bias
        background = blurred_img / (blurred_mask + 1e-8)  # small epsilon to avoid divide by 0
        # subtract background only inside mask
        denoise = (img_of_interest - background) * mask



        denoise = -scipy.ndimage.gaussian_laplace(denoise, sigma=2)
        data_for_trehsold = denoise[denoise!=0]

        thresh_val = np.mean(denoise)+9*np.std(denoise)
        print(thresh_val)


    if 0:  #### deltaF over F0  : Works really well for sparse cells, but bad for densily packed cells (like infection sites with cell bodies + dendrites)
        img_of_interest = img_of_interest.astype('float32')
        # mean = skimage.filters.gaussian(img_of_interest, sigma=20, preserve_range=True) ###ok but bad when high density
        mean = skimage.filters.gaussian(img_of_interest, sigma=50, preserve_range=True) ###ok 
        img_of_interest = skimage.filters.gaussian(img_of_interest, sigma=1)
        denoise = (img_of_interest-mean)/mean
        # denoise = img_of_interest-mean
        denoise[mean==0] = 0

        data_for_trehsold = denoise[denoise!=0]
        # thresh_val = np.mean(data_for_trehsold)+3*np.std(data_for_trehsold)
        thresh_val = np.mean(data_for_trehsold)+6*np.std(data_for_trehsold)
        del mean


    if 0:  #### Zscore bad for injection sites


        img_of_interest = img_of_interest.astype(np.float32)
        sigma_background = 50 
        epsilon = 1e-8
        img_smooth =  skimage.filters.gaussian(img_of_interest, sigma=1, preserve_range=True)
        
        mask = img_of_interest > 15
        mask_float = mask.astype(float)

        blurred_img =  skimage.filters.gaussian(img_smooth * mask_float, sigma=sigma_background, preserve_range=True)
        blurred_mask =  skimage.filters.gaussian(mask_float, sigma=sigma_background, preserve_range=True)
        mean_local = blurred_img / (blurred_mask + epsilon)
        
        blurred_sq =  skimage.filters.gaussian((img_smooth ** 2) * mask_float, sigma=sigma_background, preserve_range=True)
        sq_mean_local = blurred_sq / (blurred_mask + epsilon)
        
        std_local = np.sqrt(np.maximum(sq_mean_local - mean_local ** 2, 0))
        
        denoise = ((img_smooth - mean_local) / (std_local + epsilon)) * mask_float

        thresh_val = 3
        thresh_val = 4
        # thresh_val = 6

        del mean_local, blurred_sq, std_local



    binary = denoise > thresh_val


    # fig, ax = plt.subplots()
    # count, bins = np.histogram(denoise, bins=np.arange(-5,20,.1))
    # ax.plot(bins[:-1], count)
    # count, bins = np.histogram(denoise[binary], np.arange(0,256))
    # ax.plot(bins[:-1], count)

    # === Step 4: Fill holes and remove edge artifacts ===
    filled = scipy.ndimage.binary_fill_holes(binary)
    clean = skimage.segmentation.clear_border(filled)
    clean = skimage.morphology.remove_small_objects(clean, min_size=min_area_threshold)
    # large_object_mask = skimage.morphology.remove_small_objects(clean, min_size=max_area_threshold)  ###do not remove large object before segmentation
    

    # print('segmentation')
    distance = scipy.ndimage.distance_transform_edt(clean)


    h_value = 2  # controls how much separation is needed to be counted as a distinct peak. high h_value (>10) given under segmentation, lower values (<1), gives over segmention
    local_maxi = skimage.morphology.h_maxima(distance, h=h_value)
    markers = skimage.measure.label(local_maxi)
    labels_ws = skimage.segmentation.watershed(-distance, markers, mask=clean)




    # labels_ws_cleaned = np.zeros_like(labels_ws)

    # === Step 6: Measure regions ===
    props = skimage.measure.regionprops(labels_ws)

    # label_id = 1
    # for region in props:
    #     if min_area_threshold < region.area < max_area_threshold:
    #         labels_ws_cleaned[labels_ws == region.label] = label_id
    #         label_id += 1
    # # print('done')


    mask = np.zeros_like(labels_ws, dtype=bool)

    coords = np.zeros((2,len(props)))
    filtered_regions = []
    for r, region in enumerate(props):
        if region.minor_axis_length == 0:
            continue  # degenerate

        aspect_ratio = region.major_axis_length / region.minor_axis_length
        if region.eccentricity < eccentricity_thresh and \
                    region.area < max_area_threshold and \
                    region.area > min_area_threshold :
                    # region.solidity > solidity_thresh and \
                    # aspect_ratio < aspect_ratio_thresh and \
                    # region.major_axis_length < max_length 

            filtered_regions.append(region)

    coords = np.zeros((len(filtered_regions),2))
    for r, region in enumerate(filtered_regions):
        y, x = region.centroid  # Centroid in cropped coordinates
        coords[r,0] = x 
        coords[r,1] = y 
        mask[labels_ws == region.label] = True


    if plotting:
    # Display segmentation
        # fig2, ax2 = plt.subplots(ncols=4, figsize=(12, 5), sharex=True, sharey=True)

        # ax2[0].imshow(denoise, cmap='gray')
        # ax2[0].set_title('denoise')

        # ax2[1].imshow(binary, cmap='gray')
        # ax2[1].set_title('binary')

        # ax2[2].imshow(clean, cmap='gray')
        # ax2[2].set_title('clean')


        fig, ax = plt.subplots(ncols=3, nrows=2, figsize=(12, 5), sharex=True, sharey=True)
        ax = ax.flatten()
        ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 40000)
        # ax[0].imshow(img_of_interest, cmap='gray', vmin=0, vmax = 1000)
        ax[0].set_title('Original')

        ax[1].imshow(denoise, cmap='gray')
        ax[1].set_title('denoise')



        ax[2].imshow(binary, cmap='gray')
        ax[2].set_title('Thresholded')


        ax[3].imshow(clean, cmap='gray')
        ax[3].set_title('Thresholded & Cleaned')

        # ax[4].imshow(distance, cmap='viridis')
        # ax[4].set_title('Watershed distance')

        ax[3].imshow(labels_ws, cmap='nipy_spectral')
        ax[3].set_title('Watershed Segmentationnn')




        # ax[4].imshow(labels_ws_cleaned, cmap='nipy_spectral')
        # ax[4].set_title('Watershed Segmentation cleaned')

        ax[5].imshow(mask, cmap='nipy_spectral')
        ax[5].set_title('Final Result')

        plt.axis('off')
        plt.tight_layout()
        # plt.show()

    return coords

def get_coords_onechannel(image_filename, signal_name):

    if signal_name == 'yfp':

        # image = tiff.imread(image_filename) 
        # n_stacks, _, _, _ = image.shape
        # del image
        # coords = []
        # for stack_index in range(n_stacks):
        #     coords.append(process_eYFP_onestack(image_filename, stack_index))
        # coords = np.concatenate(coords,axis=0)

        coords = process_eYFP_onestack(image_filename, None)


    elif signal_name == 'nr4a2':
        coords = process_nr4a2_onestack(image_filename)
    return coords

def get_coords_OneAnimal_OnePosition(animal, position, warped=False):
    genotype = get_genotype(animal)
    dirname = f"{precompute_dir}/raw_detection"
    if warped :
        dirname = f"{precompute_dir}/warped_detection"
    if not os.path.exists(dirname):
        os.makedirs(dirname)
    yfp_filename = f"{dirname}/{animal}_{position}_yfp.npy"
    nr4a2_filename = f"{dirname}/{animal}_{position}_nr4a2.npy"

    if os.path.exists(yfp_filename) and os.path.exists(nr4a2_filename):
        yfp_coords = np.load(yfp_filename)
        nr4a2_coords = np.load(nr4a2_filename)
        return yfp_coords, nr4a2_coords


    image_filename = get_image_filename(position, animal)
    yfp_coords = get_coords_onechannel(image_filename, 'yfp')
    nr4a2_coords = get_coords_onechannel(image_filename, 'nr4a2')

    if warped :
        boundaries_filename = get_boundaries_filename(position)

        with Image.open(image_filename) as img:
            info = img.info
            pixel_per_um = info['resolution']
        del img

        src_points, dst_points = get_landmarks(position, animal, direction = 'slice_to_allen')
        print('Need to correct tiff point that are in um. Biologic Images convert tiff image in micron, so need to get back to pixels. But Atlas png is in pixels')
        for i in range(2):    #Need to correct tiff point that are in um
            src_points[:,i] =  src_points[:,i] * pixel_per_um[i]
        yfp_coords =warp_coordinates(yfp_coords, src_points, dst_points, kernel='thin_plate_spline')
        nr4a2_coords =warp_coordinates(nr4a2_coords, src_points, dst_points, kernel='thin_plate_spline')
    np.save(yfp_filename, yfp_coords)
    np.save(nr4a2_filename, nr4a2_coords)

    return yfp_coords, nr4a2_coords

def warp_coordinates(coords, src_points, dst_points, kernel='thin_plate_spline'):
    from scipy.interpolate import RBFInterpolator


    rbf_x = RBFInterpolator(src_points,  dst_points[:, 0], kernel=kernel)
    rbf_y = RBFInterpolator(src_points,  dst_points[:, 1], kernel=kernel)

    # rbf_x = RBFInterpolator(dst_points,  src_points[:, 0], kernel=kernel)
    # rbf_y = RBFInterpolator(dst_points,  src_points[:, 1], kernel=kernel)


    warped_x = rbf_x(coords)
    warped_y = rbf_y(coords)

    return np.stack([warped_x, warped_y], axis=1)


def get_coords_OnePosition(animals, position):

    all_YFP_coords = []
    all_nr4a2_coords = []

    for animal in animals :
        try :
            YFP_coords, nr4a2_coords =get_coords_OneAnimal_OnePosition(animal, position, warped=True)  ###warping is mandatory to merge cells from different animals
            all_YFP_coords.append(YFP_coords)
            all_nr4a2_coords.append(nr4a2_coords)
        except:
            print(f'Cannot get data for {animal} {position}')
    all_YFP_coords = np.concatenate(all_YFP_coords,axis=0)
    all_nr4a2_coords = np.concatenate(all_nr4a2_coords,axis=0)
    return  all_YFP_coords, all_nr4a2_coords


def check_one_slice_detection(animal_name, position):
    YFP_coords, nr4a2_coords =get_coords_OneAnimal_OnePosition(animal_name, position, warped=True)  ###warping is mandatory to merge cells from different animals
    YFP_coords = YFP_coords[np.sum(np.isnan(YFP_coords),axis=1)==0,:]
    nr4a2_coords = nr4a2_coords[np.sum(np.isnan(nr4a2_coords),axis=1)==0,:]
    boundaries = get_boundaries(position, output='lines')

    image_filename = get_image_filename(position, animal_name)
    print(image_filename)

    fig, axs = plt.subplots(ncols=3, sharex=True, sharey = True)
    ax = axs.flatten()
    lims= []
    for i in range(ax.size):
        for boundary in boundaries :
            lims.append(boundary.flatten())
            ax[i].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)  # Plot each contour as a line   
            ax[i].set_aspect('equal')
    ax[0].scatter(nr4a2_coords[:,0], nr4a2_coords[:,1], color = 'red', s = 5, alpha =.3)
    ax[1].scatter(YFP_coords[:,0], YFP_coords[:,1], color = 'green', s = 5)
    ax[2].scatter(nr4a2_coords[:,0], nr4a2_coords[:,1], color = 'red', alpha = .3, s = 5)
    ax[2].scatter(YFP_coords[:,0], YFP_coords[:,1], color = 'green', s = 5)
    ax[0].invert_yaxis()
    ax[1].invert_yaxis()
    ax[2].invert_yaxis()
    lims = np.concatenate(lims)
    lim = np.max(lims)
    ax[0].set_xlim(0,lim)
    ax[0].set_ylim(lim,0)


def plot_aligned_scatter(animal_names, position, plot=False):

    YFP_coords, nr4a2_coords = get_coords_OnePosition(animal_names, position)
    YFP_coords = YFP_coords[np.sum(np.isnan(YFP_coords),axis=1)==0,:]
    nr4a2_coords = nr4a2_coords[np.sum(np.isnan(nr4a2_coords),axis=1)==0,:]
    boundaries = get_boundaries(position, output='lines')
    if plot :
        fig, axs = plt.subplots(ncols=2,nrows=2, sharex=True, sharey = True)
        ax = axs.flatten()
        lims= []
        for i in range(ax.size):
            for boundary in boundaries :
                lims.append(boundary.flatten())
                ax[i].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)  # Plot each contour as a line   
                ax[i].set_aspect('equal')
        ax[0].scatter(nr4a2_coords[:,0], nr4a2_coords[:,1], color = 'red', s = 5, alpha =.3)
        ax[1].scatter(YFP_coords[:,0], YFP_coords[:,1], color = 'green', s = 5)
        ax[2].scatter(nr4a2_coords[:,0], nr4a2_coords[:,1], color = 'red', alpha = .3, s = 5)
        ax[2].scatter(YFP_coords[:,0], YFP_coords[:,1], color = 'green', s = 5)
        ax[0].invert_yaxis()
        ax[1].invert_yaxis()
        ax[2].invert_yaxis()
        lims = np.concatenate(lims)
        lim = np.max(lims)
        ax[0].set_xlim(0,lim)
        ax[0].set_ylim(lim,0)


    xmin = np.min(nr4a2_coords[:,0])
    xmax = np.max(nr4a2_coords[:,0])
    ymin = np.min(nr4a2_coords[:,1])
    ymax = np.max(nr4a2_coords[:,1])
    amplitude = max(ymax-ymin, xmax-xmin)
    x_bins = np.arange(xmin,xmax,int(amplitude/1000))
    y_bins = np.arange(ymin,ymax,int(amplitude/1000))

    yfp_mapp, _, _ = np.histogram2d(YFP_coords[:,0], YFP_coords[:,1], bins=[x_bins, y_bins])
    nr4a2_mapp, _, _ = np.histogram2d(nr4a2_coords[:,0], nr4a2_coords[:,1], bins=[x_bins, y_bins])
    yfp_mapp = ndimage.gaussian_filter(yfp_mapp, sigma=10)
    nr4a2_mapp = ndimage.gaussian_filter(nr4a2_mapp, sigma=10)
    yfp_mapp =  yfp_mapp.T
    nr4a2_mapp =  nr4a2_mapp.T
    yfp_mapp /= np.sum(yfp_mapp)
    nr4a2_mapp /= np.sum(nr4a2_mapp)
    
    extent = (xmin,xmax, ymin, ymax)
    if plot:
        fig, ax = plt.subplots(ncols=2, sharex=True, sharey=True)
        ax[0].imshow(nr4a2_mapp, origin = 'lower', extent = extent)
        ax[1].imshow(yfp_mapp, origin = 'lower', extent = extent)
        for i in range(ax.size):
            for boundary in boundaries :
                ax[i].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)  # Plot each contour as a line  
        ax[0].invert_yaxis()  
        ax[0].set_xlim(0,lim)
        ax[0].set_ylim(lim,0)
    return yfp_mapp, nr4a2_mapp, extent, boundaries, YFP_coords, nr4a2_coords


def plot_compare_genotypes(genotypes, position):
    genoname = '_'.join(genotypes)
    saving_folder = f'{figure_dir}/comparative_mapps/{genoname}/{position}/'
    if not os.path.exists(saving_folder):
        os.makedirs(saving_folder)

    if position == '348_3d':
        x1, x2 = 600, 1000
        y1, y2 = 600, 1400
    elif position == '316_3d':
        x1, x2 = 2600, 4600
        y1, y2 = 3000, 5600

    level_percentile = 98

    N = len(genotypes)
    fig2, ax2 = plt.subplots()
    fig, ax = plt.subplots(ncols=N+1, sharex=True, sharey=True)
    fig.suptitle('YFP')
    color_cycle = iter(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    for g, genotype in enumerate(genotypes):
        color = next(color_cycle)
        animal_names = animal_names_dict[genotype]
        yfp_mapp, _, extent, boundaries, YFP_coords, nr4a2_coords = plot_aligned_scatter(animal_names, position)
        ax2.scatter(YFP_coords[:,0], YFP_coords[:,1], s = 5, label=genotype)
        ax[g].imshow(yfp_mapp, origin = 'lower', extent = extent)
        for boundary in boundaries :
            ax[g].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)
            ax2.plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)
            if g ==0 :
                ax[N].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)
        ax[g].set_title(genotype)
        
        t_min = 0
        level = np.percentile(yfp_mapp[yfp_mapp>t_min].flatten(), q=level_percentile)
        contours = skimage.measure.find_contours(yfp_mapp, level)
        min_contour_length = 10  # Define the minimum length to keep a contour
        contours =  [c for c in contours if len(c) > min_contour_length]
        for contour in contours:
            # contour coordinates are in (row, col) index space, map to extent
            x = np.interp(contour[:,1], [0, yfp_mapp.shape[1]-1], [extent[0], extent[1]])
            y = np.interp(contour[:,0], [0, yfp_mapp.shape[0]-1], [extent[2], extent[3]])
            ax[N].fill(x, y, color=color, alpha=0.4)  # shaded area
            ax[N].plot(x, y, color=color, linewidth=1.5)  # contour line
    ax[N].set_aspect('equal')
    ax2.invert_yaxis()  
    ax2.set_aspect('equal')

    ax2.legend()  
    ax[0].set_xlim(x1, x2)
    ax[0].set_ylim(y1, y2)
    ax[0].invert_yaxis()  

    for ext in ['svg', 'png', 'pdf']:
        fname = f'{saving_folder}/{position}_yfp.{ext}'
        fig.savefig(fname)



    color_cycle = iter(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    fig, ax = plt.subplots(ncols=N+1, sharex=True, sharey=True)
    fig.suptitle('Nr4a2')
    for g, genotype in enumerate(genotypes):
        animal_names = animal_names_dict[genotype]
        color = next(color_cycle)

        _, nr4a2_mapp, extent, boundaries, _, _ = plot_aligned_scatter(animal_names, position)

        t_min = 0
        level = np.percentile(nr4a2_mapp[nr4a2_mapp>t_min].flatten(), q=level_percentile)
        contours = skimage.measure.find_contours(nr4a2_mapp, level)
        min_contour_length = 10  # Define the minimum length to keep a contour
        contours =  [c for c in contours if len(c) > min_contour_length]
        for contour in contours:
            # contour coordinates are in (row, col) index space, map to extent
            x = np.interp(contour[:,1], [0, nr4a2_mapp.shape[1]-1], [extent[0], extent[1]])
            y = np.interp(contour[:,0], [0, nr4a2_mapp.shape[0]-1], [extent[2], extent[3]])
            ax[N].fill(x, y, color=color, alpha=0.4)  # shaded area
            ax[N].plot(x, y, color=color, linewidth=1.5)  # contour line

        ax[g].imshow(nr4a2_mapp, origin = 'lower', extent = extent)
        for boundary in boundaries :
            ax[g].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)
            if g ==0 :
                ax[N].plot(boundary[:,0, 0], boundary[:,0, 1], color='k', alpha = .5)
        ax[g].set_title(genotype)
    ax[N].set_aspect('equal')
    ax[0].set_xlim(x1, x2)
    ax[0].set_ylim(y1, y2)
    ax[0].invert_yaxis()  

    for ext in ['svg', 'png', 'pdf']:
        fname = f'{saving_folder}/{position}_nr4a2.{ext}'
        fig.savefig(fname)




if  __name__ == "__main__":




    vglut_animal_names = ['vglut12707_left', 'vglut12708_left', 'vglut12709_left',
                          'vglut12707_right', 'vglut12708_right', 'vglut12709_right',]
    smim_animal_names =     ['smim12547_left', 'smim12548_left', 'smim12552_left', 'smim12553_left',
                            'smim12547_right', 'smim12548_right', 'smim12552_right', 'smim12553_right']
    tg_animal_names =     ['tg12711_left', 'tg12714_left', 'tg12712_left', 'tg12713_left',
                            'tg12711_right', 'tg12714_right', 'tg12712_right', 'tg12713_right']
    oxtr_animal_names =     ['oxtr12531_left', 'oxtr12530_left', 'oxtr12532_left', 'oxtr12533_left',
                            'oxtr12531_right', 'oxtr12530_right', 'oxtr12532_right', 'oxtr12533_right']


    CLA_animal_names = [          'vglut12707_left', 'vglut12708_left', 'vglut12709_left',
                          'vglut12707_right', 'vglut12708_right', 'vglut12709_right',
                          'smim12547_left', 'smim12548_left', 'smim12552_left', 'smim12553_left',
                            'smim12547_right', 'smim12548_right', 'smim12552_right', 'smim12553_right',
                        'tg12711_left', 'tg12714_left', 'tg12712_left', 'tg12713_left',
                          'tg12711_right', 'tg12714_right', 'tg12712_right', 'tg12713_right',]
    
    shell_animal_names = ['social_syt32_left', 'social_syt32_right', 'social_syt44_left', 'social_syt44_right', 'social_syt50_left', 'social_syt50_right',
                          'social_syt53_left', 'social_syt53_right', 'social_syt56_left', 'social_syt56_right',
                        'oxtr12531_left', 'oxtr12530_left', 'oxtr12532_left', 'oxtr12533_left',
                          'oxtr12531_right', 'oxtr12530_right', 'oxtr12532_right', 'oxtr12533_right']
    
    position = ['348_3d', '316_3d']

    animal_names_dict = {
        'shell': ['social_syt32_left', 'social_syt32_right', 'social_syt44_left', 'social_syt44_right', 'social_syt50_left', 'social_syt50_right',
                          'social_syt53_left', 'social_syt53_right', 'social_syt56_left', 'social_syt56_right',
                        'oxtr12531_left', 'oxtr12530_left', 'oxtr12532_left', 'oxtr12533_left',
                          'oxtr12531_right', 'oxtr12530_right', 'oxtr12532_right', 'oxtr12533_right',

                          ],
        'CLA' : [          'vglut12707_left', 'vglut12708_left', 'vglut12709_left',
                          'vglut12707_right', 'vglut12708_right', 'vglut12709_right',
                          'smim12547_left', 'smim12548_left', 'smim12552_left', 'smim12553_left',
                            'smim12547_right', 'smim12548_right', 'smim12552_right', 'smim12553_right',
                        'tg12711_left', 'tg12714_left', 'tg12712_left', 'tg12713_left',
                          'tg12711_right', 'tg12714_right', 'tg12712_right', 'tg12713_right',
                            ],


        'syt': ['social_syt32_left', 'social_syt32_right', 'social_syt44_left', 'social_syt44_right', 'social_syt50_left', 'social_syt50_right',
                          'social_syt53_left', 'social_syt53_right', 'social_syt56_left', 'social_syt56_right',
                          ],
        'smim2':  [          'smim12547_left', 'smim12548_left', 'smim12552_left', 'smim12553_left',
                            'smim12547_right', 'smim12548_right', 'smim12552_right', 'smim12553_right'],

        'vglut2': [          'vglut12707_left', 'vglut12708_left', 'vglut12709_left',
                          'vglut12707_right', 'vglut12708_right', 'vglut12709_right',],

        'tg61': [          'tg12711_left', 'tg12714_left', 'tg12712_left', 'tg12713_left',
                          'tg12711_right', 'tg12714_right', 'tg12712_right', 'tg12713_right'],

        'oxtr': [          'oxtr12531_left', 'oxtr12530_left', 'oxtr12532_left', 'oxtr12533_left',
                          'oxtr12531_right', 'oxtr12530_right', 'oxtr12532_right', 'oxtr12533_right'],
    }

    animal = 'syt44_right'
    position = '348_3d'
    # position = '316_3d'
    
    for genotype in animal_names_dict:
        plot_aligned_scatter(animal_names_dict[genotype], '348_3d', plot=True)
        plot_aligned_scatter(animal_names_dict[genotype], '316_3d', plot=True)


    # plot_compare_genotypes(['syt17', 'CLA'], '348_3d')
    # plot_compare_genotypes(['syt17', 'CLA'], '316_3d')
    # plot_compare_genotypes(['syt17', 'CLA'], '316_3d')

    # plot_compare_genotypes(['shell', 'CLA'], '348_3d')
    # plot_compare_genotypes(['shell', 'CLA'], '316_3d')

    # plot_compare_genotypes(['syt', 'oxtr'], '348_3d')
    # plot_compare_genotypes(['syt', 'oxtr'], '316_3d')

    # plot_compare_genotypes(['smim2', 'vglut2','tg61',], '348_3d')
    # plot_compare_genotypes(['smim2', 'vglut2','tg61'], '316_3d')

    # plot_compare_genotypes(['syt', 'oxtr','smim2', 'vglut2','tg61',], '348_3d')
    # plot_compare_genotypes(['syt', 'oxtr','smim2', 'vglut2','tg61'], '316_3d')


    # for animal_name in shell_animal_names:
    #     print(animal_name)
    #     try:
    #         check_one_slice_detection(animal_name, position)
    #         plt.show()
    #     except:
    #         print('error')
    # plot_aligned_scatter(shell_animal_names, '316_3d')

    # YFP_coords, nr4a2_coords = get_coords_OneAnimal_OnePosition(animal, position, warped=True)
   
    # image_filename = "C:/Users/juventin/Desktop/RabV_test/12311_02_s12.tif"
    # image_filename = "C:/Users/juventin/Desktop/RabV_test/12311_02_s05.tif"
    # image_filename = "C:/Users/juventin/Desktop/RabV_test/12311_01_s07.tif"
    image_filename = 'E:/Maxime/CoreShell_infection_mapps/data_yfp/vglut2/vglut12708_left/316/316-vglut12708_left.tif'
    image_filename = 'E:/Maxime/CoreShell_infection_mapps/data_yfp/vglut2/vglut12708_right/316/316-vglut12708_right.tif'
    # image_filename = 'E:/Maxime/CoreShell_infection_mapps/data_yfp/syt17/social_syt32_left/316/316-social_syt32_left.tif'
    # image_filename = 'E:/Maxime/CoreShell_infection_mapps/data_yfp/syt17/social_syt56_left/348/348-social_syt56_left.tif'
    channel = 1
    # image_filename = 'E:/Maxime/CoreShell_infection_mapps/data_yfp//syt17/social_syt32_left/348/348-social_syt32_left.tif'
    # process_onechannel_onestack(image_filename, 1, 1, True)
    # process_onechannel_onestack(image_filename, 2, 1, True)
    # process_onechannel_onestack(image_filename, 0, 1, True)
    # process_onechannel_onestack(image_filename, 2, 1)
    # process_onechannel_onestack(image_filename, channel, 4)
    # process_onechannel_onestack(image_filename, channel, 9)
    # for animal in oxtr_animal_names :
    #     # try :
    #         image_filename = get_image_filename(position, animal)
    #         if os.path.exists(image_filename):
    #         # for i in [0,1,2] :
    #         # process_nr4a2_onestack(image_filename, plotting=True)
    #             process_eYFP_onestack(image_filename, None, plotting=True)
    #             plt.show()
    #     # except:
        #     print(f'Cannot get data for {animal} {position}')

    plt.show()
