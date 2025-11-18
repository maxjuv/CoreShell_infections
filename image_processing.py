
from configuration import *
import matplotlib.pyplot as plt
from tools import *
from deformation_tools import *
from skimage import io, feature, morphology, measure

from PIL import Image
import cv2

from scipy.stats import mannwhitneyu
import matplotlib as mpl
mpl.use('qtagg')

# image_dir = 'C:/Users/Maxime/Desktop/data_for_python/'
image_dir = os.path.dirname(__file__)
images = []

save_transient = False
# save_transient = True





##### https://scikit-image.org/docs/stable/auto_examples/edges/plot_ridge_filter.html#id5     Info on ridge enhancement
def process_image(image_filename, infection_mask=None): 
    # print('Need to retrieve pixel to um conversion .... TODO')



    img = io.imread(image_filename)#*-1
    if img.dtype != 'float32':
        img = img.astype('float32')

    # Load the TIFF file
    with Image.open(image_filename) as img2:
        info = img2.info
        pixel_per_um = float(info['resolution'][0])

    sigma = 30
    smooth = get_local_gaussian(img, sigma=sigma)
    if infection_mask is not None:
        cropped = img[infection_mask[0,:,:]]
        m = np.nanmean(cropped)
        s = np.nanstd(cropped)
        threshold = m + 2*s
        print(threshold)
    else :
        threshold = 200
    print(threshold)
    processed = (smooth>threshold) 

    cleaned_processed = morphology.remove_small_objects(processed, min_size=15)

    cleaned_processed = cleaned_processed.astype('float32')




    # # # # # # # del denoise
    # fig3,ax3 = plt.subplots()
    # count, bins = np.histogram(ridge[ridge<0], bins = 5000)
    # ax3.plot(bins[:-1], count/np.sum(count))
 

    fig, ax = plt.subplots(ncols=3, sharex=True, sharey=True)
    ax[0].imshow(img)
    ax[1].imshow(smooth)
    # ax[2].imshow(processed)
    ax[2].imshow(cleaned_processed)
    # plt.show()


    del img, smooth
    return cleaned_processed



def get_ROIs_warped_to_slice(position, area_names, animal_name, image_filename_helper ):
    
    warped_ROIs = []
    try : 
        print(f'trying to get mask for {animal_name} at {position}')
        for area_name in area_names:
            # warped_ROI_filename = image_filename_helper[:-4] + f'warped_mask_{area_name}_{position}.tif'
            genotype = get_genotype(animal_name)
            warped_dir =  f'{precompute_dir}/warped_roi/{genotype}/{animal_name}/{position}/'
            warped_ROI_filename = f'{warped_dir}/{position}-{animal_name}_warped_mask_{area_name}.tif'
            warped_ROIs.append(io.imread(warped_ROI_filename)[np.newaxis,:,:])
        warped_ROIs = np.concatenate(warped_ROIs)
            

    except :
        print(f'Could not get mask{animal_name} at {position}')
        print('Warping them...')
    # if 1:
        with Image.open(image_filename_helper) as img:
            info = img.info
            pixel_per_um = info['resolution']
            output_resolution = img.size[::-1]  ## PIL size is transposed compared to Skimage.io

        ROIs = []
        for area_name in area_names:
            roi_filename = get_roi_filename(position, area_name)
            roi = io.imread(roi_filename)
            gray = 255-cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) 
            ROIs.append(gray)


        src_points, dst_points = get_landmarks(position, animal_name, direction = 'allen_to_slice')
        print('Need to correct tiff point that are in um')
        for i in range(2):
            dst_points[:,i] =  dst_points[:,i] * pixel_per_um[i]



        # print('apply TPS transform')
        warped_ROIs = get_tps_warped_images(ROIs, src_points, dst_points, output_resolution)
        # warped_mask = warped_gray>200
        for a, area_name in enumerate(area_names):
            warped_dir =  f'{precompute_dir}/{genotype}/{animal_name}/{position}/'
            if not os.path.exists(warped_dir):
                os.makedirs(warped_dir)
            # warped_ROI_filename = image_filename_helper[:-4] + f'warped_mask_{area_name}_{position}.tif'
            warped_ROI_filename = f'{warped_dir}/{position}-{animal_name}_warped_mask_{area_name}.tif'
            io.imsave(warped_ROI_filename, warped_ROIs[a,:,:])
        # fig, ax = plt.subplots(ncols = 2, nrows = 2)#, sharex=True, sharey=True)
        # ax[0,0].imshow(gray)
        # ax[0,1].imshow(mask)
        # fig2, ax2 = plt.subplots(ncols = 2)
        # ax2[0].scatter(src_points[:,0], src_points[:,1])
        # ax2[1].scatter(dst_points[:,0], dst_points[:,1])
        # ax[0,0].scatter(src_points[:,0], src_points[:,1])
        # ax[1,0].imshow(warped_gray)
        # ax[1,1].imshow(warped_mask)
        # plt.show()

    return warped_ROIs



def warp_image_to_allen(position, animal_name ):

    boundaries_filename_filename = get_boundaries_filename(position)

    image_filename = get_image_filename(position, animal_name)
    genotype = get_genotype(animal_name)
    warped_dir =  f'{precompute_dir}/warped_img/{genotype}/{animal_name}/{position}/'
    warped_image_filename = f'{warped_dir}/{position}-{animal_name}_warped.tif'
    # warped_image_filename = image_filename[:-4] + f'_warped_{position}.tif'
    print(warped_image_filename)
    if os.path.exists(warped_image_filename):
        warped_processed_img = io.imread(warped_image_filename)
        warped_processed_img = warped_processed_img.astype('float32')

    else :
        

        slice_gray = get_ROIs_warped_to_slice(position, ['InfectionMask'], animal_name, image_filename )
        infection_mask = slice_gray>200
        processed_img = process_image(image_filename, infection_mask)
        with Image.open(image_filename) as img:
            info = img.info
            pixel_per_um = info['resolution']
        del img

        src_points, dst_points = get_landmarks(position, animal_name, direction = 'slice_to_allen')
        print('Need to correct tiff point that are in um')
        for i in range(2):
            src_points[:,i] =  src_points[:,i] * pixel_per_um[i]

        with Image.open(boundaries_filename_filename) as img:
            info = img.info
            output_resolution = img.size[::-1]  ## PIL size is transposed compared to Skimage.io
            # scaling = 50
            # widht = int(output_resolution[0]*50/100)
            # height = int(output_resolution[1]*50/100)
            # low_output_resolution = (widht, height)
            # low_res_src_points = src_points*50/100
            # low_res_dst_points = dst_points*50/100
            # low_res_img = cv2.resize(processed_img, low_output_resolution, interpolation=cv2.INTER_AREA)
            # print(output_resolution, low_output_resolution)

        # del img


        # fig,ax = plt.subplots(ncols=2)
        # ax[0].imshow(processed_img)
        # ax[0].scatter(src_points[:,0], src_points[:,1])
        # boundaries = io.imread(boundaries_filename_filename)
        # boundaries = 255-cv2.cvtColor(boundaries, cv2.COLOR_BGR2GRAY) 
        # ax[1].imshow(boundaries)
        # ax[1].scatter(dst_points[:,0], dst_points[:,1])
        # plt.show()
        warped_processed_img = get_tps_warped_images(processed_img, src_points, dst_points, output_resolution)[0,:,:]
        if not os.path.exists(warped_dir):
            os.makedirs(warped_dir)
        io.imsave(warped_image_filename, warped_processed_img)

        # warped_processed_img = get_tps_warped_images(low_res_img, low_res_src_points, low_res_dst_points, low_output_resolution)[0,:,:]
        # warped_processed_img = cv2.resize(warped_processed_img, output_resolution[::-1])
        del processed_img
    return warped_processed_img

def get_boundaries(position, output='lines'):
    boundaries_filename_filename = get_boundaries_filename(position)
    boundaries = io.imread(boundaries_filename_filename)
    boundaries_gray = cv2.cvtColor(boundaries, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(boundaries_gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if output =='lines':
        del boundaries
        return contours
    
    elif output =='image':    
        image_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        overlay = np.zeros_like(image_rgb)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 40)  # Red color, thickness 40
        del boundaries, contours, image_rgb
        return overlay



def get_average_maps(position, animal_names, smoothing=20):
    local_animal_names = animal_names.copy()
    boundaries_filename_filename = get_boundaries_filename(position)
    with Image.open(boundaries_filename_filename) as img:
        info = img.info
        output_resolution = img.size[::-1]


    images = np.zeros((len(local_animal_names), output_resolution[0], output_resolution[1]))
    slice_gray =   io.imread(f'{ROI_dir}/{position}/{position}_SliceMask.png')
    slice_gray = 255-cv2.cvtColor(slice_gray, cv2.COLOR_BGR2GRAY) 
    slice_mask = slice_gray>200
    
    n_img = len(local_animal_names)


    for a, animal_name in enumerate(local_animal_names):
        print(animal_name)
        img = warp_image_to_allen(position, animal_name )


        img[~slice_mask] = np.NaN

        images[a,:,:] = img
        # smooth = smooth/np.nansum(smooth)
        # smooth2 = smooth2/np.nansum(smooth2)

        del img
    avg = np.nanmean(images, axis =0)
    std = np.nanstd(images, axis =0)

    del images, 
    fig, ax =plt.subplots()
    ax.imshow(avg, vmax=.5)

    boundaries=get_boundaries(position)
    # ax.imshow(overlay, alpha = .3)
    genotype = get_genotype(animal_name)
    for boundary in boundaries :
        ax.plot(boundary[:,0, 0], boundary[:,0, 1], color='white', alpha = .5)  # Plot each contour as a line    ax.plot()
    fig.suptitle(f'{genotype} n = {n_img}')
    fdir = f'{figure_dir}/{genotype}/'
    if not os.path.exists(fdir):
        os.makedirs(fdir)

    plt.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False, labelbottom=False, labelleft=False)

    # Disable the axis box (spines)
    ax = plt.gca()  # Get the current axis
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    fname = fdir+f'AVG_{genotype}_{position}.svg'
    fig.savefig(fname)
    fname = fdir+f'AVG_{genotype}_{position}.pdf'
    fig.savefig(fname)

    # fig, ax =plt.subplots()
    # ax.imshow(std, vmax=.1)
    # boundaries=get_boundaries(position)
    # # ax.imshow(overlay, alpha = .3)
    # for boundary in boundaries :
    #     ax.plot(boundary[:,0, 0], boundary[:,0, 1], color='white', alpha = .5)  # Plot each contour as a line    ax.plot()
    # fname = fdir+f'STD_{genotype}_{position}.svg'
    # fig.savefig(fname, dpi =300)
    # plt.show()
    return avg, boundaries



if  __name__ == "__main__":

    scale_for_allen_mask = 2762/6600 #um/pxl

    shell_animal_names = ['syt10', 'syt30', 'syt48', 'syt55_left', 'syt56_left', 'syt56_right', 'syt63_right', 'syt69_left', 'syt69_right']
    oxtr_animal_names = ['oxtr12_left', 'oxtr13_left', 'oxtr12_right', 'oxtr13_right', ]
    ghost_animal_names = ['ghost21', 'ghost29', 'ghost32', 'ghost36_left', 'ghost36_left', 'ghost43_left', 'ghost43_left']
    vglut_animal_names = ['vglut86', 'vglut98', 'vglut68_left', 'vglut68_right', 'vglut69_left', 'vglut69_right']
    merge_animal_names = ghost_animal_names + vglut_animal_names

    position = '348_3d'



    oxtr_avg, boundaries =  get_average_maps(position, oxtr_animal_names)
    shell_avg, boundaries = get_average_maps(position, shell_animal_names)
    # get_average_maps(position, ghost_animal_names)
    # get_average_maps(position, vglut_animal_names)
    CLA_avg, boundaries = get_average_maps(position, merge_animal_names)

    pairs = [(CLA_avg,shell_avg), (CLA_avg,oxtr_avg), (shell_avg,oxtr_avg)]
    pair_names = [('CLA','shell'), ('CLA','oxtr'), ('shell','oxtr')]
    for pair, names in zip(pairs, pair_names):

        x = np.arange(shell_avg.shape[1])
        y = np.arange(shell_avg.shape[0])
        lim = np.max(shell_avg.shape)
        X, Y = np.meshgrid(x, y)
        fig , axf = plt.subplots()

        for boundary in boundaries :
            axf.plot(boundary[:,0, 0], shell_avg.shape[0]-boundary[:,0, 1], color='k') 

        flipped_0_avg = pair[0][::-1, :]
        flipped_1_avg = pair[1][::-1, :]
        contour2 = axf.contourf(flipped_0_avg, levels=np.array([.3,1.]), cmap='Reds', alpha=.7, label = names[0])
        contour1 = axf.contourf(flipped_1_avg, levels=np.array([.3,1.]), cmap='Blues', alpha=.7, label = names[1])
        axf.set_xlim(-200, lim+200)
        axf.set_ylim(-200, lim+200)
        # axf.set_xlim(x[0]-200, x[-1]+200)
        # axf.set_ylim(y[0]-200, y[-1]+200)

        # contour1 = ax.contourf(shell_avg.T, levels=3, cmap='Blues', alpha=.3)
        # contour2 = ax.contourf(CLA_avg.T, levels=3, cmap='Reds', alpha=.3)


        plt.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False, labelbottom=False, labelleft=False)

        # Disable the axis box (spines)
        axf = plt.gca()  # Get the current axis
        axf.spines['top'].set_visible(False)
        axf.spines['right'].set_visible(False)
        axf.spines['bottom'].set_visible(False)
        axf.spines['left'].set_visible(False)

        axf.legend()
        fdir = f'{figure_dir}/'
        if not os.path.exists(fdir):
            os.makedirs(fdir)
        fname = fdir+f'AVG_overlay_{position}_{names[0]}_{names[1]}.svg'
        fig.savefig(fname)
        fname = fdir+f'AVG_overlay_{position}_{names[0]}_{names[1]}.pdf'
        fig.savefig(fname)

    # img='E:/Maxime/CoreShell_infection_mapps/data/oxtr/oxtr13_left/348/348-oxtr13_left.tif'
    # process_image(img, infection_mask=None)

    plt.show()
 


