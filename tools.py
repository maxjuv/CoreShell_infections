from configuration import *
import pandas as pd
from skimage import io



def get_genotype(animal_name):
    known_genotypes = ['syt', 'oxtr', 'vglut', 'tg', 'smim']
    edited_genotypes_dict = {   'syt' : 'syt17', 
                                'oxtr' : 'oxtr', 
                                'smim' : 'smim32', 
                                'vglut' : 'vglut2', 
                                'tg' : 'tg61'}
    animal_name = animal_name.lower()
    for genotype in known_genotypes:
        if genotype in animal_name:
            return edited_genotypes_dict[genotype]

def get_roi_filename(position, area_name):
    f =  f'{ROI_dir}/{position}/{position}_{area_name}.png'
    assert os.path.exists(f), print(f'ROI does not exists, here :{f}')
    return f

def get_depth_profile_landmarks_filename(position, area_name):
    # f =  f'{ROI_dir}/{position}/{position}_{area_name}.csv'
    f =  f'{ROI_dir}/{position}/{position}_center.csv'
    assert os.path.exists(f), print(f'ROI does not exists, here :{f}')
    return f

def get_boundaries_filename(position):
    f =  f'{ROI_dir}/{position}/{position}_boundaries.png'
    assert os.path.exists(f), print(f'ROI does not exists, here :{f}')
    return f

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


def get_image_filename(position, animal_ID):
    split = animal_ID.split('_')
    img_position = position.split('_')[0]
    genotype = get_genotype(animal_ID)
    # genotype = get_genotype(split[0])
    f = f'{data_dir}/{genotype}/{animal_ID}/{img_position}/{img_position}-{animal_ID}.tif'
    if not os.path.exists(f):
        print(f'Image {f} not found')
    return f

def get_landmarks(position, animal_ID, direction = 'allen_to_slice'):
    split = direction.split('_')
    reverse_direction = f'{split[-1]}_to_{split[0]}'
    img_position = position.split('_')[0]
    split = animal_ID.split('_')
    genotype = get_genotype(animal_ID)
    # genotype = get_genotype(split[0])
    f = f'{data_dir}/{genotype}/{animal_ID}/{img_position}/{position}_landmarks_{direction}.csv'
    f_reverse = f'{data_dir}/{genotype}/{animal_ID}/{img_position}/{position}_landmarks_{reverse_direction}.csv'
    if not os.path.exists(f) and not os.path.exists(f_reverse) :
        print(f'no landmarks found in here : {f} and {f_reverse}')
        exit()

    elif os.path.exists(f):
        landmarks = pd.read_csv(f, index_col=0)
        src = np.vstack((landmarks.iloc[:,1],landmarks.iloc[:,2]))
        dst = np.vstack((landmarks.iloc[:,3],landmarks.iloc[:,4]))

    elif not os.path.exists(f) and os.path.exists(f_reverse) :
        reverse_landmarks = pd.read_csv(f_reverse, index_col=0)
        # new_column_order = [0, 3, 4, 1, 2]  # Adjust this if you have more columns
        # # Reorder the DataFrame columns
        # landmarks = reverse_landmarks.iloc[:, new_column_order]
        dst = np.vstack((reverse_landmarks.iloc[:,1],reverse_landmarks.iloc[:,2]))
        src = np.vstack((reverse_landmarks.iloc[:,3],reverse_landmarks.iloc[:,4]))
    return src.T, dst.T







if  __name__ == "__main__":
    print('a')
    get_landmarks('384', 'syt12_left')




