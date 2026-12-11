import os
import copy
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from preprocessing.filtering_interpolation.signal_postprocessing import replace_missing
from itertools import chain
from preprocessing.missing_gaps_stats import import_data
from preprocessing.filtering_interpolation.signal_postprocessing import lin_interp_threshold

from config.paths import SWAPPING_LOG_PATH
from config.settings import SKELETON_JOINT_COUNT
from config.paths import EXTRACTED_2D_DIR, SWAPPED_2D_DIR as dst_dir
from preprocessing.settings import DYAD_NUMBER_COLUMN, GAP_THRESHOLD_FRAMES

keypoints_folder = EXTRACTED_2D_DIR

def import_unknown_detection_keypoints(list_of_unique_dyads, keypoints_path):
    unknown_detection_keypoints_collection = {}
    # Extracts person_2 keypoints for swapping purposes (identified as unknown in swapping log)
    for dyad in list_of_unique_dyads:
        if dyad >= 100:
            file_name = "3HYPER." + str(dyad) + " FREEPLAY DV EXTRACTED 2D Keypoints.mat"
        else:
            file_name = "3HYPER.0" + str(dyad) + " FREEPLAY DV EXTRACTED 2D Keypoints.mat"
            
    file_path = os.path.join(keypoints_path, file_name)
    dyad_info = sio.loadmat(file_path)
    unknown_keypoints = np.array(dyad_info["person_2_2d"])
    unknown_detection_keypoints_collection[dyad] = unknown_keypoints
    
    return unknown_detection_keypoints_collection

def filter_nans_from_indices(infant_signal, parent_signal, selected_indices):
    infant_signal, _ = replace_missing(infant_signal)
    parent_signal, _ = replace_missing(parent_signal)

    all_selected_indices = np.array(list(chain.from_iterable(selected_indices)), dtype=int)

    valid_mask = (
        ~np.isnan(infant_signal[all_selected_indices]) &
        ~np.isnan(parent_signal[all_selected_indices])
    )
    
    filtered_indices = all_selected_indices[valid_mask].tolist()
    
    nan_indices = np.where(~np.isnan(infant_signal[all_selected_indices]) & ~np.isnan(parent_signal[all_selected_indices]))
    
    for index in nan_indices:
        nearest_point = filtered_indices
    return filtered_indices

def import_select_participants(list_of_unique_dyads, folder_path):
    dyad_info_collection = {}
    
    for dyad in list_of_unique_dyads:
        
        if dyad >= 100:
            file_name = "3HYPER." + str(dyad) + " FREEPLAY DV EXTRACTED 2D Keypoints.mat"
        else:
            file_name = "3HYPER.0" + str(dyad) + " FREEPLAY DV EXTRACTED 2D Keypoints.mat"
            
        file_path = os.path.join(folder_path, file_name)
        
        dyad_keypoints = import_data(file_path)
        
        dyad_info_collection[dyad] = dyad_keypoints
        
    return dyad_info_collection

def swap_keypoints(data_1, data_2, indices_list):
    original_data_1 = copy.deepcopy(data_1)
    swapped_data_1 = copy.deepcopy(data_1)
    original_data_2 = copy.deepcopy(data_2)
    swapped_data_2 = copy.deepcopy(data_2)
    
    print(original_data_2.shape)
    
    swapped_data_1[indices_list] = original_data_2[indices_list]
    swapped_data_2[indices_list] = original_data_1[indices_list]
    
    print("Swap performed.")
        
    return swapped_data_1, swapped_data_2

def find_all_swap_indices(swap_log_df, dyad_number):
    dyad_swap_log_df = swap_log_df[swap_log_df[DYAD_NUMBER_COLUMN] == dyad_number]
    dyad_swap_log_df_filtered = dyad_swap_log_df[swap_log_df.loc[dyad_swap_log_df.index, 'Notes'].fillna('').astype(str).str.strip() == ''] # only filter sections with no additional notes 
    
    list_swap_indices = []
    
    for start, end in zip(dyad_swap_log_df_filtered['Start Frame Number'], dyad_swap_log_df_filtered['End Frame Number']):
        frames = np.arange(start, end)
        list_swap_indices.append(frames)
        
    return list_swap_indices

def get_swap_type_list(swap_log_df, dyad_number):
    dyad_swap_log_df = swap_log_df[swap_log_df[DYAD_NUMBER_COLUMN] == dyad_number]
    swap_type_list = dyad_swap_log_df['Swap Type']
    
    return list(swap_type_list)

def save_keypoints_in_mat(dyad_number, swapped_infant_data, swapped_parent_data, destination_folder_path):
    # Prepare file path for saving
    if dyad_number >= 100:
        file_name = "3HYPER." + str(dyad_number) + " FREEPLAY DV EXTRACTED 2D Swapped Keypoints.mat"
    else:
        file_name = "3HYPER.0" +str(dyad_number) + " FREEPLAY DV EXTRACTED 2D Swapped Keypoints.mat"
            
    full_file_path = os.path.join(destination_folder_path, file_name)
        
    # Create dictionary object to place infant and parent keypoints 
    dyad_keypoints = {"Infant": swapped_infant_data, "Parent": swapped_parent_data}
    print(f"Saving to .... {full_file_path}")
    sio.savemat(full_file_path, dyad_keypoints)
    
def plot_interval(original_data, swapped_data, joint, coordinate, start=0, end=7000, title="Original vs Swapped"):
    original_signal = original_data[start:end]
    swapped_signal = swapped_data[start:end]

    t = np.arange(start, end)

    plt.figure(figsize=(12, 5))
    # plt.plot(t, original_signal, label="Original", alpha=0.7)
    plt.plot(t, swapped_signal + 10, label="Swapped", alpha=0.7)

    plt.title(f"{title} | Joint {joint}, Coord {coordinate} | Frames {start}-{end}")
    plt.xlabel("Frame")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
        
def main():
    
    selected_dyads = [40]
    selected_dyad_keypoints = import_select_participants(selected_dyads, keypoints_folder)
    unknown_detection_keypoints = import_unknown_detection_keypoints(selected_dyads, keypoints_folder)
    swap_log = pd.read_csv(SWAPPING_LOG_PATH)
    
    for (dyad, unknown_detection) in zip(selected_dyad_keypoints, unknown_detection_keypoints):
        original_infant_selected_dyad_keypoints = copy.deepcopy(selected_dyad_keypoints[dyad]["infant"])
        original_parent_selected_dyad_keypoints = copy.deepcopy(selected_dyad_keypoints[dyad]["parent"])
        unknown_detection_selected_dyad_keypoints = copy.deepcopy(unknown_detection_keypoints[unknown_detection])
        
        print(f"Swapping keypoints for Dyad #{dyad}")
        all_swap_indices = find_all_swap_indices(swap_log, dyad)
        swap_type_list = get_swap_type_list(swap_log, dyad)
        
        for joint in range(SKELETON_JOINT_COUNT):
            for coordinate in range(2):
                # Get original keypoint data
                infant_signal, _ = replace_missing(lin_interp_threshold(selected_dyad_keypoints[dyad]["infant"][joint, coordinate, :], GAP_THRESHOLD_FRAMES))
                parent_signal, _ = replace_missing(lin_interp_threshold(selected_dyad_keypoints[dyad]["parent"][joint, coordinate, :], GAP_THRESHOLD_FRAMES))
                unknown_signal, _ = replace_missing(unknown_detection_keypoints[unknown_detection][joint, coordinate, :])
                
                # Swap keypoints at necessary indices
                for (indices_list, swap_type) in zip(all_swap_indices, swap_type_list):
                    if swap_type == 'Infant-Parent' or swap_type == 'Parent-Infant':
                        swapped_infant_signal, swapped_parent_signal = swap_keypoints(infant_signal, parent_signal, indices_list)
                        swapped_infant_signal, _ = replace_missing(swapped_infant_signal)
                        swapped_parent_signal, _ = replace_missing(swapped_parent_signal)
                        
                    elif swap_type == 'Infant-Unknown':
                        swapped_infant_signal, swapped_unknown_signal = swap_keypoints(infant_signal, unknown_signal, indices_list)
                    
                    elif swap_type == 'Parent-Unknown':
                        swapped_parent_signal, swapped_unknown_signal = swap_keypoints(parent_signal, unknown_signal, indices_list)
                        
                    else:
                        raise ValueError('Not a valid swap type. Check spelling and type in swapping log.')
                    
                print("Swapping complete.")
                
                start=0
                stop=len(swapped_infant_signal)
                
                print(f"Original infant: {infant_signal[5190:5202]}")
                print(f"Swapped infant: {swapped_infant_signal[5190:5202]}")
                print(f"Original parent: {parent_signal[5190:5202]}")
                print(f"Swapped parent: {swapped_parent_signal[5190:5202]}")
                
                selected_dyad_keypoints[dyad]["infant"][joint, coordinate, :] = swapped_infant_signal
                selected_dyad_keypoints[dyad]["parent"][joint, coordinate, :] = swapped_parent_signal
                
                # plot_interval(infant_signal, swapped_infant_signal, joint, coordinate, start, stop)
                
        # Save keypoints to new .mat file
        print(f"Saving swapped keypoints for Dyad #{dyad}")
        save_keypoints_in_mat(dyad, selected_dyad_keypoints[dyad]["infant"], selected_dyad_keypoints[dyad]["parent"], dst_dir)
        
if __name__ == "__main__":
    main()
                
        
        
                
                
                
                

                
                
                
    
                
        
                
   
                
        
        
        
        
    
    
    