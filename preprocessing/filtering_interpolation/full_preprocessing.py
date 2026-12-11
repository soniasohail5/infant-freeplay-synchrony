import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from preprocessing.missing_gaps_stats import import_data, get_dyad_number
from preprocessing.filtering_interpolation.signal_postprocessing import replace_missing, lin_interp_threshold, movmad_filter
from config.paths import EXTRACTED_2D_DIR, PROCESSED_2D_DIR as dst_dir
from config.settings import DESIRED_JOINT_INDICES, SKELETON_JOINT_COUNT
from preprocessing.settings import (
    BASE_EXCLUDED_DYADS,
    GAP_THRESHOLD_FRAMES,
    MEDIAN_FILTER_WINDOW,
)

# Cleaning and interpolating signals for all dyads except excluded ones
keypoints_dir = EXTRACTED_2D_DIR
excluded_dyads = (*BASE_EXCLUDED_DYADS, 108)

def save_keypoints_in_mat(dyad_number, processed_infant_data, processed_parent_data, destination_folder_path):
    # Prepare file path for saving
    if int(dyad_number) >= 100:
        file_name = "3HYPER." + str(dyad_number) + " FREEPLAY DV PROCESSED 2D Keypoints.mat"
    else:
        file_name = "3HYPER.0" + str(dyad_number) + " FREEPLAY DV PROCESSED 2D Keypoints.mat"
            
    full_file_path = os.path.join(destination_folder_path, file_name)
        
    # Create dictionary object to place infant and parent keypoints 
    dyad_keypoints = {"Infant": processed_infant_data, "Parent": processed_parent_data}
    print(f"Saving to .... {full_file_path}")
    sio.savemat(full_file_path, dyad_keypoints)

def normalize_signal(data_x, data_y):
    normalized_signal = np.sqrt(np.pow(data_x, 2) + np.pow(data_y, 2))
    
    return normalized_signal

def plot_original_vs_preprocessed_signals(infant_original_data, parent_original_data, infant_normalized_data, parent_normalized_data, dyad_number, joint, coordinate):
    fig, ax = plt.subplots(2, 2, sharex=True)
    coordinates = ['X', 'Y']
    
    frames_x = np.arange(len(parent_original_data))
    
    fig.suptitle(f"Original vs. Preprocessed for Dyad #{dyad_number}")

    ax[0,0].plot(frames_x, infant_original_data)
    ax[0,0].set_title(f"Infant (Original), Joint Index: {joint}, {coordinates[coordinate]}-direction")
    
    ax[1,0].plot(frames_x, infant_normalized_data)
    ax[1,0].set_title(f"Infant (Preprocessed)")
    
    ax[0,1].plot(frames_x, parent_original_data)
    ax[0,1].set_title(f"Parent (Original)")
    
    ax[1,1].plot(frames_x, parent_normalized_data)
    ax[1,1].set_title(f"Parent (Preprocessed)")
    
    plt.show()

def main():

    for file in os.listdir(keypoints_dir)[-2:]:
        keypoint_path = os.path.join(keypoints_dir, file)
        dyad_number = get_dyad_number(file)
        
        if dyad_number in excluded_dyads:
            print(f"Skipping Dyad #{dyad_number} due to exclusion criteria.")
            continue
        
        print(f"Loading Dyad #{dyad_number} .....")
        dyad_keypoints = import_data(keypoint_path)
        infant_keypoints = np.array(dyad_keypoints["infant"])
        parent_keypoints = np.array(dyad_keypoints["parent"])
        
        infant_max_frames = infant_keypoints.shape[2]
        parent_max_frames = parent_keypoints.shape[2]
        
        infant_intermediate_keypoints = np.ones_like(infant_keypoints)
        parent_intermediate_keypoints = np.ones_like(parent_keypoints)
        
        infant_modified_keypoints = np.zeros((SKELETON_JOINT_COUNT, infant_max_frames))
        parent_modified_keypoints = np.zeros((SKELETON_JOINT_COUNT, parent_max_frames))
        
        for joint in DESIRED_JOINT_INDICES:
            for coordinate in range(2):
                infant_original_signal = infant_keypoints[joint, coordinate, :]
                parent_original_signal = parent_keypoints[joint, coordinate, :]
                
                # Replace 0s with NaN
                infant_original_signal, _ = replace_missing(infant_original_signal)
                parent_original_signal, _ = replace_missing(parent_original_signal)

                # Use thresholded linear interpolation on missing data
                print(f"Interpolating keypoints .....")
                infant_interpolated_signal = lin_interp_threshold(infant_original_signal, GAP_THRESHOLD_FRAMES)
                parent_interpolated_signal = lin_interp_threshold(parent_original_signal, GAP_THRESHOLD_FRAMES)
                
                # Median filtering 
                print("Filtering keypoints with median filtering .....")
                infant_intermediate_keypoints[joint, coordinate, :] = movmad_filter(infant_interpolated_signal, MEDIAN_FILTER_WINDOW)
                parent_intermediate_keypoints[joint, coordinate, :] = movmad_filter(parent_interpolated_signal, MEDIAN_FILTER_WINDOW)
                
                
                # Plot signal for verification
                plot_original_vs_preprocessed_signals(infant_original_signal, parent_original_signal, infant_intermediate_keypoints[joint, coordinate, :], 
                                                      parent_intermediate_keypoints[joint, coordinate, :], dyad_number, joint, coordinate)
                
            # Normalize signal 
            print("Normalize signal using L2/Euclidean norm .....")
            infant_x, infant_y = infant_intermediate_keypoints[joint, 0, :], infant_intermediate_keypoints[joint, 1, :]
            parent_x, parent_y = parent_intermediate_keypoints[joint, 0, :], parent_intermediate_keypoints[joint, 1, :]
            
            infant_normalized_signal = normalize_signal(infant_x, infant_y)
            parent_normalized_signal = normalize_signal(parent_x, parent_y)
            
            # Add normalized keypoints to new numpy array for saving
            print(f"Saving modified signals to new array ......")
            infant_modified_keypoints[joint, :] = infant_normalized_signal
            parent_modified_keypoints[joint, :] = parent_normalized_signal

        # Save keypoints to .mat file for analysis 
        save_keypoints_in_mat(dyad_number, infant_modified_keypoints, parent_modified_keypoints, dst_dir)
            
if __name__ == "__main__":
    main()

            
            
            
            
            
        
        
            
            
                
                
                
                                                   
                
                
                
                
                
                
                
                
                
