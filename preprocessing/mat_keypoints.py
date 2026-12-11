import numpy as np
import scipy.io as sio
import os
import json
from config.paths import EXTRACTED_2D_DIR, EXTRACTED_3D_DIR as dst_dir_3d
from config.settings import SKELETON_JOINT_COUNT
from preprocessing.settings import PROCESSED_FRAMES_DIR as folder_dir

# Folder directory
dst_dir_2d = EXTRACTED_2D_DIR

# Define the empty frame (24 keypoints, 2D, 3D)
empty_frame_3d = np.zeros((SKELETON_JOINT_COUNT, 3))
empty_frame_2d = np.zeros((SKELETON_JOINT_COUNT, 2))

# Lists to hold keypoints over time
person_0_sequence = []
person_1_sequence = []
person_2_sequence = []

# Iterate over each frame
for folder in sorted(os.listdir(folder_dir))[-2:]:

    print("Opening folder: " + folder)
    folder_path = os.path.join(folder_dir, folder)
    
    for file in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, file)
        with open(file_path, 'r') as f:
            print("Opening file " + file)
            dyad_info = json.load(f)
            f.close()

        frame_keypoints = {
            0: empty_frame_2d.copy(),
            1: empty_frame_2d.copy(),
            2: empty_frame_2d.copy()
        }

        for person in dyad_info.get("people", []):
            person_id = person.get("person_id")
            if person_id in frame_keypoints:
                keypoints = np.array(person["poses2d"]).reshape(SKELETON_JOINT_COUNT, 2)
                frame_keypoints[person_id] = keypoints
            else:
                print(f"Warning: Unexpected person_id {person_id} in {file}")

        # Add frame data to sequences
        person_0_sequence.append(frame_keypoints[0])
        person_1_sequence.append(frame_keypoints[1])
        person_2_sequence.append(frame_keypoints[2])
        
    person_0 = np.array(person_0_sequence)
    person_0 = np.transpose(person_0, (1, 2, 0))
    
    person_1 = np.array(person_1_sequence)
    person_1 = np.transpose(person_1, (1, 2, 0))
    
    person_2 = np.array(person_2_sequence)
    person_2 = np.transpose(person_2, (1, 2, 0))
    
    new_dict_2d = {"person_0_2d": person_0, "person_1_2d": person_1, "person_2_2d": person_2}
    new_file_name_2d = folder + ' 2D Keypoints.mat'
    print("Saving to " + os.path.join(dst_dir_2d, new_file_name_2d))
    sio.savemat(os.path.join(dst_dir_2d, new_file_name_2d), new_dict_2d)

    person_0_sequence.clear()
    person_1_sequence.clear()
    person_2_sequence.clear()
    



