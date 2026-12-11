"""Study-wide acquisition assumptions and joint definitions."""

NOMINAL_FPS = 30
VIDEO_DURATION_SECONDS = 240
SKELETON_NAME = "smpl_24"
SKELETON_JOINT_COUNT = 24
DESIRED_JOINT_INDICES = list(range(12, 20))
DESIRED_JOINT_NAMES = [
    "Neck", "Left Clavicle", "Right Clavicle", "Head",
    "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow",
]
JOINT_TO_INDEX = dict(zip(DESIRED_JOINT_NAMES, DESIRED_JOINT_INDICES))
HEAD_JOINT_INDEX = JOINT_TO_INDEX["Head"]
JOINT_GROUPS = [
    [3, 12, 15],
    [1, 2, 6, 9],
    [16, 17, 18, 19],
    [20, 21, 22, 23],
]
