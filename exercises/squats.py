import numpy as np

# Keypoint mappings
KEYPOINTS = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16
}

# Calculate squats joint angles
def get_squats(result):
    # Hips coordinates
    left_hip_coords = result.keypoints.xy[:, [KEYPOINTS["left_hip"]]].cpu().numpy()
    right_hip_coords = result.keypoints.xy[:, [KEYPOINTS["right_hip"]]].cpu().numpy()

    # Knees coordinates
    left_knee_coords = result.keypoints.xy[:, [KEYPOINTS["left_knee"]]].cpu().numpy()
    right_knee_coords = result.keypoints.xy[:, [KEYPOINTS["right_knee"]]].cpu().numpy()

    # Ankles coordinates
    left_ankle_coords = result.keypoints.xy[:, [KEYPOINTS["left_ankle"]]].cpu().numpy()
    right_ankle_coords = result.keypoints.xy[:, [KEYPOINTS["right_ankle"]]].cpu().numpy()

    # Calculate vectors from knees to hips
    left_knee_hip_vector = left_hip_coords - left_knee_coords
    right_knee_hip_vector = right_hip_coords - right_knee_coords

    # Calculate vectors from knees to ankles
    left_knee_ankle_vector = left_ankle_coords - left_knee_coords
    right_knee_ankle_vector = right_ankle_coords - right_knee_coords

    # Calculate joint angles
    left_joint_angle = np.rad2deg(
        np.arccos(
            left_knee_hip_vector @ left_knee_ankle_vector.swapaxes(-1, -2)
            /
            (np.linalg.norm(left_knee_hip_vector) * np.linalg.norm(left_knee_ankle_vector))
            )
        )

    right_joint_angle = np.rad2deg(
                    np.arccos(
                        right_knee_hip_vector @ right_knee_ankle_vector.swapaxes(-1, -2)
                        /
                        (np.linalg.norm(right_knee_hip_vector) * np.linalg.norm(right_knee_ankle_vector))
                        )
                    )

    return left_joint_angle, right_joint_angle

