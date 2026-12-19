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

# Squats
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


# Bicep Curls
def get_bicep_curls(result):
    # Shoulders coordinates
    left_shoulder_coords = result.keypoints.xy[:, [KEYPOINTS["left_shoulder"]]].cpu().numpy()
    right_shoulder_coords = result.keypoints.xy[:, [KEYPOINTS["right_shoulder"]]].cpu().numpy()

    # Elbows coordinates
    left_elbow_coords = result.keypoints.xy[:, [KEYPOINTS["left_elbow"]]].cpu().numpy()
    right_elbow_coords = result.keypoints.xy[:, [KEYPOINTS["right_elbow"]]].cpu().numpy()

    # Wrists coordinates
    left_wrist_coords = result.keypoints.xy[:, [KEYPOINTS["left_wrist"]]].cpu().numpy()
    right_wrist_coords = result.keypoints.xy[:, [KEYPOINTS["right_wrist"]]].cpu().numpy()

    # Calculate vectors from elbows to shoulders
    left_elbow_shoulder_vector = left_shoulder_coords - left_elbow_coords
    right_elbow_shoulder_vector = right_shoulder_coords - right_elbow_coords

    # Calculate vectors from elbows to wrists
    left_elbow_wrist_vector = left_wrist_coords - left_elbow_coords
    right_elbow_wrist_vector = right_wrist_coords - right_elbow_coords

    # Calculate joint angles
    left_joint_angle = np.rad2deg(
        np.arccos(
            left_elbow_shoulder_vector @ left_elbow_wrist_vector.swapaxes(-1, -2)
            /
            (np.linalg.norm(left_elbow_shoulder_vector) * np.linalg.norm(left_elbow_wrist_vector))
            )
        )

    right_joint_angle = np.rad2deg(
                    np.arccos(
                        right_elbow_shoulder_vector @ right_elbow_wrist_vector.swapaxes(-1, -2)
                        /
                        (np.linalg.norm(right_elbow_shoulder_vector) * np.linalg.norm(right_elbow_wrist_vector))
                        )
                    )

    return left_joint_angle, right_joint_angle    