import os
import cv2
import numpy as np

BASE_PATH = "dataset/fingerprint/SOCOFing"

orb = cv2.ORB_create(nfeatures=500)

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)


def extract_features(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    keypoints, descriptors = orb.detectAndCompute(image, None)

    return descriptors


def matching_score(des1, des2):
    if des1 is None or des2 is None:
        return 0.0

    matches = matcher.match(des1, des2)

    good_matches = [
        match for match in matches
        if match.distance < 60
    ]

    denominator = min(len(des1), len(des2))

    if denominator == 0:
        return 0.0

    return len(good_matches) / denominator


real_path = os.path.join(BASE_PATH, "Real")

subjects = {}

for filename in os.listdir(real_path):
    if "Right_index_finger" in filename and filename.endswith(".BMP"):
        subject_id = filename.split("__")[0]
        subjects[subject_id] = filename

subjects = dict(sorted(subjects.items())[:20])

genuine_scores = []
impostor_scores = []

for subject_id, filename in subjects.items():

    real_file = os.path.join(real_path, filename)

    altered_file = os.path.join(
        BASE_PATH,
        "Altered",
        "Altered-Easy",
        filename.replace(".BMP", "_CR.BMP")
    )

    if not os.path.exists(altered_file):
        continue

    real_des = extract_features(real_file)
    altered_des = extract_features(altered_file)

    if real_des is None or altered_des is None:
        continue

    genuine_scores.append(
        matching_score(real_des, altered_des)
    )

    for other_id, other_filename in subjects.items():

        if other_id == subject_id:
            continue

        other_file = os.path.join(real_path, other_filename)
        other_des = extract_features(other_file)

        if other_des is not None:
            impostor_scores.append(
                matching_score(real_des, other_des)
            )


print("Fingerprint Matching Validation")
print("=" * 45)

print("Genuine Comparisons:", len(genuine_scores))
print("Impostor Comparisons:", len(impostor_scores))

print("\nGenuine Scores")
print("Average:", np.mean(genuine_scores))
print("Minimum:", np.min(genuine_scores))
print("Maximum:", np.max(genuine_scores))

print("\nImpostor Scores")
print("Average:", np.mean(impostor_scores))
print("Minimum:", np.min(impostor_scores))
print("Maximum:", np.max(impostor_scores))