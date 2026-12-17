import os
import cv2
import numpy as np
from collections import defaultdict

BASE_PATH = "dataset/fingerprint/SOCOFing"

REAL_PATH = os.path.join(BASE_PATH, "Real")

orb = cv2.ORB_create(nfeatures=500)

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)

fingerprints = {}


def extract_features(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    _, descriptors = orb.detectAndCompute(image, None)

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


print("Extracting fingerprint features...")

for filename in os.listdir(REAL_PATH):

    if not filename.endswith(".BMP"):
        continue

    if "Right_index_finger" not in filename:
        continue

    subject_id = filename.split("__")[0]

    image_path = os.path.join(REAL_PATH, filename)

    descriptors = extract_features(image_path)

    if descriptors is not None:
        fingerprints[subject_id] = descriptors


print("Loaded Subjects:", len(fingerprints))


correct = 0
total = 0

for subject_id, descriptors in fingerprints.items():

    best_match = None
    best_score = -1

    for candidate_id, candidate_descriptors in fingerprints.items():

        score = matching_score(
            descriptors,
            candidate_descriptors
        )

        if score > best_score:
            best_score = score
            best_match = candidate_id

    if best_match == subject_id:
        correct += 1

    total += 1


accuracy = (correct / total) * 100
error_rate = 100 - accuracy

print("\nFingerprint Identification Results")
print("=" * 45)

print("Total Tests:", total)
print("Correct Identifications:", correct)
print("Incorrect Identifications:", total - correct)
print("Identification Accuracy:", round(accuracy, 2), "%")
print("Identification Error Rate:", round(error_rate, 2), "%")