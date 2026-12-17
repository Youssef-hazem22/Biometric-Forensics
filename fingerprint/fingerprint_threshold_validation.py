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


real_path = os.path.join(BASE_PATH, "Real")

subjects = {}

for filename in os.listdir(real_path):
    if "Right_index_finger" in filename and filename.endswith(".BMP"):
        subject_id = filename.split("__")[0]
        subjects[subject_id] = filename

subjects = dict(sorted(subjects.items())[:20])

genuine_scores = []
impostor_scores = []

features = {}

for subject_id, filename in subjects.items():
    path = os.path.join(real_path, filename)
    features[subject_id] = extract_features(path)

for subject_id, filename in subjects.items():

    altered_path = os.path.join(
        BASE_PATH,
        "Altered",
        "Altered-Easy",
        filename.replace(".BMP", "_CR.BMP")
    )

    if not os.path.exists(altered_path):
        continue

    altered_des = extract_features(altered_path)
    real_des = features[subject_id]

    score = matching_score(real_des, altered_des)
    genuine_scores.append(score)

    for other_id, other_des in features.items():
        if other_id != subject_id:
            impostor_scores.append(
                matching_score(real_des, other_des)
            )


print("Threshold Evaluation")
print("=" * 65)

print("Genuine Comparisons:", len(genuine_scores))
print("Impostor Comparisons:", len(impostor_scores))

print("\nThreshold     FAR (%)     FRR (%)     HTER (%)")
print("-" * 55)

best_threshold = None
best_hter = float("inf")

for threshold in np.arange(0.00, 0.31, 0.01):

    false_accepts = sum(
        score >= threshold for score in impostor_scores
    )

    false_rejects = sum(
        score < threshold for score in genuine_scores
    )

    far = false_accepts / len(impostor_scores)
    frr = false_rejects / len(genuine_scores)

    hter = (far + frr) / 2

    print(
        f"{threshold:.2f}          "
        f"{far * 100:6.2f}      "
        f"{frr * 100:6.2f}      "
        f"{hter * 100:6.2f}"
    )

    if hter < best_hter:
        best_hter = hter
        best_threshold = threshold


print("\nBest Threshold:", best_threshold)
print("Best HTER:", best_hter * 100, "%")