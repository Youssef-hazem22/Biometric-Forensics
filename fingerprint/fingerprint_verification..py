import os
import cv2
import random
import csv
import numpy as np

# ==========================================
# PROJECT PATHS
# ==========================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

BASE_PATH = os.path.join(
    PROJECT_DIR, "dataset", "fingerprint", "SOCOFing"
)

REAL_PATH = os.path.join(BASE_PATH, "Real")
ALTERED_PATH = os.path.join(BASE_PATH, "Altered")

RESULTS_DIR = os.path.join(SCRIPT_DIR, "Results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CSV_FILE = os.path.join(
    RESULTS_DIR, "fingerprint_verification_results.csv"
)

# ==========================================
# EXPERIMENT SETTINGS
# ==========================================

LEVELS = ["Easy", "Medium", "Hard"]
ALTERATIONS = ["CR", "Obl", "Zcut"]

VALIDATION_SIZE = 300
IMPOSTOR_COUNT = 20
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

orb = cv2.ORB_create(nfeatures=500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(path):

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    _, descriptors = orb.detectAndCompute(image, None)

    return descriptors


def matching_score(des1, des2):

    if des1 is None or des2 is None:
        return None

    matches = matcher.match(des1, des2)

    good_matches = [
        match for match in matches
        if match.distance < 60
    ]

    denominator = min(len(des1), len(des2))

    if denominator == 0:
        return None

    return len(good_matches) / denominator


# ==========================================
# LOAD REAL FINGERPRINTS
# ==========================================

print("Loading Real Fingerprints...")

real_paths = {}

for filename in os.listdir(REAL_PATH):

    if not filename.endswith(".BMP"):
        continue

    if "Right_index_finger" not in filename:
        continue

    subject_id = filename.split("__")[0]

    real_paths[subject_id] = os.path.join(
        REAL_PATH, filename
    )


subject_ids = sorted(real_paths.keys(), key=int)

validation_ids = set(subject_ids[:VALIDATION_SIZE])
testing_ids = set(subject_ids[VALIDATION_SIZE:])

print("Total Subjects:", len(subject_ids))
print("Validation Subjects:", len(validation_ids))
print("Testing Subjects:", len(testing_ids))


# ==========================================
# EXTRACT REAL FEATURES
# ==========================================

print("\nExtracting Real Fingerprint Features...")

real_features = {}

for subject_id, path in real_paths.items():

    descriptors = extract_features(path)

    if descriptors is not None:
        real_features[subject_id] = descriptors

print("Loaded Real Fingerprints:", len(real_features))


# ==========================================
# EVALUATE PROBES
# ==========================================

def evaluate_probes(subject_group, level, alteration):

    folder = f"Altered-{level}"

    altered_folder = os.path.join(
        ALTERED_PATH, folder
    )

    genuine_scores = []
    impostor_scores = []

    for filename in os.listdir(altered_folder):

        if not filename.endswith(f"_{alteration}.BMP"):
            continue

        if "Right_index_finger" not in filename:
            continue

        subject_id = filename.split("__")[0]

        if subject_id not in subject_group:
            continue

        if subject_id not in real_features:
            continue

        altered_path = os.path.join(
            altered_folder, filename
        )

        probe_features = extract_features(altered_path)

        if probe_features is None:
            continue

        genuine_score = matching_score(
            probe_features,
            real_features[subject_id]
        )

        if genuine_score is None:
            continue

        genuine_scores.append(genuine_score)

        other_subjects = [
            candidate
            for candidate in subject_group
            if candidate != subject_id
            and candidate in real_features
        ]

        selected_impostors = random.sample(
            other_subjects,
            min(IMPOSTOR_COUNT, len(other_subjects))
        )

        for impostor_id in selected_impostors:

            impostor_score = matching_score(
                probe_features,
                real_features[impostor_id]
            )

            if impostor_score is not None:
                impostor_scores.append(impostor_score)

    return genuine_scores, impostor_scores


# ==========================================
# CALCULATE METRICS
# ==========================================

def calculate_metrics(genuine_scores, impostor_scores, threshold):

    false_accepts = sum(
        score >= threshold for score in impostor_scores
    )

    false_rejects = sum(
        score < threshold for score in genuine_scores
    )

    far = (
        false_accepts / len(impostor_scores) * 100
        if impostor_scores else 0
    )

    frr = (
        false_rejects / len(genuine_scores) * 100
        if genuine_scores else 0
    )

    tar = 100 - frr
    hter = (far + frr) / 2

    return far, frr, tar, hter


# ==========================================
# PHASE 1: THRESHOLD VALIDATION
# ==========================================

print("\n" + "=" * 60)
print("PHASE 1: THRESHOLD VALIDATION")
print("=" * 60)

validation_genuine = []
validation_impostor = []

for alteration in ALTERATIONS:

    genuine, impostor = evaluate_probes(
        validation_ids,
        "Easy",
        alteration
    )

    validation_genuine.extend(genuine)
    validation_impostor.extend(impostor)

    print(
        f"{alteration}: "
        f"Genuine={len(genuine)}, "
        f"Impostor={len(impostor)}"
    )


if not validation_genuine or not validation_impostor:
    raise RuntimeError("Not enough validation scores.")


candidate_thresholds = sorted(
    set(validation_genuine + validation_impostor)
)

best_threshold = None
best_hter = float("inf")

for threshold in candidate_thresholds:

    far, frr, tar, hter = calculate_metrics(
        validation_genuine,
        validation_impostor,
        threshold
    )

    if hter < best_hter:
        best_hter = hter
        best_threshold = threshold


print("\nSelected Threshold:", round(best_threshold, 6))

far, frr, tar, hter = calculate_metrics(
    validation_genuine,
    validation_impostor,
    best_threshold
)

print("Validation FAR:", round(far, 2), "%")
print("Validation FRR:", round(frr, 2), "%")
print("Validation TAR:", round(tar, 2), "%")
print("Validation HTER:", round(hter, 2), "%")


# ==========================================
# PREPARE CSV RESULTS
# ==========================================

results = []

results.append({
    "Alteration_Level": "Validation",
    "Alteration_Type": "Combined",
    "Genuine_Comparisons": len(validation_genuine),
    "Impostor_Comparisons": len(validation_impostor),
    "FAR": round(far, 2),
    "FRR": round(frr, 2),
    "TAR": round(tar, 2),
    "HTER": round(hter, 2),
    "Threshold": round(best_threshold, 6)
})


# ==========================================
# PHASE 2: FINAL TESTING
# ==========================================

print("\n" + "=" * 60)
print("PHASE 2: FINAL TESTING")
print("=" * 60)

for level in LEVELS:

    for alteration in ALTERATIONS:

        genuine, impostor = evaluate_probes(
            testing_ids,
            level,
            alteration
        )

        far, frr, tar, hter = calculate_metrics(
            genuine,
            impostor,
            best_threshold
        )

        print(f"\n{level} - {alteration}")
        print("-" * 40)
        print("Genuine Comparisons:", len(genuine))
        print("Impostor Comparisons:", len(impostor))
        print("FAR:", round(far, 2), "%")
        print("FRR:", round(frr, 2), "%")
        print("TAR:", round(tar, 2), "%")
        print("HTER:", round(hter, 2), "%")

        results.append({
            "Alteration_Level": level,
            "Alteration_Type": alteration,
            "Genuine_Comparisons": len(genuine),
            "Impostor_Comparisons": len(impostor),
            "FAR": round(far, 2),
            "FRR": round(frr, 2),
            "TAR": round(tar, 2),
            "HTER": round(hter, 2),
            "Threshold": round(best_threshold, 6)
        })


# ==========================================
# SAVE RESULTS TO CSV
# ==========================================

fieldnames = [
    "Alteration_Level",
    "Alteration_Type",
    "Genuine_Comparisons",
    "Impostor_Comparisons",
    "FAR",
    "FRR",
    "TAR",
    "HTER",
    "Threshold"
]

with open(CSV_FILE, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


print("\n" + "=" * 60)
print("VERIFICATION EXPERIMENTS COMPLETED")
print("=" * 60)

print("Total Results:", len(results))
print("CSV saved to:", CSV_FILE)