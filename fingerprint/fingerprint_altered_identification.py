import os
import cv2
import csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

BASE_PATH = os.path.join(
    PROJECT_DIR,
    "dataset",
    "fingerprint",
    "SOCOFing"
)

REAL_PATH = os.path.join(BASE_PATH, "Real")

RESULTS_DIR = os.path.join(SCRIPT_DIR, "Results")
os.makedirs(RESULTS_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "fingerprint_identification_results.csv"
)

LEVELS = ["Easy", "Medium", "Hard"]
ALTERATIONS = ["CR", "Obl", "Zcut"]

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


print("Loading Enrollment Database...")

enrollment = {}

for filename in os.listdir(REAL_PATH):

    if not filename.endswith(".BMP"):
        continue

    if "Right_index_finger" not in filename:
        continue

    subject_id = filename.split("__")[0]

    path = os.path.join(REAL_PATH, filename)

    descriptors = extract_features(path)

    if descriptors is not None:
        enrollment[subject_id] = descriptors


print("Enrollment Subjects:", len(enrollment))

results = []

for level in LEVELS:

    for alteration in ALTERATIONS:

        folder = f"Altered-{level}"

        altered_path = os.path.join(
            BASE_PATH,
            "Altered",
            folder
        )

        correct = 0
        total = 0
        feature_failures = 0

        for filename in os.listdir(altered_path):

            if not filename.endswith(f"_{alteration}.BMP"):
                continue

            if "Right_index_finger" not in filename:
                continue

            subject_id = filename.split("__")[0]

            if subject_id not in enrollment:
                continue

            test_path = os.path.join(
                altered_path,
                filename
            )

            total += 1

            test_descriptors = extract_features(test_path)

            if test_descriptors is None:
                feature_failures += 1
                continue

            best_match = None
            best_score = -1

            for candidate_id, candidate_des in enrollment.items():

                score = matching_score(
                    test_descriptors,
                    candidate_des
                )

                if score > best_score:
                    best_score = score
                    best_match = candidate_id

            if best_match == subject_id:
                correct += 1

        incorrect = total - correct

        accuracy = correct / total * 100 if total else 0
        error_rate = incorrect / total * 100 if total else 0

        print(f"\n{level} - {alteration}")
        print("-" * 35)
        print("Testing Images:", total)
        print("Correct:", correct)
        print("Incorrect:", incorrect)
        print("Feature Failures:", feature_failures)
        print("Accuracy:", round(accuracy, 2), "%")
        print("Error Rate:", round(error_rate, 2), "%")

        results.append({
            "Alteration_Level": level,
            "Alteration_Type": alteration,
            "Total_Images": total,
            "Correct": correct,
            "Incorrect": incorrect,
            "Feature_Extraction_Failures": feature_failures,
            "Accuracy": round(accuracy, 2),
            "Error_Rate": round(error_rate, 2)
        })


print("\nSaving Results...")

with open(OUTPUT_FILE, "w", newline="") as file:

    fieldnames = [
        "Alteration_Level",
        "Alteration_Type",
        "Total_Images",
        "Correct",
        "Incorrect",
        "Feature_Extraction_Failures",
        "Accuracy",
        "Error_Rate"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


print("\nResults saved to:", OUTPUT_FILE)
print("Experiments Completed:", len(results))