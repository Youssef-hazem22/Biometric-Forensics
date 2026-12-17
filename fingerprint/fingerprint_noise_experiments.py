import os
import cv2
import csv
import numpy as np

BASE_PATH = "dataset/fingerprint/SOCOFing"
REAL_PATH = os.path.join(BASE_PATH, "Real")
ALTERED_PATH = os.path.join(BASE_PATH, "Altered", "Altered-Easy")

ALTERATIONS = ["CR", "Obl", "Zcut"]

GAUSSIAN_LEVELS = [0.05, 0.10, 0.15, 0.20]
SALT_PEPPER_LEVELS = [0.05, 0.10, 0.15, 0.20]
BLUR_LEVELS = [3, 5, 7, 9, 11]

OUTPUT_FILE = "fingerprint_noise_results.csv"

np.random.seed(42)

orb = cv2.ORB_create(nfeatures=500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def extract_features(image):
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


def add_gaussian_noise(image, level):
    noise = np.random.normal(
        0,
        level * 255,
        image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, level):
    noisy = image.copy()

    total_pixels = image.size
    number = int(total_pixels * level / 2)

    salt_indices = (
        np.random.randint(0, image.shape[0], number),
        np.random.randint(0, image.shape[1], number)
    )

    pepper_indices = (
        np.random.randint(0, image.shape[0], number),
        np.random.randint(0, image.shape[1], number)
    )

    noisy[salt_indices] = 255
    noisy[pepper_indices] = 0

    return noisy


def add_gaussian_blur(image, kernel):
    return cv2.GaussianBlur(
        image,
        (kernel, kernel),
        0
    )


print("Loading Enrollment Database...")

enrollment = {}

for filename in os.listdir(REAL_PATH):

    if not filename.endswith(".BMP"):
        continue

    if "Right_index_finger" not in filename:
        continue

    subject_id = filename.split("__")[0]

    image_path = os.path.join(REAL_PATH, filename)

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    descriptors = extract_features(image)

    if descriptors is not None:
        enrollment[subject_id] = descriptors

print("Enrollment Subjects:", len(enrollment))


print("\nLoading Testing Images...")

testing_images = []

for filename in os.listdir(ALTERED_PATH):

    if not filename.endswith(".BMP"):
        continue

    if "Right_index_finger" not in filename:
        continue

    subject_id = filename.split("__")[0]

    if subject_id not in enrollment:
        continue

    alteration = filename.split("_")[-1].replace(".BMP", "")

    if alteration not in ALTERATIONS:
        continue

    image_path = os.path.join(ALTERED_PATH, filename)

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is not None:
        testing_images.append(
            (subject_id, alteration, image)
        )

print("Testing Images:", len(testing_images))


results = []


def identify(probe_descriptors):
    best_subject = None
    best_score = -1

    for subject_id, descriptors in enrollment.items():

        score = matching_score(
            probe_descriptors,
            descriptors
        )

        if score > best_score:
            best_score = score
            best_subject = subject_id

    return best_subject


def run_experiment(noise_name, level, noise_function):

    correct = 0
    failed_features = 0
    total = len(testing_images)

    for subject_id, alteration, original_image in testing_images:

        noisy_image = noise_function(
            original_image.copy(),
            level
        )

        probe_descriptors = extract_features(noisy_image)

        if probe_descriptors is None:
            failed_features += 1
            continue

        predicted_subject = identify(probe_descriptors)

        if predicted_subject == subject_id:
            correct += 1

    incorrect = total - correct

    accuracy = correct / total * 100 if total else 0
    error_rate = incorrect / total * 100 if total else 0

    results.append({
        "Noise_Type": noise_name,
        "Noise_Level": level,
        "Total_Images": total,
        "Processed_Images": total - failed_features,
        "Feature_Extraction_Failures": failed_features,
        "Correct": correct,
        "Incorrect": incorrect,
        "Accuracy": round(accuracy, 2),
        "Error_Rate": round(error_rate, 2)
    })

    print(
        f"{noise_name} {level}: "
        f"Accuracy={accuracy:.2f}% | "
        f"Error Rate={error_rate:.2f}% | "
        f"Correct={correct}/{total} | "
        f"Feature Failures={failed_features}"
    )


print("\n" + "=" * 65)
print("BASELINE: WITHOUT ADDITIONAL NOISE")
print("=" * 65)

run_experiment(
    "Clean",
    0,
    lambda image, level: image
)


print("\n" + "=" * 65)
print("GAUSSIAN NOISE EXPERIMENTS")
print("=" * 65)

for level in GAUSSIAN_LEVELS:
    run_experiment(
        "Gaussian",
        level,
        add_gaussian_noise
    )


print("\n" + "=" * 65)
print("SALT AND PEPPER NOISE EXPERIMENTS")
print("=" * 65)

for level in SALT_PEPPER_LEVELS:
    run_experiment(
        "Salt & Pepper",
        level,
        add_salt_pepper_noise
    )


print("\n" + "=" * 65)
print("GAUSSIAN BLUR EXPERIMENTS")
print("=" * 65)

for kernel in BLUR_LEVELS:
    run_experiment(
        "Gaussian Blur",
        kernel,
        add_gaussian_blur
    )


print("\nSaving Results...")

with open(OUTPUT_FILE, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("Results saved to:", OUTPUT_FILE)
print("Experiments Completed:", len(results))