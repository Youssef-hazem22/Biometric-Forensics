import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_lfw_people
from deepface import DeepFace


# Load saved embeddings
with open("enrollment_embeddings.pkl", "rb") as file:
    enrollment_data = pickle.load(file)

with open("testing_embeddings.pkl", "rb") as file:
    testing_data = pickle.load(file)


enrollment_embeddings = np.array(enrollment_data["embeddings"])
enrollment_labels = np.array(enrollment_data["labels"])

testing_labels = np.array(testing_data["labels"])


# Load verification threshold
baseline_results = pd.read_csv("face_verification_results.csv")

threshold = float(baseline_results.iloc[0]["Threshold"])

print("Verification threshold:", threshold)


# Normalize embeddings
def normalize_embeddings(embeddings):

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    return embeddings / np.maximum(norms, 1e-10)


enrollment_embeddings = normalize_embeddings(enrollment_embeddings)


# Recreate reference split
reference_indices, validation_indices = train_test_split(
    np.arange(len(enrollment_labels)),
    test_size=0.30,
    random_state=123,
    stratify=enrollment_labels
)


reference_embeddings = enrollment_embeddings[reference_indices]

reference_labels = enrollment_labels[reference_indices]


# Create identity prototypes
people = np.unique(reference_labels)

prototypes = []

for person in people:

    person_embeddings = reference_embeddings[
        reference_labels == person
    ]

    prototype = np.mean(person_embeddings, axis=0)

    prototype = prototype / max(np.linalg.norm(prototype), 1e-10)

    prototypes.append(prototype)


prototypes = np.array(prototypes)


# Load LFW dataset
dataset = fetch_lfw_people(
    data_home="D:/uni/Biometric-Forensics/dataset",
    min_faces_per_person=20,
    color=True
)

images = dataset.images
labels = dataset.target


# Recreate original testing split
_, testing_images, _, original_testing_labels = train_test_split(
    images,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)


if not np.array_equal(original_testing_labels, testing_labels):

    raise ValueError("Testing labels do not match saved embeddings!")


print("Testing images loaded:", len(testing_images))


# Calculate genuine and impostor scores
def calculate_scores(embeddings, labels):

    embeddings = normalize_embeddings(embeddings)

    similarities = embeddings @ prototypes.T

    genuine_scores = []
    impostor_scores = []

    for i, label in enumerate(labels):

        genuine_index = np.where(people == label)[0][0]

        genuine_scores.append(similarities[i, genuine_index])

        for j in range(len(people)):

            if j != genuine_index:

                impostor_scores.append(similarities[i, j])

    return np.array(genuine_scores), np.array(impostor_scores)


# Apply Salt and Pepper noise
def add_salt_pepper_noise(image, amount, rng):

    noisy_image = image.copy()

    height, width, channels = image.shape

    mask = rng.random((height, width))

    salt_mask = mask < (amount / 2)

    pepper_mask = (
        (mask >= amount / 2) &
        (mask < amount)
    )

    noisy_image[salt_mask] = 1.0

    noisy_image[pepper_mask] = 0.0

    return noisy_image


# Extract embeddings from noisy images
def extract_noisy_embeddings(images, noise_level):

    embeddings = []
    successful_labels = []

    rng = np.random.default_rng(42)

    for i, image in enumerate(images):

        noisy_image = add_salt_pepper_noise(
            image,
            noise_level,
            rng
        )

        noisy_image = (noisy_image * 255).astype(np.uint8)

        try:

            representation = DeepFace.represent(
                img_path=noisy_image,
                model_name="ArcFace",
                detector_backend="skip",
                enforce_detection=False
            )

            embedding = representation[0]["embedding"]

            embeddings.append(embedding)

            successful_labels.append(testing_labels[i])

        except Exception as error:

            print(f"Failed image {i}: {error}")

        if (i + 1) % 100 == 0:

            print(f"Processed {i + 1}/{len(images)} images")

    return np.array(embeddings), np.array(successful_labels)


# Test different noise levels
noise_levels = [0.05, 0.10, 0.15, 0.20]

results = []

for noise_level in noise_levels:

    print(f"\nTesting Salt and Pepper Noise: {noise_level}")

    noisy_embeddings, noisy_labels = extract_noisy_embeddings(
        testing_images,
        noise_level
    )

    if len(noisy_embeddings) == 0:

        raise RuntimeError("No images were processed successfully.")

    if len(noisy_embeddings) != len(testing_images):

        print(
            f"Warning: {len(testing_images) - len(noisy_embeddings)} "
            "images failed and were excluded."
        )

    genuine_scores, impostor_scores = calculate_scores(
        noisy_embeddings,
        noisy_labels
    )

    far = np.mean(impostor_scores >= threshold)

    frr = np.mean(genuine_scores < threshold)

    tar = 1 - frr

    error_rate = (far + frr) / 2

    results.append({
        "Noise_Level": noise_level,
        "FAR": far,
        "FRR": frr,
        "TAR": tar,
        "Error_Rate": error_rate,
        "Genuine_Attempts": len(genuine_scores),
        "Impostor_Attempts": len(impostor_scores)
    })

    print(f"FAR: {far * 100:.2f}%")
    print(f"FRR: {frr * 100:.2f}%")
    print(f"TAR: {tar * 100:.2f}%")
    print(f"Error Rate: {error_rate * 100:.2f}%")


# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "salt_pepper_verification_results.csv",
    index=False
)

print("\nResults saved to salt_pepper_verification_results.csv")

print("\n========== FINAL RESULTS ==========")

print(results_df.to_string(index=False))