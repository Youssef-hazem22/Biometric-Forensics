import pickle
import numpy as np
import pandas as pd

from deepface import DeepFace

from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

with open("enrollment_embeddings.pkl", "rb") as file:
    enrollment_data = pickle.load(file)

with open("testing_embeddings.pkl", "rb") as file:
    testing_data = pickle.load(file)


enrollment_embeddings = enrollment_data["embeddings"]
enrollment_labels = enrollment_data["labels"]

testing_labels = testing_data["labels"]

people = enrollment_data["people"]


# ==========================================
# 2. Load Original LFW Dataset
# ==========================================

lfw = fetch_lfw_people(
    data_home="D:/uni/Biometric-Forensics/dataset",
    min_faces_per_person=20,
    color=True
)

images = lfw.images
labels = lfw.target


# ==========================================
# 3. Recreate the Same Dataset Split
# ==========================================

_, testing_images, _, recreated_testing_labels = train_test_split(
    images,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)


assert np.array_equal(
    recreated_testing_labels,
    testing_labels
), "Testing dataset does not match saved embeddings!"


print("Testing Images:", len(testing_images))


# ==========================================
# 4. Normalize Embeddings
# ==========================================

def normalize_embeddings(embeddings):

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    return embeddings / np.maximum(norms, 1e-10)


enrollment_embeddings = normalize_embeddings(
    enrollment_embeddings
)


# ==========================================
# 5. Create Identity Prototypes
# ==========================================

unique_labels = np.unique(enrollment_labels)

prototypes = []
prototype_labels = []

for label in unique_labels:

    person_embeddings = enrollment_embeddings[
        enrollment_labels == label
    ]

    prototype = np.mean(
        person_embeddings,
        axis=0
    )

    prototype = normalize_embeddings(
        prototype.reshape(1, -1)
    )[0]

    prototypes.append(prototype)
    prototype_labels.append(label)


prototypes = np.array(prototypes)
prototype_labels = np.array(prototype_labels)


# ==========================================
# 6. Evaluate Predictions
# ==========================================

def evaluate_predictions(test_embeddings):

    test_embeddings = normalize_embeddings(
        np.array(test_embeddings)
    )

    similarities = test_embeddings @ prototypes.T

    best_matches = np.argmax(
        similarities,
        axis=1
    )

    predicted_labels = prototype_labels[best_matches]

    accuracy = accuracy_score(
        testing_labels,
        predicted_labels
    )

    precision = precision_score(
        testing_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        testing_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        testing_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    err = 1 - accuracy

    return accuracy, precision, recall, f1, err


# ==========================================
# 7. Evaluate Clean Images
# ==========================================

results = []

clean_accuracy, clean_precision, clean_recall, clean_f1, clean_err = (
    evaluate_predictions(testing_data["embeddings"])
)

results.append({
    "Noise Type": "Clean",
    "Noise Level": 0.00,
    "Accuracy": clean_accuracy,
    "Precision": clean_precision,
    "Recall": clean_recall,
    "F1-Score": clean_f1,
    "ERR": clean_err
})


print("\nClean Images Results:")
print(f"Accuracy: {clean_accuracy * 100:.2f}%")
print(f"ERR:      {clean_err * 100:.2f}%")


# ==========================================
# 8. Apply Gaussian Noise
# ==========================================

noise_levels = [0.05, 0.10, 0.15, 0.20]

rng = np.random.default_rng(42)

for noise_level in noise_levels:

    print(f"\nTesting Gaussian Noise: {noise_level}")

    noisy_embeddings = []

    for index, image in enumerate(testing_images):

        noise = rng.normal(
            loc=0,
            scale=noise_level,
            size=image.shape
        )

        noisy_image = np.clip(
            image + noise,
            0,
            1
        )

        noisy_image = (
            noisy_image * 255
        ).astype(np.uint8)

        embedding_result = DeepFace.represent(
            img_path=noisy_image,
            model_name="ArcFace",
            detector_backend="skip",
            enforce_detection=False
        )

        embedding = embedding_result[0]["embedding"]

        noisy_embeddings.append(embedding)

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(testing_images)} images"
            )

    accuracy, precision, recall, f1, err = evaluate_predictions(
        noisy_embeddings
    )

    results.append({
        "Noise Type": "Gaussian",
        "Noise Level": noise_level,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ERR": err
    })

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")
    print(f"ERR:       {err * 100:.2f}%")


# ==========================================
# 9. Save Results
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "gaussian_noise_results.csv",
    index=False
)


print("\n========== FINAL RESULTS ==========")

print(results_df.to_string(index=False))

print("\nResults saved to gaussian_noise_results.csv")