import pickle
import numpy as np
import pandas as pd
import cv2

from deepface import DeepFace
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Load enrollment embeddings
with open("enrollment_embeddings.pkl", "rb") as file:
    enrollment_data = pickle.load(file)

enrollment_embeddings = enrollment_data["embeddings"]
enrollment_labels = np.array(enrollment_data["labels"])


# Load testing embeddings
with open("testing_embeddings.pkl", "rb") as file:
    testing_data = pickle.load(file)

testing_embeddings = testing_data["embeddings"]
testing_labels = np.array(testing_data["labels"])


# Load LFW dataset
lfw = fetch_lfw_people(
    data_home="D:/uni/Biometric-Forensics/dataset",
    min_faces_per_person=20,
    color=True
)

images = lfw.images
labels = lfw.target

_, testing_images, _, split_testing_labels = train_test_split(
    images,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

assert np.array_equal(testing_labels, split_testing_labels)

print("Testing images loaded:", len(testing_images))


# Normalize embeddings
def normalize(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-10)


enrollment_embeddings = normalize(enrollment_embeddings)


# Create identity prototypes
people = np.unique(enrollment_labels)

prototypes = []

for person in people:

    person_embeddings = enrollment_embeddings[
        enrollment_labels == person
    ]

    prototype = np.mean(person_embeddings, axis=0)
    prototype = prototype / np.linalg.norm(prototype)

    prototypes.append(prototype)


prototypes = np.array(prototypes)


# Predict identity
def predict_identity(embedding):

    embedding = embedding / np.linalg.norm(embedding)

    similarities = embedding @ prototypes.T

    predicted_index = np.argmax(similarities)

    return people[predicted_index]


# Evaluate metrics
def evaluate_predictions(true_labels, predicted_labels):

    accuracy = accuracy_score(true_labels, predicted_labels)

    precision = precision_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    err = 1 - accuracy

    return accuracy, precision, recall, f1, err


# Clean baseline
clean_predictions = np.array([
    predict_identity(embedding)
    for embedding in testing_embeddings
])

clean_metrics = evaluate_predictions(
    testing_labels,
    clean_predictions
)

results = [{
    "Noise Type": "Clean",
    "Kernel Size": 0,
    "Accuracy": clean_metrics[0],
    "Precision": clean_metrics[1],
    "Recall": clean_metrics[2],
    "F1-Score": clean_metrics[3],
    "ERR": clean_metrics[4]
}]


# Gaussian Blur experiment
kernel_sizes = [3, 5, 7, 9, 11]

for kernel_size in kernel_sizes:

    print(f"\nTesting Gaussian Blur: {kernel_size}x{kernel_size}")

    predictions = []

    for i, image in enumerate(testing_images):

        image = np.clip(image * 255, 0, 255).astype(np.uint8)

        blurred_image = cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            0
        )

        try:

            representation = DeepFace.represent(
                img_path=blurred_image,
                model_name="ArcFace",
                detector_backend="skip",
                enforce_detection=False
            )

            embedding = np.array(
                representation[0]["embedding"]
            )

            prediction = predict_identity(embedding)

        except Exception as error:

            print(f"Failed image {i}: {error}")

            prediction = people[0]

        predictions.append(prediction)

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(testing_images)} images")

    metrics = evaluate_predictions(
        testing_labels,
        np.array(predictions)
    )

    results.append({
        "Noise Type": "Gaussian Blur",
        "Kernel Size": kernel_size,
        "Accuracy": metrics[0],
        "Precision": metrics[1],
        "Recall": metrics[2],
        "F1-Score": metrics[3],
        "ERR": metrics[4]
    })

    print(f"Accuracy:  {metrics[0] * 100:.2f}%")
    print(f"Precision: {metrics[1] * 100:.2f}%")
    print(f"Recall:    {metrics[2] * 100:.2f}%")
    print(f"F1-Score:  {metrics[3] * 100:.2f}%")
    print(f"ERR:       {metrics[4] * 100:.2f}%")


# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "gaussian_blur_results.csv",
    index=False
)

print("\nFinal Results:")
print(results_df)
print("\nResults saved to gaussian_blur_results.csv")