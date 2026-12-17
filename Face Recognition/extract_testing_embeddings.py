import numpy as np
import pickle

from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from deepface import DeepFace

# Load LFW Dataset
lfw = fetch_lfw_people(
    data_home="D:/uni/Biometric-Forensics/dataset",
    min_faces_per_person=20,
    color=True
)

images = lfw.images
labels = lfw.target
people = lfw.target_names

# Split Dataset
enrollment_images, testing_images, enrollment_labels, testing_labels = train_test_split(
    images,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

# Extract Testing Embeddings
testing_embeddings = []
successful_labels = []
failed_images = []

for index, image in enumerate(testing_images):

    try:
        image = (image * 255).astype(np.uint8)

        result = DeepFace.represent(
            img_path=image,
            model_name="ArcFace",
            detector_backend="skip",
            enforce_detection=False
        )

        embedding = result[0]["embedding"]

        testing_embeddings.append(embedding)
        successful_labels.append(testing_labels[index])

    except Exception as error:
        failed_images.append({
            "index": index,
            "label": int(testing_labels[index]),
            "error": str(error)
        })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(testing_images)} images")

# Prepare Results
data = {
    "embeddings": np.array(testing_embeddings),
    "labels": np.array(successful_labels),
    "people": people,
    "failed_images": failed_images
}

# Save Testing Embeddings
with open("testing_embeddings.pkl", "wb") as file:
    pickle.dump(data, file)

# Display Results
print("\n========== TESTING RESULTS ==========")

print("Total Testing Images:", len(testing_images))
print("Successful Embeddings:", len(testing_embeddings))
print("Failed Images:", len(failed_images))

if testing_embeddings:
    print(
        "Embedding Shape:",
        np.array(testing_embeddings).shape
    )

print("\nTesting Embedding Extraction Completed!")