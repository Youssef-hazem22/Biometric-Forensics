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

# Extract Face Embeddings
enrollment_embeddings = []

for index, image in enumerate(enrollment_images):

    image = (image * 255).astype(np.uint8)

    result = DeepFace.represent(
        img_path=image,
        model_name="ArcFace",
        detector_backend="skip",
        enforce_detection=False
    )

    embedding = result[0]["embedding"]

    enrollment_embeddings.append(embedding)

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(enrollment_images)} images")

# Save Embeddings
data = {
    "embeddings": np.array(enrollment_embeddings),
    "labels": enrollment_labels,
    "people": people
}

with open("enrollment_embeddings.pkl", "wb") as file:
    pickle.dump(data, file)

print("\nEmbedding Extraction Completed!")
print("Total Embeddings:", len(enrollment_embeddings))
print("Embedding Shape:", np.array(enrollment_embeddings).shape)