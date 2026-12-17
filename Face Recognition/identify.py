import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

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

# Dataset Information
print("========== DATASET INFORMATION ==========")

print("Total Images:", len(images))
print("Total People:", len(people))

print("\n========== ENROLLMENT SET ==========")

print("Enrollment Images:", len(enrollment_images))

print("\n========== TESTING SET ==========")

print("Testing Images:", len(testing_images))

# Check Images Per Person
print("\n========== ENROLLMENT DISTRIBUTION ==========")

for person_id in np.unique(enrollment_labels):
    count = np.sum(enrollment_labels == person_id)
    print(f"{people[person_id]}: {count}")

print("\n========== TESTING DISTRIBUTION ==========")

for person_id in np.unique(testing_labels):
    count = np.sum(testing_labels == person_id)
    print(f"{people[person_id]}: {count}")

# Verify Dataset Split
assert len(enrollment_images) + len(testing_images) == len(images)

assert set(enrollment_labels) == set(testing_labels)

print("\nDataset splitting completed successfully!")