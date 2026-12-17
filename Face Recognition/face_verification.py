import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve


# Load enrollment and testing embeddings
with open("enrollment_embeddings.pkl", "rb") as file:
    enrollment_data = pickle.load(file)

with open("testing_embeddings.pkl", "rb") as file:
    testing_data = pickle.load(file)


enrollment_embeddings = np.array(enrollment_data["embeddings"])
enrollment_labels = np.array(enrollment_data["labels"])

testing_embeddings = np.array(testing_data["embeddings"])
testing_labels = np.array(testing_data["labels"])


print("Enrollment images:", len(enrollment_embeddings))
print("Testing images:", len(testing_embeddings))


# Normalize embeddings
def normalize_embeddings(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-10)


enrollment_embeddings = normalize_embeddings(enrollment_embeddings)
testing_embeddings = normalize_embeddings(testing_embeddings)


# Split enrollment data into reference and validation sets
reference_indices, validation_indices = train_test_split(
    np.arange(len(enrollment_labels)),
    test_size=0.30,
    random_state=123,
    stratify=enrollment_labels
)


reference_embeddings = enrollment_embeddings[reference_indices]
reference_labels = enrollment_labels[reference_indices]

validation_embeddings = enrollment_embeddings[validation_indices]
validation_labels = enrollment_labels[validation_indices]


# Create identity prototypes using reference images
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


print("Number of identities:", len(people))
print("Reference images:", len(reference_embeddings))
print("Validation images:", len(validation_embeddings))


# Calculate genuine and impostor similarity scores
def calculate_scores(embeddings, labels):

    similarities = embeddings @ prototypes.T

    genuine_scores = []
    impostor_scores = []

    for i, label in enumerate(labels):

        genuine_index = np.where(people == label)[0][0]

        genuine_score = similarities[i, genuine_index]

        genuine_scores.append(genuine_score)

        for j in range(len(people)):

            if j != genuine_index:

                impostor_scores.append(similarities[i, j])

    return np.array(genuine_scores), np.array(impostor_scores)


# Calculate validation scores
validation_genuine, validation_impostor = calculate_scores(
    validation_embeddings,
    validation_labels
)


# Prepare ROC data
y_true = np.concatenate([
    np.ones(len(validation_genuine)),
    np.zeros(len(validation_impostor))
])

validation_scores = np.concatenate([
    validation_genuine,
    validation_impostor
])


# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(
    y_true,
    validation_scores
)

fnr = 1 - tpr


# Find the threshold closest to EER
valid_indices = np.where(np.isfinite(thresholds))[0]

eer_index = valid_indices[
    np.argmin(np.abs(fpr[valid_indices] - fnr[valid_indices]))
]

threshold = thresholds[eer_index]

validation_eer = (fpr[eer_index] + fnr[eer_index]) / 2


# Evaluate on testing data using the selected threshold
test_genuine, test_impostor = calculate_scores(
    testing_embeddings,
    testing_labels
)


test_far = np.mean(test_impostor >= threshold)

test_frr = np.mean(test_genuine < threshold)

test_tar = 1 - test_frr


# Print results
print("\n========== FACE VERIFICATION RESULTS ==========")

print(f"Selected Threshold: {threshold:.4f}")

print(f"Validation EER: {validation_eer * 100:.2f}%")

print(f"Test FAR: {test_far * 100:.2f}%")

print(f"Test FRR: {test_frr * 100:.2f}%")

print(f"Test TAR: {test_tar * 100:.2f}%")


print("\n========== ATTEMPT COUNTS ==========")

print("Genuine attempts:", len(test_genuine))

print("Impostor attempts:", len(test_impostor))


# Save results
results = {
    "Threshold": threshold,
    "Validation_EER": validation_eer,
    "Test_FAR": test_far,
    "Test_FRR": test_frr,
    "Test_TAR": test_tar,
    "Genuine_Attempts": len(test_genuine),
    "Impostor_Attempts": len(test_impostor),
    "Reference_Images": len(reference_embeddings),
    "Validation_Images": len(validation_embeddings),
    "Testing_Images": len(testing_embeddings)
}


results_df = pd.DataFrame([results])

results_df.to_csv(
    "face_verification_results.csv",
    index=False
)


print("\nResults saved to face_verification_results.csv")