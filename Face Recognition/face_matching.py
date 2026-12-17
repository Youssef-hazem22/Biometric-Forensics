import pickle
import numpy as np
import csv

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. Load Enrollment and Testing Embeddings
# ==========================================

with open("enrollment_embeddings.pkl", "rb") as file:
    enrollment_data = pickle.load(file)

with open("testing_embeddings.pkl", "rb") as file:
    testing_data = pickle.load(file)


enrollment_embeddings = enrollment_data["embeddings"]
enrollment_labels = enrollment_data["labels"]

testing_embeddings = testing_data["embeddings"]
testing_labels = testing_data["labels"]

people = enrollment_data["people"]


print("Enrollment Embeddings:", enrollment_embeddings.shape)
print("Testing Embeddings:", testing_embeddings.shape)


# ==========================================
# 2. Normalize Embeddings
# ==========================================

def normalize_embeddings(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-10)


enrollment_embeddings = normalize_embeddings(enrollment_embeddings)
testing_embeddings = normalize_embeddings(testing_embeddings)


# ==========================================
# 3. Create Identity Prototypes
# ==========================================

unique_labels = np.unique(enrollment_labels)

prototypes = []
prototype_labels = []

for label in unique_labels:

    person_embeddings = enrollment_embeddings[
        enrollment_labels == label
    ]

    prototype = np.mean(person_embeddings, axis=0)

    prototype = normalize_embeddings(
        prototype.reshape(1, -1)
    )[0]

    prototypes.append(prototype)
    prototype_labels.append(label)


prototypes = np.array(prototypes)
prototype_labels = np.array(prototype_labels)

print("\nTotal Identity Prototypes:", len(prototypes))


# ==========================================
# 4. Calculate Cosine Similarity
# ==========================================

similarity_matrix = testing_embeddings @ prototypes.T

best_matches = np.argmax(similarity_matrix, axis=1)

predicted_labels = prototype_labels[best_matches]

confidence_scores = np.max(similarity_matrix, axis=1)


# ==========================================
# 5. Evaluate Model Performance
# ==========================================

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


print("\n========== MODEL RESULTS ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")


# ==========================================
# 6. Classification Report
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        testing_labels,
        predicted_labels,
        labels=prototype_labels,
        target_names=[people[int(label)] for label in prototype_labels],
        zero_division=0
    )
)


# ==========================================
# 7. Analyze Incorrect Predictions
# ==========================================

incorrect_indices = np.where(
    testing_labels != predicted_labels
)[0]

print("\n========== INCORRECT PREDICTIONS ==========")

print("Total Incorrect Predictions:", len(incorrect_indices))

for index in incorrect_indices[:20]:

    actual_person = people[int(testing_labels[index])]
    predicted_person = people[int(predicted_labels[index])]

    print(
        f"Actual: {actual_person} | "
        f"Predicted: {predicted_person} | "
        f"Similarity: {confidence_scores[index]:.4f}"
    )


# ==========================================
# 8. Save Predictions to CSV
# ==========================================

with open("face_matching_results.csv", "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Actual Person",
        "Predicted Person",
        "Similarity",
        "Correct"
    ])

    for index in range(len(testing_labels)):

        actual_person = people[int(testing_labels[index])]
        predicted_person = people[int(predicted_labels[index])]

        writer.writerow([
            actual_person,
            predicted_person,
            round(float(confidence_scores[index]), 4),
            testing_labels[index] == predicted_labels[index]
        ])


# ==========================================
# 9. Save Confusion Matrix
# ==========================================

matrix = confusion_matrix(
    testing_labels,
    predicted_labels,
    labels=prototype_labels
)

np.savetxt(
    "confusion_matrix.csv",
    matrix,
    delimiter=",",
    fmt="%d"
)


print("\nResults saved successfully!")
print("Files created:")
print("- face_matching_results.csv")
print("- confusion_matrix.csv")