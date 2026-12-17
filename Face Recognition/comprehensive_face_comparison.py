import pandas as pd
import matplotlib.pyplot as plt


# Load identification results
identification = pd.read_csv("all_noise_comparison.csv")

# Load verification results
verification = pd.read_csv("all_face_verification_results.csv")


# Rename columns to distinguish between tasks
identification = identification.rename(columns={
    "Accuracy": "Identification_Accuracy",
    "Error Rate": "Identification_Error_Rate",
    "Precision": "Identification_Precision",
    "Recall": "Identification_Recall",
    "F1-Score": "Identification_F1"
})

verification = verification.rename(columns={
    "FAR": "Verification_FAR",
    "FRR": "Verification_FRR",
    "TAR": "Verification_TAR",
    "Error_Rate": "Verification_HTER"
})


# Merge both experiments using experiment name
results = pd.merge(
    identification,
    verification,
    on="Experiment",
    how="outer"
)


# Convert metrics to percentages
metric_columns = [
    "Identification_Accuracy",
    "Identification_Error_Rate",
    "Identification_Precision",
    "Identification_Recall",
    "Identification_F1",
    "Verification_FAR",
    "Verification_FRR",
    "Verification_TAR",
    "Verification_HTER"
]

for column in metric_columns:
    results[column] = results[column] * 100


# Save comprehensive results
results.to_csv(
    "comprehensive_face_comparison.csv",
    index=False
)


print("\nComprehensive Face Comparison")
print("=" * 80)

print(
    results[
        [
            "Experiment",
            "Identification_Accuracy",
            "Verification_TAR",
            "Identification_Error_Rate",
            "Verification_HTER"
        ]
    ].round(2).to_string(index=False)
)


# Prepare chart labels
labels = results["Experiment"].tolist()


# 1. Identification Accuracy
plt.figure(figsize=(14, 6))

plt.plot(
    labels,
    results["Identification_Accuracy"],
    marker="o"
)

plt.title("Face Identification Accuracy")
plt.xlabel("Experiment")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 105)
plt.grid(True)
plt.tight_layout()

plt.savefig("identification_accuracy_comparison.png")
plt.close()


# 2. Verification TAR
plt.figure(figsize=(14, 6))

plt.plot(
    labels,
    results["Verification_TAR"],
    marker="o"
)

plt.title("Face Verification True Acceptance Rate")
plt.xlabel("Experiment")
plt.ylabel("TAR (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 105)
plt.grid(True)
plt.tight_layout()

plt.savefig("verification_tar_comparison.png")
plt.close()


# 3. Identification Error Rate
plt.figure(figsize=(14, 6))

plt.plot(
    labels,
    results["Identification_Error_Rate"],
    marker="o"
)

plt.title("Face Identification Error Rate")
plt.xlabel("Experiment")
plt.ylabel("Error Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 105)
plt.grid(True)
plt.tight_layout()

plt.savefig("identification_error_comparison.png")
plt.close()


# 4. Verification HTER
plt.figure(figsize=(14, 6))

plt.plot(
    labels,
    results["Verification_HTER"],
    marker="o"
)

plt.title("Face Verification Half Total Error Rate")
plt.xlabel("Experiment")
plt.ylabel("HTER (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 55)
plt.grid(True)
plt.tight_layout()

plt.savefig("verification_hter_comparison.png")
plt.close()


print("\nAll comparison files generated successfully!")