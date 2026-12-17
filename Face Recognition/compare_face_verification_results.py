import pandas as pd
import matplotlib.pyplot as plt


# Load results
baseline = pd.read_csv("face_verification_results.csv")

gaussian = pd.read_csv("gaussian_noise_verification_results.csv")

salt_pepper = pd.read_csv("salt_pepper_verification_results.csv")

blur = pd.read_csv("gaussian_blur_verification_results.csv")


# Prepare clean baseline
clean = pd.DataFrame([{
    "Experiment": "Clean",
    "FAR": baseline.iloc[0]["Test_FAR"],
    "FRR": baseline.iloc[0]["Test_FRR"],
    "TAR": baseline.iloc[0]["Test_TAR"],
    "Error_Rate": (
        baseline.iloc[0]["Test_FAR"] +
        baseline.iloc[0]["Test_FRR"]
    ) / 2
}])


# Prepare Gaussian Noise results
gaussian["Experiment"] = gaussian["Noise_Level"].apply(
    lambda x: f"Gaussian {x:.2f}"
)


# Prepare Salt and Pepper results
salt_pepper["Experiment"] = salt_pepper["Noise_Level"].apply(
    lambda x: f"Salt Pepper {x:.2f}"
)


# Prepare Gaussian Blur results
blur["Experiment"] = blur["Kernel_Size"].apply(
    lambda x: f"Blur {x}x{x}"
)


# Combine all experiments
columns = [
    "Experiment",
    "FAR",
    "FRR",
    "TAR",
    "Error_Rate"
]

all_results = pd.concat([
    clean[columns],
    gaussian[columns],
    salt_pepper[columns],
    blur[columns]
], ignore_index=True)


# Save combined results
all_results.to_csv(
    "all_face_verification_results.csv",
    index=False
)


# Display results as percentages
display_results = all_results.copy()

for column in ["FAR", "FRR", "TAR", "Error_Rate"]:

    display_results[column] = (
        display_results[column] * 100
    ).round(2)


print("\n========== ALL FACE VERIFICATION RESULTS ==========")

print(display_results.to_string(index=False))


# Plot FAR
plt.figure(figsize=(14, 6))

plt.bar(
    all_results["Experiment"],
    all_results["FAR"] * 100
)

plt.title("Face Verification - FAR Comparison")

plt.xlabel("Experiment")

plt.ylabel("FAR (%)")

plt.xticks(rotation=70)

plt.tight_layout()

plt.savefig("verification_far_comparison.png", dpi=300)

plt.close()


# Plot FRR
plt.figure(figsize=(14, 6))

plt.bar(
    all_results["Experiment"],
    all_results["FRR"] * 100
)

plt.title("Face Verification - FRR Comparison")

plt.xlabel("Experiment")

plt.ylabel("FRR (%)")

plt.xticks(rotation=70)

plt.tight_layout()

plt.savefig("verification_frr_comparison.png", dpi=300)

plt.close()


# Plot TAR
plt.figure(figsize=(14, 6))

plt.bar(
    all_results["Experiment"],
    all_results["TAR"] * 100
)

plt.title("Face Verification - TAR Comparison")

plt.xlabel("Experiment")

plt.ylabel("TAR (%)")

plt.xticks(rotation=70)

plt.tight_layout()

plt.savefig("verification_tar_comparison.png", dpi=300)

plt.close()


# Plot Error Rate
plt.figure(figsize=(14, 6))

plt.bar(
    all_results["Experiment"],
    all_results["Error_Rate"] * 100
)

plt.title("Face Verification - Error Rate Comparison")

plt.xlabel("Experiment")

plt.ylabel("Error Rate (%)")

plt.xticks(rotation=70)

plt.tight_layout()

plt.savefig("verification_error_comparison.png", dpi=300)

plt.close()


print("\nAll comparison charts saved successfully!")