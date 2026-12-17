import pandas as pd
import matplotlib.pyplot as plt

# Load experiment results
gaussian = pd.read_csv("gaussian_noise_results.csv")
salt_pepper = pd.read_csv("salt_pepper_results.csv")
blur = pd.read_csv("gaussian_blur_results.csv")


# Calculate Error Rate
gaussian["Error Rate"] = 1 - gaussian["Accuracy"]
salt_pepper["Error Rate"] = 1 - salt_pepper["Accuracy"]
blur["Error Rate"] = 1 - blur["Accuracy"]


# Prepare comparison table
comparison = pd.DataFrame({
    "Experiment": [
        "Clean",
        "Gaussian 0.05",
        "Gaussian 0.10",
        "Gaussian 0.15",
        "Gaussian 0.20",
        "Salt Pepper 0.05",
        "Salt Pepper 0.10",
        "Salt Pepper 0.15",
        "Salt Pepper 0.20",
        "Blur 3x3",
        "Blur 5x5",
        "Blur 7x7",
        "Blur 9x9",
        "Blur 11x11"
    ],
    "Accuracy": (
        gaussian["Accuracy"].tolist() +
        salt_pepper["Accuracy"].tolist()[1:] +
        blur["Accuracy"].tolist()[1:]
    ),
    "Precision": (
        gaussian["Precision"].tolist() +
        salt_pepper["Precision"].tolist()[1:] +
        blur["Precision"].tolist()[1:]
    ),
    "Recall": (
        gaussian["Recall"].tolist() +
        salt_pepper["Recall"].tolist()[1:] +
        blur["Recall"].tolist()[1:]
    ),
    "F1-Score": (
        gaussian["F1-Score"].tolist() +
        salt_pepper["F1-Score"].tolist()[1:] +
        blur["F1-Score"].tolist()[1:]
    )
})

comparison["Error Rate"] = 1 - comparison["Accuracy"]


# Save comparison table
comparison.to_csv(
    "all_noise_comparison.csv",
    index=False
)


# Plot accuracy comparison
plt.figure(figsize=(11, 6))

plt.plot(
    gaussian["Noise Level"],
    gaussian["Accuracy"] * 100,
    marker="o",
    linewidth=2,
    label="Gaussian Noise"
)

plt.plot(
    salt_pepper["Noise Level"],
    salt_pepper["Accuracy"] * 100,
    marker="s",
    linewidth=2,
    label="Salt and Pepper Noise"
)

plt.plot(
    [0.00, 0.05, 0.10, 0.15, 0.20],
    [
        blur["Accuracy"].iloc[0] * 100,
        blur["Accuracy"].iloc[1] * 100,
        blur["Accuracy"].iloc[2] * 100,
        blur["Accuracy"].iloc[3] * 100,
        blur["Accuracy"].iloc[4] * 100
    ],
    marker="^",
    linewidth=2,
    label="Gaussian Blur"
)

plt.title("Comparison of Different Noise Types on Face Recognition")
plt.xlabel("Noise Level / Blur Strength")
plt.ylabel("Accuracy (%)")

plt.xticks([0.00, 0.05, 0.10, 0.15, 0.20])
plt.ylim(0, 105)

plt.grid(True)
plt.legend()

plt.savefig("all_noise_comparison.png", dpi=300)

plt.show()


# Display results
print("\nComplete Noise Comparison:")
print(comparison.round(4).to_string(index=False))

print("\nComparison saved to all_noise_comparison.csv")
print("Graph saved to all_noise_comparison.png")