import pandas as pd
import matplotlib.pyplot as plt

# Load results
gaussian = pd.read_csv("gaussian_noise_results.csv")
salt_pepper = pd.read_csv("salt_pepper_results.csv")

# Prepare plot
plt.figure(figsize=(10, 6))

# Gaussian Noise
plt.plot(
    gaussian["Noise Level"],
    gaussian["Accuracy"] * 100,
    marker="o",
    linewidth=2,
    label="Gaussian Noise"
)

# Salt and Pepper Noise
plt.plot(
    salt_pepper["Noise Level"],
    salt_pepper["Accuracy"] * 100,
    marker="s",
    linewidth=2,
    label="Salt and Pepper Noise"
)

plt.title("Comparison of Noise Effects on Face Recognition")
plt.xlabel("Noise Level")
plt.ylabel("Accuracy (%)")

plt.xticks([0.00, 0.05, 0.10, 0.15, 0.20])
plt.ylim(0, 105)

plt.grid(True)
plt.legend()

plt.savefig("noise_comparison.png", dpi=300)

plt.show()


# Calculate Error Rate
gaussian["Error Rate"] = (1 - gaussian["Accuracy"]) * 100
salt_pepper["Error Rate"] = (1 - salt_pepper["Accuracy"]) * 100

# Display comparison table
comparison = pd.DataFrame({
    "Noise Level": gaussian["Noise Level"],
    "Gaussian Accuracy (%)": gaussian["Accuracy"] * 100,
    "Salt and Pepper Accuracy (%)": salt_pepper["Accuracy"] * 100,
    "Gaussian Error Rate (%)": gaussian["Error Rate"],
    "Salt and Pepper Error Rate (%)": salt_pepper["Error Rate"]
})

print("\nNoise Comparison Results:")
print(comparison.round(2).to_string(index=False))

comparison.to_csv("noise_comparison_results.csv", index=False)

print("\nComparison saved successfully!")