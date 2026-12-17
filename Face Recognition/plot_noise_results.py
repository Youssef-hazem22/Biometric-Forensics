import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv("gaussian_noise_results.csv")

plt.figure(figsize=(9, 5))

plt.plot(
    results["Noise Level"],
    results["Accuracy"] * 100,
    marker="o",
    linewidth=2
)

plt.title("Effect of Gaussian Noise on Face Recognition Accuracy")
plt.xlabel("Gaussian Noise Level")
plt.ylabel("Accuracy (%)")

plt.xticks(results["Noise Level"])
plt.ylim(0, 105)

plt.grid(True)

plt.savefig("gaussian_noise_accuracy.png", dpi=300)

plt.show()