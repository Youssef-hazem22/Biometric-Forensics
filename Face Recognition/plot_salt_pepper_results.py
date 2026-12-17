import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv("salt_pepper_results.csv")

plt.figure(figsize=(9, 5))

plt.plot(
    results["Noise Level"],
    results["Accuracy"] * 100,
    marker="o",
    linewidth=2
)

plt.title("Effect of Salt and Pepper Noise on Face Recognition Accuracy")
plt.xlabel("Salt and Pepper Noise Level")
plt.ylabel("Accuracy (%)")

plt.xticks(results["Noise Level"])
plt.ylim(0, 105)

plt.grid(True)

plt.savefig("salt_pepper_accuracy.png", dpi=300)

plt.show()