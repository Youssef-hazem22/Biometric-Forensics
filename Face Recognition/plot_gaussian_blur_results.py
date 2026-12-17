import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv("gaussian_blur_results.csv")

plt.figure(figsize=(9, 5))

plt.plot(
    results["Kernel Size"],
    results["Accuracy"] * 100,
    marker="o",
    linewidth=2
)

plt.title("Effect of Gaussian Blur on Face Recognition Accuracy")
plt.xlabel("Gaussian Blur Kernel Size")
plt.ylabel("Accuracy (%)")

plt.xticks(results["Kernel Size"])
plt.ylim(0, 105)

plt.grid(True)

plt.savefig("gaussian_blur_accuracy.png", dpi=300)

plt.show()